function [ Unew, Pnew ] = aDEIM_plus( Uold, Pold, S, F, gamma )
% aDEIM_plus  —— 带“遗忘因子 + CountSketch 最小二乘”的 aDEIM 实现
% In
%   Uold  ...  旧 DEIM 基（n×r）
%   Pold  ...  旧 DEIM 选点（r×1 索引）
%   S     ...  采样点（|S|×1 索引）
%   F     ...  采样点上的窗口函数值（|S|×w_eff，列按时间由旧到新）
%   gamma ...  遗忘因子。[]/缺省=不加权；标量∈(0,1]；或长度=w_eff 的权重向量
% Out
%   Unew  ...  新 DEIM 基
%   Pnew  ...  新 DEIM 选点
%
% 说明：
%   - 与标准 aDEIM 的唯一区别：求系数 Cw 的线性最小二乘改为 CountSketch 压缩后
%     的稳健解（lsqminnorm / 正规方程+微岭化），使计算规模与 r 同阶、弱化对 |S| 的依赖。
%   - 其余流程（Lemma 3.4, 3.5, Thm 3.6, updateP）保持一致。

if nargin < 5, gamma = []; end

% ---------- 遗忘因子：构造列权重 ----------
w_eff = size(F, 2);
if isempty(gamma)
    wcol = ones(1, w_eff);                          % 无权重
elseif isscalar(gamma)
    wcol = gamma .^ ((w_eff-1):-1:0);               % 最旧→最新
else
    wcol = gamma(:).';
    if numel(wcol) ~= w_eff
        error('aDEIM_plus: length(gamma) 必须等于 size(F,2)。');
    end
end
if w_eff<=1 || all(wcol==1)
    Fw = F;                                         % 无需加权
else
    Wsqrt = sqrt(wcol);
    Fw = F .* repmat(Wsqrt, size(F,1), 1);          % F_w = F * W^(1/2)
end

% ---------- 用 CountSketch（行随机映射）求加权最小二乘 ----------
US = Uold(S, :);                     % |S|×r
[ns, r] = size(US);

% 目标素描行数 s：与 r 同阶（建议 ≈ 8r），且不超过 ns
s = min(ns, max(8*r, 2*r));

% 构造 CountSketch: 行哈希 h ∈ {1..s}，符号 ±1
h   = randi(s, ns, 1);
sgn = 2*(rand(ns,1)>0.5) - 1;

USs = zeros(s, r);
Fws = zeros(s, w_eff);
for i = 1:ns
    USs(h(i),:) = USs(h(i),:) + sgn(i) * US(i,:);
    if w_eff>0
        Fws(h(i),:) = Fws(h(i),:) + sgn(i) * Fw(i,:);
    end
end

% 稳健最小二乘（优先用 lsqminnorm；若不可用则正规方程+微岭化）
try
    Cw = lsqminnorm(USs, Fws);       % r×w_eff
catch
    G   = USs.' * USs;               % r×r Gram
    rhs = USs.' * Fws;               % r×w_eff
    rc  = rcond(G);
    if ~(isfinite(rc) && rc >= 1e-12)
        lam = 1e-8 * trace(G)/max(r,1);
        Cw  = (G + lam*eye(r)) \ rhs;
    else
        Cw  = G \ rhs;
    end
end

% 残差（在采样点，针对加权窗）
resw = US * Cw - Fw;                 % |S|×w_eff

% ---------- Lemma 3.4：C 的秩揭示 QR ----------
rankTol = 1e-14;
[Q, R, E] = qr(Cw);                  % 带列主元
nf = norm(R, 'fro');
if nf==0
    I = false(size(R,1),1);
else
    I = mean(abs(R), 2) / nf^2 > rankTol;
end
RTilde = R(I, :);
RR = RTilde * RTilde.';              % r̃×r̃，数值 SPD

% ---------- Lemma 3.5：广义特征问题（加权版） ----------
Mleft = RTilde * (resw*E)' * (resw*E) * RTilde';
% 数值对称化以抑制浮点非对称
Mleft = 0.5*(Mleft + Mleft.');
RR    = 0.5*(RR + RR.');

[rMat, eMat] = eig(Mleft, RR);
[~, maxI] = max(diag(eMat));
normBSquare = rMat(:, maxI)' * RR * rMat(:, maxI);
beta = Q(:, 1:size(RTilde, 1)) * rMat(:, maxI);

% ---------- Theorem 3.6：秩-1 更新向量 ----------
% α = - [ res_w * C_w^T * β ] / || C_w^T β ||^2
alpha = -1/normBSquare * resw * Cw' * beta;

% ---------- 基更新（仅在采样点行修正，等价全局 Uold+αβ^T） ----------
Unew = Uold;
Unew(S, :) = Unew(S, :) + alpha * beta';

% ---------- 插值点更新（Alg.2） ----------
Pnew = updateP(Unew, Uold, Pold);

end
