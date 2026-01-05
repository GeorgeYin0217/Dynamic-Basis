function [ Unew, Pnew ] = aDEIM( Uold, Pold, S, F, gamma )
%ADEIM  带遗忘因子的 aDEIM（Alg.1 + Alg.2）
% In
%   Uold  ...  旧 DEIM 基
%   Pold  ...  旧 DEIM 选点（r×1 索引）
%   S     ...  采样点（|S|×1 索引）
%   F     ...  采样点上的窗口函数值，尺寸 |S|×w_eff（列按时间从旧到新）
%   gamma ...  遗忘因子。[]/缺省=不加权；标量∈(0,1]；或长度=w_eff 的权重向量
% Out
%   Unew  ...  新 DEIM 基
%   Pnew  ...  新 DEIM 选点
%%%%
% 参考：Peherstorfer & Willcox (2015), SIAM JSC 37(4).
%%%%

if nargin < 5, gamma = []; end

% ---------- 构造列权重（遗忘因子） ----------
w_eff = size(F, 2);
if isempty(gamma)
    wcol = ones(1, w_eff);                  % 无权重
elseif isscalar(gamma)
    % 列顺序：最旧列权重 gamma^(w_eff-1)，最新列权重 1
    wcol = gamma .^ ((w_eff-1):-1:0);
else
    wcol = gamma(:).';
    if numel(wcol) ~= w_eff
        error('aDEIM: length(gamma) 必须等于 size(F,2)。');
    end
end
Wsqrt = sqrt(wcol);
Fw = F .* repmat(Wsqrt, size(F,1), 1);      % F_w = F * W^(1/2)

% ---------- 计算加权系数与残差（窗口加权最小二乘） ----------
rankTol = 1e-14;
Cw  = Uold(S, :) \ Fw;                      % 加权 DEIM 系数
resw = Uold(S, :) * Cw - Fw;                % 加权残差（在采样点）

% ---------- Lemma 3.4：C 的秩揭示 QR ----------
[Q, R, E] = qr(Cw);
nf = norm(R, 'fro');
if nf==0
    I = false(size(R,1),1);
else
    I = mean(abs(R), 2) / nf^2 > rankTol;
end
RTilde = R(I, :);
RR = RTilde * RTilde.';                     % SPD，小型 r×r

% ---------- Lemma 3.5（加权版）：解广义特征问题 ----------
% 注意：原实现用 (res*E)；此处替换为加权后的 resw
Mleft = RTilde * (resw*E)' * (resw*E) * RTilde';
[rMat, eMat] = eig(Mleft, RR);
[~, maxI] = max(diag(eMat));
normBSquare = rMat(:, maxI)' * RR * rMat(:, maxI);
beta = Q(:, 1:size(RTilde, 1)) * rMat(:, maxI);

% ---------- Theorem 3.6（加权版）更新向量 ----------
% α = - [ res_w * C_w^T * β ] / || C_w^T β ||^2
alpha = -1/normBSquare * resw * Cw' * beta;

% ---------- 基更新（仅在采样点行上做秩-1修正，等价于全量 Unew=Uold+αβ^T） ----------
Unew = Uold;
Unew(S, :) = Unew(S, :) + alpha * beta';

% ---------- 插值点更新（Alg.2） ----------
Pnew = updateP(Unew, Uold, Pold);

end