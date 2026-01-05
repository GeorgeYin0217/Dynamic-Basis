function [Unew, Pnew, alpha, beta] = aDEIM_orth_Rankq(Uold, Pold, S, F, opts)
% aDEIM_orth  ——  单步 aDEIM（Alg.1 + Alg.2）更新：支持 block 秩-q
% -------------------------------------------------------------------------
% 作用：
%   给定上一步的 DEIM 基 𝐔_old、选点 𝐏_old，本步采样集合 𝐒 与窗口数据 𝐅，
%   计算秩-q（q≥1）基更新并自适应替换一个插值点，随后执行（可选）thin-QR 正交化，
%   返回新基 𝐔_new（列正交）与新选点 𝐏_new。
%
% 新增输出（本次需求）：
%   alpha : 若 q=1，则为 N×1 的秩-1左因子 𝐚；若 q>1，则为 N×q 的 block 左因子 𝐀_full
%           （注意：代码中内部计算的是在采样点上的 A=|S|×q，这里已扩展为全维 N×q，
%           其中非采样行元素为 0，采样行填入 A）
%   beta  : 若 q=1，则为 m×1 的秩-1右因子 𝐛；若 q>1，则为 m×q 的 block 右因子 𝐁
%
% 输入
% -------------------------------------------------------------------------
%   Uold : 𝐔_old ∈ ℝ^{N×m}，上一步 DEIM 基
%   Pold : 𝐏_old ∈ 𝕫^{m×1}，上一步 DEIM 选点索引（长度 m）
%   S    : 𝐒 的索引列表（|S|×1），用于本步加权最小二乘与残差评估的采样点集合
%   F    : 𝐅 ∈ ℝ^{|S|×w_eff}，在采样点 𝐒 上、窗口长度 w_eff 的非线性函数值
%   opts : 结构体，可选字段
%          · q        —— block 更新秩（正整数）。缺省 / 为空 / 未提供 ⇒ q=1（完全兼容旧版）
%          · gamma    —— 遗忘因子。[]/缺省=不加权；标量∈(0,1]；或长度=w_eff 的权重
%          · doOrtho  —— 是否执行正交化（默认 true）
%          · condU_th —— 若非空，仅当 cond(未正交 𝐔) > condU_th 时才正交
%          · fixSign  —— 正交化后是否调正列符号（保证 QR 上三角对角非负），默认 true
%
% 输出
% -------------------------------------------------------------------------
%   Unew : 𝐔_new ∈ ℝ^{N×m}，更新后的 DEIM 基；若启用正交化则列正交
%   Pnew : 𝐏_new ∈ 𝕫^{m×1}，更新后的 DEIM 选点（仅替换一处或保持不变）
%   alpha: 见“新增输出”说明
%   beta : 见“新增输出”说明
%
% 复杂度（主导项；q≤r_eff）
% -------------------------------------------------------------------------
% · 采样点最小二乘与残差：O(|S|·m·w_eff)
% · 小型广义特征问题（取前 q 个广义特征向量）：O(r_eff^3)
% · 组装 A（含 H 的 q×q 逆）：O(|S|·w_eff·q + m·w_eff·q + q^3)
% · 插值点替换一次（残差扫描）：O(N)
% · 正交化（thin-QR）：O(N·m^2)（按需触发/每步）
%
% 备注
% -------------------------------------------------------------------------
% · 当 q=1 时本函数等价于您原来的秩-1 实现；
% · 当 q>1 时采用一次性 block 更新（耦合归一），更贴合理论最优；若希望“贪婪秩-1 连续 q 次”，
%   可在外部循环中多次调用本函数且每次重算 C/残差。
%

if nargin < 5, opts = struct(); end
if ~isfield(opts,'gamma'),    opts.gamma = []; end
if ~isfield(opts,'doOrtho'),  opts.doOrtho = true; end
if ~isfield(opts,'condU_th'), opts.condU_th = []; end
if ~isfield(opts,'fixSign'),  opts.fixSign = true; end
if ~isfield(opts,'q') || isempty(opts.q)
    q_desired = 1;                        % 缺省即秩-1（兼容旧版）
else
    q_desired = max(1, round(opts.q));    % 取正整数
end

% 预设新增输出（默认空，便于早退场景）
alpha = [];  % N×q 或 N×1（q=1 时）
beta  = [];  % m×q 或 m×1（q=1 时）

% ----------- 基本尺寸与一致性检查（建议）-----------
[N, m] = size(Uold);
if numel(Pold) ~= m
    warning('aDEIM_orth: length(Pold)=%d 与 size(Uold,2)=%d 不一致，可能影响 updateP。', numel(Pold), m);
end
if any(S<1) || any(S> N)
    error('aDEIM_orth: 采样索引 S 越界。');
end
if size(F,1) ~= numel(S)
    error('aDEIM_orth: F 的行数必须等于 |S|。');
end

gamma = opts.gamma;

% ---------- (1) 列权重（遗忘因子） ----------
w_eff = size(F, 2);
if isempty(gamma)
    wcol = ones(1, w_eff);                    % 无权重
elseif isscalar(gamma)
    wcol = gamma .^ ((w_eff-1):-1:0);         % 指数衰减，越新的列权重越大
else
    wcol = gamma(:).';
    if numel(wcol) ~= w_eff
        error('aDEIM_orth: length(gamma) 必须等于 size(F,2)。');
    end
end
Wsqrt = sqrt(wcol);
Fw = F .* repmat(Wsqrt, size(F,1), 1);        % F_w = F * W^(1/2)

% ---------- (2) 窗口加权最小二乘：系数与残差（在采样点） ----------
rankTol = 1e-14;
Cw   = Uold(S, :) \ Fw;                       % m×w_eff
resw = Uold(S, :) * Cw - Fw;                  % |S|×w_eff

% ---------- (3) 对 Cw 做秩揭示 QR ----------
[Q, R, E] = qr(Cw, 0);                        % Q: m×min(m,w), R: min(m,w)×w, E: 置换
nf = norm(R, 'fro');
if nf==0
    Irows = false(size(R,1),1);
else
    Irows = mean(abs(R), 2) / (nf^2) > rankTol;   % 简易秩判据
end
RTilde = R(Irows, :);                          % r_eff × w
r_eff  = size(RTilde,1);

% 统一 E 的类型（向量/矩阵）
if isvector(E)
    if numel(E) ~= w_eff
        error('aDEIM_orth: qr 返回的置换向量长度与 w 不一致。');
    end
    reswE = resw(:, E);                        % |S|×w
else
    reswE = resw * E;                          % |S|×w
end

% 若 r_eff = 0（窗口退化），安全退避：不更新
if r_eff == 0
    Unew = Uold;
    Pnew = Pold;
    % alpha/beta 已默认 []
    return;
end

RR = RTilde * RTilde.';                         % r_eff×r_eff，SPD（右端）

% ---------- (4) 小型广义特征问题：取前 q 个模态 ----------
Mleft = RTilde * (reswE') * (reswE) * RTilde.'; % r_eff×r_eff = R̃ (E^T E) R̃^T

% 数值稳健：RR 近奇异时加小正则
if rcond(RR) < 1e-12
    RR = RR + (1e-12 * trace(RR)/max(r_eff,1)) * eye(r_eff);
end

% 求解广义特征对（对称正定右端）
[rMat, eMat] = eig(Mleft, RR);
[evals, ord] = sort(diag(eMat), 'descend');
rMat         = rMat(:, ord);

% 实际采用的秩 q（不超过有效秩与 m）
q = min([q_desired, r_eff, m]);
if q <= 0 || ~isfinite(evals(1))
    % 极端退化：不更新
    Unew = Uold;  Pnew = Pold;
    % alpha/beta 已默认 []
    return;
end

% ---------- (5) 组装 block 右因子 B（β 的集合） ----------
% Q 只有前 qcols=min(m,w_eff) 列可用；通常 r_eff ≤ qcols，因此 take=r_eff
qcols = size(Q, 2);
take  = min(qcols, r_eff);
Vq    = rMat(1:take, 1:q);                    % 取前 q 个广义特征向量的前 take 行
B     = Q(:, 1:take) * Vq;                    % m×q ；当 q=1 时退化为 β

% ---------- (6) 组装 block 左因子 A（含耦合归一） ----------
% G = C^T B ∈ ℝ^{w×q}，H = B^T (C C^T) B ∈ ℝ^{q×q}（SPD）
G = Cw' * B;                                   % w×q
H = B' * (Cw*Cw') * B;                         % q×q

% 数值稳健：H 的调节（病态时加小正则）
if rcond(H) < 1e-10 || any(~isfinite(H(:)))
    H = H + 1e-10 * trace(H)/max(q,1) * eye(q);
end

% 最优 A*（block）
% A = - resw * G / H ；当 q=1 时即 α = -(resw*(C'^β)) / ||C'^β||^2
A = - resw * (G / H);                           % |S|×q

% ---------- (7) 基更新（未正交；一次性 block 更新） ----------
Unew = Uold;
Unew(S, :) = Unew(S, :) + A * B.';              % N×m

% ---------- (新增输出) 将采样域 A 扩展为全域 alpha，并返回 beta ----------
alpha = zeros(N, q);                            % N×q（q=1 时即 N×1）
alpha(S, :) = A;                                % 非采样行为 0
beta  = B;                                      % m×q（q=1 时即 m×1）

% ---------- (8) 插值点更新（在正交化之前，沿用原策略：仅替换一处） ----------
Pnew = updateP(Unew, Uold, Pold);

% ---------- (9) 可选：QR 正交化（置后） ----------
needOrtho = opts.doOrtho;
if needOrtho && ~isempty(opts.condU_th)
    % 仅当条件数超过阈值时才正交（对非方阵 cond = ||A||*||pinv(A)||）
    try
        cu = cond(Unew);
    catch
        cu = inf;
    end
    needOrtho = cu > opts.condU_th;
end

if needOrtho
    [Qk, Rk] = qr(Unew, 0);                     % thin-QR 得到列正交基
    if opts.fixSign
        d = sign(diag(Rk)); d(d==0) = 1;        % 对角非负
        Qk = Qk * diag(d);
    end
    Unew = Qk;
end
end
