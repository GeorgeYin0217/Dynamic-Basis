function [Unew, Pnew] = aDEIM_orth(Uold, Pold, S, F, opts)
% aDEIM_orth
% -------------------------------------------------------------------------
% 单步 aDEIM（Alg.1 + Alg.2）更新：带遗忘因子、先更新插值点再正交化
%
% 作用：
%   给定上一步的 DEIM 基 𝐔_old、选点 𝐏_old，以及本步采样集合 𝐒 与窗口数据 𝐅，
%   计算秩-1 基更新并自适应替换一个插值点，随后执行（可选的）thin-QR 正交化，
%   返回新基 𝐔_new（列正交）与新选点 𝐏_new。
%
% 输入
% -------------------------------------------------------------------------
%   Uold : 𝐔_old ∈ ℝ^{N×m}，上一步 DEIM 基
%   Pold : 𝐏_old ∈ 𝕫^{r×1}（长度 r），上一步 DEIM 选点索引
%   S    : 𝐒 的索引列表（|S|×1），用于本步加权最小二乘与残差评估的采样点集合
%   F    : 𝐅 ∈ ℝ^{|S|×w_eff}，在采样点 𝐒 上、窗口长度 w_eff 的非线性函数值
%   opts : 结构体，可选字段
%          · gamma    —— 遗忘因子。[]/缺省=不加权；标量∈(0,1]；或长度=w_eff 的权重
%          · doOrtho  —— 是否执行正交化（默认 true）
%          · condU_th —— 若非空，仅当 cond(未正交 𝐔) > condU_th 时才正交
%          · fixSign  —— 正交化后是否调正列符号（保证 QR 上三角对角非负），默认 true
%
% 输出
% -------------------------------------------------------------------------
%   Unew : 𝐔_new ∈ ℝ^{N×m}，更新后的 DEIM 基；若启用正交化则列正交
%   Pnew : 𝐏_new ∈ 𝕫^{r×1}，更新后的 DEIM 选点（仅替换一处或保持不变）
%
% 算法（对应原文 3.1–3.6 与 4.1–4.2）
% -------------------------------------------------------------------------
% 1) 窗口加权最小二乘（在采样点 𝐒）：
%    · 设权重对角 𝐖^{1/2}，将 𝐅 加权为 𝐅_w = 𝐅·𝐖^{1/2}
%    · 系数矩阵：𝐂_w = 𝐔_old(𝐒,:) \ 𝐅_w
%    · 采样残差：𝐑_w = 𝐔_old(𝐒,:)*𝐂_w − 𝐅_w
%
% 2) Lemma 3.4：对 𝐂_w 做秩揭示 QR 得到 𝐐、𝐑、置换 𝐄，并抽取有效秩
%
% 3) Lemma 3.5：组装小型广义特征问题
%      𝐑̃·(𝐑_w𝐄)^⊤(𝐑_w𝐄)·𝐑̃^⊤ 𝐯 = λ·(𝐑̃𝐑̃^⊤) 𝐯
%    取最大特征值对应向量给出 β 的方向；随后令
%      𝐛𝐞𝐭𝐚 = 𝐐(:,1:r_eff)·𝐯，  𝐚𝐥𝐩𝐡𝐚 = − [ 𝐑_w·𝐂_w^⊤·𝐛𝐞𝐭𝐚 ] / ‖𝐂_w^⊤𝐛𝐞𝐭𝐚‖²
%
% 4) Theorem 3.6：秩-1 基更新
%      𝐔_raw = 𝐔_old + 𝐚𝐥𝐩𝐡𝐚·𝐛𝐞𝐭𝐚^⊤
%
% 5) Alg.2：插值点自适应（**在正交化之前**）
%    · 用列单位化后的 𝐔_raw 与 𝐔_old 计算 diag(𝐔_raw^⊤𝐔_old) 的绝对值，
%      选择最“旋转”的列 i
%    · 以去掉第 i 列的 (Ũ, P̂) 对该列做 DEIM 近似，取残差最大分量位置作为新点
%    · 若新点未在原点集中，则替换之，得 𝐏_new；否则 𝐏_new = 𝐏_old
%
% 6) 可选：thin-QR 正交化（避免干扰第 5 步，置于其后）
%    · 若 opts.condU_th 为空：按 opts.doOrtho 决定是否正交
%    · 若 opts.condU_th 非空：仅当 cond(𝐔_raw) > condU_th 时执行正交
%    · QR: 𝐔_raw = 𝐐𝐑；若 fixSign=true，则令对角非负并吸收到 𝐐 中
%    · 返回 𝐔_new = 𝐐
%
% 数值说明
% -------------------------------------------------------------------------
% · 本函数不对窗口系数做“一致变换”（例如 𝐑^{-1} 的乘法）；若调用方需要在“当步窗
%   口内”保持 𝐔𝐂 的近似完全一致，可在 QR 之后对系数执行相应的右乘变换。
% · 先 updateP 再正交化，可避免正交化引入的列空间内部旋转干扰“旋转度量”与点替换。
% · 采用反斜杠与小型广义特征问题，避免显式求逆；遗忘因子以权重形式进入最小二乘。
%
% 复杂度（主导项）
% -------------------------------------------------------------------------
% · 采样点最小二乘与残差：O(|S|·m·w_eff)
% · 小型广义特征问题：O(m^3)
% · 插值点替换一次（残差扫描）：O(N)
% · 正交化（thin-QR）：O(N·m^2)（按需触发/每步）
%
% 备注
% -------------------------------------------------------------------------
% · 𝐒 与 𝐅 由外部构建：𝐒 为候选集合（含上一步 𝐏_old 与随机 ms 个索引），
%   𝐅 为在 𝐒 上、窗口长度 w_eff 的非线性项采样；本函数聚焦基与点的在线自适应。


if nargin < 5, opts = struct(); end
if ~isfield(opts,'gamma'),   opts.gamma = []; end
if ~isfield(opts,'doOrtho'), opts.doOrtho = true; end
if ~isfield(opts,'condU_th'),opts.condU_th = []; end
if ~isfield(opts,'fixSign'), opts.fixSign = true; end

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
    wcol = ones(1, w_eff);                  % 无权重
elseif isscalar(gamma)
    wcol = gamma .^ ((w_eff-1):-1:0);
else
    wcol = gamma(:).';
    if numel(wcol) ~= w_eff
        error('aDEIM_orth: length(gamma) 必须等于 size(F,2)。');
    end
end
Wsqrt = sqrt(wcol);
Fw = F .* repmat(Wsqrt, size(F,1), 1);      % F_w = F * W^(1/2)

% ---------- (2) 窗口加权最小二乘：系数与残差（在采样点） ----------
rankTol = 1e-14;
Cw   = Uold(S, :) \ Fw;                     % m×w
resw = Uold(S, :) * Cw - Fw;                % |S|×w

% ---------- (3) 对 Cw 做秩揭示 QR ----------
[Q, R, E] = qr(Cw, 0);                      % Q: m×min(m,w), R: min(m,w)×w, E: 置换
nf = norm(R, 'fro');
if nf==0
    Irows = false(size(R,1),1);
else
    Irows = mean(abs(R), 2) / (nf^2) > rankTol;
end
RTilde = R(Irows, :);                        % r_eff × w
r_eff  = size(RTilde,1);

% 【修正 1】E 可能是“置换向量”而非矩阵；统一得到 reswE = resw * E 或 resw(:,E)
if isvector(E)
    % E 为置换向量（长度 w）
    if numel(E) ~= w_eff
        error('aDEIM_orth: qr 返回的置换向量长度与 w 不一致。');
    end
    reswE = resw(:, E);                     % |S|×w
else
    % E 为置换矩阵（w×w）
    reswE = resw * E;                        % |S|×w
end

% 若 r_eff = 0（例如窗口内方差极小/退化），安全退避：本步不更新
if r_eff == 0
    Unew = Uold;
    Pnew = Pold;
    return;
end

RR = RTilde * RTilde.';                     % r_eff×r_eff，SPD

% ---------- (4) 广义特征问题（加权版） ----------
% Mleft = RTilde * (resw*E)' * (resw*E) * RTilde';
Mleft = RTilde * (reswE') * (reswE) * RTilde.';    % r_eff×r_eff

% 数值稳健性：RR 可能接近奇异，eig 的广义问题对称正定右端最稳
% 若 RR 数值不良，采用小正则
if rcond(RR) < 1e-12
    RR = RR + (1e-12 * trace(RR)/max(r_eff,1)) * eye(r_eff);
end

[rMat, eMat] = eig(Mleft, RR);
[~, ord]     = sort(diag(eMat), 'descend');
rMat         = rMat(:, ord);

% 安全性：防止 normBSquare 过小
normBSquare  = rMat(:,1)' * RR * rMat(:,1);
if normBSquare <= eps
    Unew = Uold;
    Pnew = Pold;
    return;
end

% Q 只有前 q=min(m,w) 列可用，取与 RTilde 行数一致的列数
qcols = size(Q,2);
take  = min(qcols, r_eff);
beta  = Q(:, 1:take) * rMat(1:take, 1);     % m×1

% ---------- (5) Theorem 3.6：秩-1 基更新向量 ----------
alpha = -(1/normBSquare) * resw * (Cw' * beta);    % |S|×1

% ---------- (6) 基更新（未正交） ----------
Unew = Uold;
Unew(S, :) = Unew(S, :) + alpha * beta.';          % N×m

% ---------- (7) 插值点更新（在正交化之前） ----------
Pnew = updateP(Unew, Uold, Pold);

% ---------- (8) 可选：QR 正交化（置后） ----------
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
    [Qk, Rk] = qr(Unew, 0);                 % thin-QR 得到列正交基
    if opts.fixSign
        d = sign(diag(Rk)); d(d==0) = 1;    % 对角非负
        Qk = Qk * diag(d);
    end
    Unew = Qk;
end
end