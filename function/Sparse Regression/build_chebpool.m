function chebpool = build_chebpool(X, dX, opts)
% build_chebpool  基于切比雪夫张量积库的函数库（设计矩阵）构造；按需执行“加权列标准化”
% ------------------------------------------------------------------------------------------------
% 【功能】
%   - 将状态样本 X（逐维缩放到 [-1,1]）映射到切比雪夫张量积基，构造设计矩阵 Phi；
%   - 支持“张量盒（逐维上界）”与“总次数上界（可限交互阶）”两种指数集；
%   - 若 opts.DoStandardize=true，则执行“行加权 + 列标准化”，并仅在此情况下保存权重与列缩放信息；
%   - 若 opts.DoStandardize=false，则不做加权/标准化，仅输出原始 Phi 与 targets=dX（不保存权重相关信息）。
%
% 【输入】
%   X    : (m x r)  状态样本（每行一个时间点，列为 r 个状态分量）
%   dX   : (m x r)  对应时间点的导数（拟合目标）
%   opts : 结构体（未提供的字段按默认值处理）
%       .basis_type   : 'box' | 'total_degree'                              [默认: 'box']
%       .p            : 若 'box'：标量或 1xR 向量（逐维最高次数 p_j）；
%                       若 'total_degree'：标量（总次数上界 p_tot）         [默认: 3]
%       .Interact     : 交互阶上限 ||nu||_0 <= s（仅 total_degree 生效）    [默认: r]
%       .DoStandardize: 是否执行“加权列标准化”                              [默认: true]
%       .Weighting    : 'none' | 'cheb' （仅在 DoStandardize=true 时使用）   [默认: 'none']
%       .Alpha        : 行权重参数 α（仅在 DoStandardize=true 且 'cheb' 时） [默认: 0.0]
%       .WeightCap    : 行权重截断上限（仅在 DoStandardize=true 时）         [默认: 50]
%
% 【输出】chebpool : 结构体（仅保留必要信息，避免冗余）
%   —— 始终提供 —— 
%   .Phi        (m x P)   设计矩阵（若标准化开启，则为加权标准化后的 Phi；否则为原始 Phi）
%   .targets    (m x r)   拟合目标（若标准化开启，则为 W^(1/2)*dX；否则为 dX）
%   .Lambda     (P x r)   多指数列表（列序约定“最后一维最快”）
%   .basis_type / .p_vec / .p_tot / .s_interact / .Z / .x_min / .x_max / .last_dim_fastest / .pi
%
%   —— 仅在 DoStandardize=true 时额外提供 —— 
%   .sqrt_w     (m x 1)   行权重平方根（W = diag(sqrt_w.^2)）
%   .D          (P x 1)   列缩放因子（D_j = 1 / || W^(1/2) Phi_raw(:,j) ||_2）
%   .map_beta_to_c         系数映射句柄：c = D .* beta   （仅列缩放时成立）
%
% 【列序约定】
%   “按行 Kronecker 从左到右累乘”，最终第 r 维最快。r=2 时：iota(nu1,nu2) = 1 + nu1*(p2+1) + nu2。
% ------------------------------------------------------------------------------------------------
% WeightCap  —— 行权重截顶系数（标量 > 0，建议范围：10~100；设为 Inf 表示不截顶）
% 目的：在采用 Chebyshev 风格行权重时，抑制 |z|≈1 处权重的“爆炸”，防止少数样本主导拟合并恶化
%      条件数，从而提升数值稳定性与有效样本量。
%
% 背景：原始行权重定义为
%   w_s = prod_j (1 - z_{sj}^2)^(-alpha/2)
% 然后进行“截顶 + 归一化均值”的稳健化处理：
%   w_s := min( w_s, WeightCap * mean(w) );     % 截顶：限制个别超大权重
%   w_s := w_s / mean(w);                        % 归一化：使权重均值为 1
% 实际用于构造设计矩阵的是 sqrt_w = sqrt(w_s)，即 W = diag(sqrt_w.^2)。
%
% 取值含义：
%   - WeightCap = 1     : 最保守的截顶，任何样本权重都不高于均值（不会“抬高”任何样本）。
%   - 1 < WeightCap < ∞ : 允许适度提升端点等样本的权重，但受到上限约束（常用 10~100）。
%   - WeightCap = Inf   : 不截顶，完全按原始权重使用（可能导致极端大权重与不稳定）。
%
% 何时不应使用截顶：
%   - 若你在 CGL 张量网格上，且需要“离散正交”（Clenshaw–Curtis 的端点半权），此时应使用
%     精确的离散求积权而不是本 Chebyshev 连续权的近似；这类场景不应再做截顶或重新归一化。
%
% 诊断与调参建议：
%   - 监控 max(w)/mean(w) 是否过大、cond(Phi' * W * Phi) 是否异常、以及有效样本量
%     N_eff = (sum w)^2 / sum(w.^2)。若 N_eff 偏小或条件数偏大：
%       · 增大 WeightCap（放宽截顶）或减小 Alpha（减轻端点放大），
%       · 或改用白化/QR（进一步降低列相关性，但会降低原基的可解释性）。
% ------------------------------------------------------------------------------------------------

    % ---------- 基本检查 ----------
    if nargin < 3, error('调用方式：chebpool = build_chebpool(X, dX, opts)'); end
    [m, r] = size(X);
    if ~isequal(size(dX), [m, r]), error('dX 尺寸必须与 X 相同（m x r）。'); end

    % ---------- 读取 opts ----------
    basis_type   = get_opt(opts, 'basis_type',   'box');
    p            = get_opt(opts, 'p',            3);
    s_interact   = get_opt(opts, 'Interact',     r);
    doStandard   = get_opt(opts, 'DoStandardize', true);
    weighting    = lower(string(get_opt(opts, 'Weighting', 'none')));  % 仅在 doStandard=true 时生效
    alpha        = get_opt(opts, 'Alpha',        0.0);
    cap_factor   = get_opt(opts, 'WeightCap',    50);

    switch lower(string(basis_type))
        case "box"
            if isscalar(p), p_vec = repmat(p, 1, r); else, p_vec = reshape(p,1,[]); end
            if numel(p_vec) ~= r
                error('basis_type=''box'' 时，opts.p 必须为标量或 1xR 向量（逐维最高次数 p_j）。');
            end
            p_tot = [];
            p_box = p_vec;
        case "total_degree"
            if ~isscalar(p), error('basis_type=''total_degree'' 时，opts.p 必须为标量（总次数上界）。'); end
            p_tot = round(p);
            p_vec = [];
            p_box = repmat(p_tot, 1, r);     % 先按盒形上界构表，再择列
        otherwise
            error('未知的 basis_type: %s', basis_type);
    end

    % ---------- 1) X -> Z 缩放到 [-1,1]^r ----------
    x_min = min(X, [], 1);
    x_max = max(X, [], 1);
    range = x_max - x_min;  range(range==0) = 1;
    Z = 2*(X - x_min) ./ range - 1;

    % ---------- 2) 各维切比雪夫表 Phi^(j) ----------
    Phi_cell = cell(1, r);
    for j = 1:r
        pj = p_box(j);
        zj = Z(:, j);
        Phi_j = zeros(m, pj+1);
        Phi_j(:,1) = 1;                 % T0
        if pj >= 1, Phi_j(:,2) = zj; end% T1
        for n = 2:pj                     % 递推：T_{n+1} = 2 z T_n - T_{n-1}
            Phi_j(:,n+1) = 2*zj.*Phi_j(:,n) - Phi_j(:,n-1);
        end
        Phi_cell{j} = Phi_j;
    end

    % ---------- 3) 盒形全集设计矩阵 Phi_box（按行 Kronecker，最后一维最快） ----------
    P_box  = prod(p_box + 1);
    Phi_box = zeros(m, P_box);
    for s = 1:m
        row_feat = Phi_cell{1}(s, :);
        for j = 2:r
            row_feat = kron(row_feat, Phi_cell{j}(s, :));   % 新加入的维在这一层变为“最快”
        end
        Phi_box(s, :) = row_feat;
    end

    % ---------- 4) 盒形多指数列表（列序一致）并择列 ----------
    Lambda_box = enumerate_box_indices(p_box);  % (P_box x r)
    switch lower(string(basis_type))
        case "box"
            keep = true(P_box,1);
        case "total_degree"
            keep = sum(Lambda_box, 2) <= p_tot;
            if s_interact < r
                keep = keep & (sum(Lambda_box > 0, 2) <= s_interact);
            end
    end
    Phi_raw = Phi_box(:, keep);     % (m x P)
    Lambda  = Lambda_box(keep, :);  % (P x r)
    P       = size(Phi_raw, 2);

    % ---------- 5) 依据 DoStandardize 决定是否执行“行加权 + 列标准化” ----------
    if doStandard
        % 行权重（仅此分支下生效）
        switch weighting
            case "none"
                sqrt_w = ones(m,1);
            case "cheb"
                % w_s = ∏_j (1 - z_{sj}^2)^(-alpha/2)，对数域、截断、归一化
                Z2 = 1 - Z.^2;  Z2 = max(Z2, eps);
                logw = (-alpha/2) * sum(log(Z2), 2);
                w = exp(logw);
                w = min(w, cap_factor * mean(w));
                sqrt_w = sqrt(w / mean(w));
            otherwise
                error('未知的 Weighting: %s', weighting);
        end

        % 列标准化：D_j = 1 / || W^(1/2) Phi_raw(:,j) ||_2
        D = zeros(P,1);
        for j = 1:P
            col = Phi_raw(:,j);
            D(j) = 1 / sqrt( max( (sqrt_w .* col)' * (sqrt_w .* col), eps) );
        end

        % 最终输出（已加权标准化）
        Phi_out   = (sqrt_w .* Phi_raw) .* reshape(D', 1, []);   % W^(1/2) * Phi_raw * diag(D)
        targets   = sqrt_w .* dX;

    else
        % 不做任何加权/标准化：仅输出原始 Phi 与 dX
        Phi_out = Phi_raw;
        targets = dX;
    end

    % ---------- 6) 打包输出（仅保留必要信息） ----------
    chebpool = struct();
    chebpool.Phi       = Phi_out;       % 唯一的设计矩阵
    chebpool.targets   = targets;       % 唯一的目标矩阵
    chebpool.Lambda    = Lambda;        % 列到多指数映射
    chebpool.basis_type = char(basis_type);
    chebpool.p_vec     = p_box;
    chebpool.p_tot     = [];
    if exist('p_tot','var') && ~isempty(p_tot), chebpool.p_tot = p_tot; end
    chebpool.s_interact = s_interact;
    chebpool.Z         = Z;
    chebpool.x_min     = x_min;
    chebpool.x_max     = x_max;
    chebpool.last_dim_fastest = true;
    chebpool.pi        = compute_pi(p_box);   % 混合进制步长

    % 仅在标准化分支下，附加必要的加权信息与系数映射
    if doStandard
        chebpool.sqrt_w  = sqrt_w;                 % 行权重 sqrt
        chebpool.D       = D;                      % 列缩放因子
        chebpool.map_beta_to_c = @(beta) chebpool.D(:) .* beta;  % c = D .* beta
    end

% ============================== 内部子函数 ==============================
    function val = get_opt(s, name, default_val)
        if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
            val = s.(name);
        else
            val = default_val;
        end
    end

    function Pi = compute_pi(pvec)
        rloc = numel(pvec);
        Pi = ones(1, rloc);
        for jj = rloc-1:-1:1
            Pi(jj) = (pvec(jj+1)+1) * Pi(jj+1);
        end
    end

    function L = enumerate_box_indices(pvec)
        % 生成与 Phi_box 列序一致的多指数列表（最后一维最快）
        rloc   = numel(pvec);
        counts = pvec + 1;
        Ptot   = prod(counts);
        L = zeros(Ptot, rloc);
        for idx = 0:Ptot-1
            q = idx;
            for jj = 1:rloc
                stride = prod(counts(jj+1:end)); if isempty(stride), stride = 1; end
                L(idx+1, jj) = floor(q / stride);
                q = q - L(idx+1, jj) * stride;
            end
        end
    end
end