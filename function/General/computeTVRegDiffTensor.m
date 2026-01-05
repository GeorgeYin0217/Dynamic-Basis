function [dATV, ATV, tTV] = computeTVRegDiffTensor(A, k, tspan, options)
% computeTVRegDiffTensor  对三维张量沿时间维（第1维）做 TVRegDiff 求导与去噪
%
% 语义与 computeTVRegDiff 一致，但把矩阵扩展为张量：
%   输入 A : m×r2×r3 的张量（数值数组或 Tensor Toolbox 的 tensor 对象）
%   输出 dATV : (m-2k)×r2×r3 的导数张量
%        ATV  : (m-2k)×r2×r3 的从导数积分重构并对齐均值后的去噪张量
%        tTV  : 1×(m-2k) 的新时间向量
%
% 原理：先把 A 沿第1维外的所有维展平为 m×N 的矩阵（N=r2*r3），
%       然后逐列调用 TVRegDiff，最后再重塑回张量。
%
% 调用格式（与原版一致）：
%   [dATV, ATV, tTV] = computeTVRegDiffTensor(A, k, tspan, options)
%   options = {iter, alph, u0, scale, ep, dx, plotflag, diagflag}
%
% 备注：
% - 若 A 为 tensor，会自动 double(A)。
% - 若 options{6} (dx) 为空，将使用 dt = tspan(2)-tspan(1)。
% - 要求 m >= 3 且 2*k < m。
%
% 依赖：TVRegDiff (Rudin–Osher–Fatemi TV 正则化导数工具)

    % ========== 输入校验 ==========
    if isa(A, 'tensor')
        A = double(A);
    end
    validateattributes(A, {'double','single'}, {'nonempty','ndims',3}, mfilename, 'A', 1);

    [m, r2, r3] = size(A);
    assert(isvector(tspan) && numel(tspan)==m, 'tspan 长度必须等于 size(A,1) = m');
    assert(isscalar(k) && k>=0 && 2*k < m, 'k 非法：需满足 k>=0 且 2*k < m');
    assert(iscell(options) && numel(options)>=2, 'options 至少包含 iter 和 alph');

    % 时间步长
    dt = tspan(2) - tspan(1);

    % ========== 组装 TVRegDiff 参数 ==========
    opts = options(:).';
    if numel(opts) < 8
        opts(end+1:8) = {[]};
    end
    % 若未给 dx，用 dt 替代
    if isempty(opts{6})
        opts{6} = dt;
    end

    % ========== 展平：m × N ==========
    N = r2 * r3;
    A_flat = reshape(A, m, N);

    % ========== 逐列 TVRegDiff ==========
    % dA_flat = zeros(m, N, 'like', A_flat);
    for j = 1:N
        % TVRegDiff(data, iter, alph, u0, scale, ep, dx, plotflag, diagflag)
        dA_flat(:, j) = TVRegDiff( A_flat(:, j), ...
                                   opts{1}, opts{2}, opts{3}, ...
                                   opts{4}, opts{5}, opts{6}, ...
                                   opts{7}, opts{8} );
    end

    % ========== 从导数积分重构并对齐均值 ==========
    Aint_flat = cumsum(dA_flat, 1) * dt;

    idx = (k+1):(m-k);  % 裁剪区间
    for j = 1:N
        delta = mean(Aint_flat(idx, j)) - mean(A_flat(idx, j));
        Aint_flat(:, j) = Aint_flat(:, j) - delta;
    end

    % ========== 裁剪并重塑回张量 ==========
    dATV = reshape(dA_flat(idx, :), m-2*k, r2, r3);
    ATV  = reshape(Aint_flat(idx, :), m-2*k, r2, r3);
    tTV  = tspan(idx);
end