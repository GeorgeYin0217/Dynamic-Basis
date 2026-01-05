function [S, U, V,Vr, Q] = perform_TuckerALS(X_w,w_sem, r)
% 使用 Tensor Toolbox 的 tucker_als 进行张量分解（含空间加权）
%
% 输入：
%   X_w          : 已标准化和加权的数据张量 (m × n × k)
%   w_sem        : 空间权重向量 (n × 1)
%   r            : 截断向量 [r1, r2, r3]
%
% 输出：
%   S            : 核张量（r1 × r2 × r3，double）
%   U, V, Q      : 模式-1/2/3 的因子矩阵
%   Vr           : 真实的物理特征向量
%
% 说明：
%   1) 先对第2模（空间维）按 sqrt(w_sem) 做加权，再用 tucker_als 分解。
%   2) 为得到对原始未加权数据的因子矩阵，返回时将第2模因子做 V = diag(1./sqrt(w))*V_weighted 的还原。
%
% 依赖：
%   Tensor Toolbox (tucker_als / tensor)

    % 尺寸与检查
    [m, n, k] = size(X_w);
    if numel(w_sem) ~= n
        error('w_sem 的长度应为 n（空间点数）。');
    end
    if numel(r) ~= 3
        error('r 应为长度为3的向量：[r1 r2 r3]。');
    end

    % ---- 空间加权（第2模）----
    W_half = sqrt(w_sem(:));                % n×1

    % ---- tucker_als 参数 ----
    opts = struct();
    opts.init     = 'nvecs';    % 稳健初始化（HOSVD/n-vecs）
    opts.dimorder = [3 2 1];    % 先小维度（场）再空间再时间
    opts.tol      = 1e-6;       % 收敛阈值
    opts.maxiters = 200;        % 最大迭代
    opts.printitn = 1;          % 打印频率（调参期方便观察）

    % ---- 进行 Tucker-ALS 分解（在加权空间上）----
    Xt = tensor(X_w);
    M = tucker_als(Xt, r, opts);   % M.core 为核张量，M.U{1,2,3} 为因子

    % ---- 提取因子并将第2模因子还原回未加权空间 ----
    U = M.U{1};        % 模式-1（时间）因子：m × r1
    V = M.U{2};       % 模式-2（空间）因子（加权空间下）：n × r2
    Q = M.U{3};        % 模式-3（场）因子：k × r3

    % 避免除零（若有极小权重）
    W_half_safe = W_half;
    W_half_safe(W_half_safe == 0) = eps;

    % 还原：V = diag(1./W_half) * Vw
    Vr = bsxfun(@rdivide, V, W_half_safe);

    % ---- 核张量 ----
    S = double(M.core);  % r1 × r2 × r3
end
