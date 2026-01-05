function [S, U, V, Q, Sigma, A, Phi] = perform_HOSVD_exp(X_normalized, w_sem, r)
    % 输入：
    %   X_normalized - 已标准化的数据张量 (m × n × k)
    %   w_sem        - 权重向量 (n × 1)
    %   r            - 截断向量 [r1, r2, r3]
    %
    % 输出：
    %   S       - 核张量（r1 × r2 × r3）
    %   U, V, Q - 模式-1/2/3 的因子矩阵
    %   Sigma   - 奇异值矩阵，每列为对应模式的前 r_i 个奇异值
    %   A       - 模式-1 展开后的时间因子矩阵 A (m × r1)
    %   Phi     - 模式-1 展开后的空间模态矩阵 Φ ((n·k) × r1)

    % 尺寸
    [m, n, k] = size(X_normalized);
    r1 = r(1);  r2 = r(2);  r3 = r(3);

    %% 空间加权
    W_half = sqrt(w_sem(:));        % n×1
    X_w = X_normalized .* reshape(W_half, [1, n, 1]);

    %% 模式-1 展开并部分 SVD (svds)：得到 U1, S1, V1
    X1 = reshape(X_w, m, n*k);            % m × (n·k)
    [U1, S1, V1] = svds(X1, r1);           % 只取前 r1
    sigma1 = diag(S1);

    % 时间因子矩阵 A 和空间模态矩阵 Phi
    A   = U1 * S1;                         % m × r2r3
    Phi = V1;                              % (n·k) × r2r3

    %% 模式-2 展开并部分 SVD
    X2 = reshape(permute(X_w, [2,1,3]), n, m*k);
    [U2, S2, ~] = svds(X2, r2);
    sigma2 = diag(S2);

    %% 模式-3 展开并部分 SVD
    X3 = reshape(permute(X_w, [3,1,2]), k, m*n);
    [U3, S3, ~] = svds(X3, r3);
    sigma3 = diag(S3);

    %% 因子矩阵截断
    U = U1;            % m × r1
    V = U2;            % n × r2
    Q = U3;            % k × r3

    %% 构造核张量 S
    Xt = tensor(X_w);
    coreT = ttm(Xt, {U.', V.', Q.'}, [1,2,3]);
    S = double(coreT);     % r1 × r2 × r3

    %% 构造奇异值矩阵 Sigma
    Sigma = nan(max([r1,r2,r3]), 3);
    Sigma(1:r1,1) = sigma1;
    Sigma(1:r2,2) = sigma2;
    Sigma(1:r3,3) = sigma3;
end
