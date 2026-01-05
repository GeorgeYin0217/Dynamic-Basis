function [S, U, V, Q] = perform_HOSVD(X_normalized, w_t , W_sem, r)
    % 输入：
    % X_tensor - 已标准化的数据张量 (m × n × k)
    % w_t       - 时间权重向量(m × 1)
    % W_sem    - 权重向量 (n × 1)
    % r        - 截断向量，列向量 [r1, r2, r3] 表示三个模态的截断阶数
    
    % 输出：
    % S       - 核张量（r1 × r2 × r3）
    % U, V, Q - 通过HOSVD得到的三个模态矩阵

    % 初始化
    [m, n, k] = size(X_normalized);

    %% 加权
    % sqrt(w_t) × 时间维，sqrt(W_sem) × 空间维
    D_half = sqrt(w_t);           %  w_t 是向量，size = m×1
    W_half = sqrt(W_sem(:));     % size = n×1

    % 一步张量运算：同时对时间维和空间维加权
    Xw = X_normalized .* reshape(D_half, [m,1,1]) .* reshape(W_half, [1,n,1]);

    %% HOSVD

    % 1. 用加权张量 Xw 进行 HOSVD
    % 模式-1 展开 (时间模式)
    X1 = reshape(Xw, m, n*k);    % m × (n·k)
    [U1, ~, ~] = svd(X1, 'econ');

    % 模式-2 展开 (空间模式)
    X2 = reshape(permute(Xw, [2,1,3]), n, m*k);  % n × (m·k)
    [U2, ~, ~] = svd(X2, 'econ');

    % 模式-3 展开 (场模式)
    X3 = reshape(permute(Xw, [3,1,2]), k, m*n);  % k × (m·n)
    [U3, ~, ~] = svd(X3, 'econ');

    % 取截断阶数
    r1 = r(1);  r2 = r(2);  r3 = r(3);

    % 截断U、V、Q矩阵
    U = U1(:, 1:r1);
    V = U2(:, 1:r2);
    Q = U3(:, 1:r3);

    %% 2. 一步到位计算核心张量
    Xt = tensor(Xw);  % 使用Tensor Toolbox
    coreT = ttm(Xt, {U.', V.', Q.'}, [1,2,3]);
    S = double(coreT);     % r1 × r2 × r3
end