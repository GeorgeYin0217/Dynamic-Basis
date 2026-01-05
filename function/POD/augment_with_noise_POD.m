function X_tensor_all = augment_with_noise_POD(X_tensor_scatter, p, mu, Sigma, rng_seed)
% augment_with_noise 生成带噪声的 p 个重复实验张量
%
% 输入：
%   X_tensor_scatter : 原始数据张量，尺寸 [m, n, k]
%   p                : 生成样本数量（重复次数）
%   mu               : 噪声的均值，向量长度 k (可以是 1×k 或 k×1)
%   Sigma            : 噪声的协方差矩阵，尺寸 k×k
%   rng_seed         : （可选）随机种子，用于可复现性
%
% 输出：
%   X_tensor_all     : 加噪后样本张量，尺寸 [p, m, n, k]
%
% 说明：
%   在每个 time-space 点上，对原始的 k 维场添加独立但在场维度上有协方差结构的
%   多元高斯噪声。

    if nargin < 5
        % 不设置种子则用默认
    else
        rng(rng_seed);
    end

    % 维度展开
    [m, n, k] = size(X_tensor_scatter);
    if numel(mu) ~= k
        error('mu 的长度必须等于第3维 k');
    end
    if any(size(Sigma) ~= [k, k])
        error('Sigma 必须为 k×k 的协方差矩阵');
    end

    % 预分配输出
    X_tensor_all = zeros(p, m, n, k);

    % 预采样每个 time-space 点上所需的噪声：总点数 = m * n
    Npoints = m * n;

    % 预分解协方差，用于高效采样
    % 使用 chol 或 eig 分解以保证数值稳定性
    [V, D] = eig((Sigma + Sigma.')/2); % 对称化
    D = max(diag(D), 0); % 防止负小数
    L = V * diag(sqrt(D)); % 使得 L*L' = Sigma

    % 展开原始到 (m*n)×k 以便广播
    X_flat = reshape(X_tensor_scatter, [m*n, k]);  % 每行是一个 location 的 k 维场

    for i = 1:p
        % 对每个 time-space 点生成独立的多元高斯噪声
        % 标准正态
        Z = randn(Npoints, k);           % (m*n) × k, 每行独立 N(0,I)
        noise = (Z * L.') + reshape(mu, [1, k]); % 变换后每行 ~ N(mu, Sigma)

        % 加噪：保持原始结构（广播原始各点到对应位置）
        X_noisy_flat = X_flat + noise;  % (m*n)×k

        % 还原到 m×n×k
        X_noisy = reshape(X_noisy_flat, [m, n, k]);

        X_tensor_all(i, :, :, :) = X_noisy;
    end
end
