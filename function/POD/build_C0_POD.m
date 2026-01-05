function C0 = build_C0_POD(data)
% buildC0  从结构体数组 data 中提取每个元素的 sigma 矩阵，
%          读取它们的首列，计算各行在 p 个样本间的平均值 λ，
%          构建对角矩阵 Λ = diag(λ)，并重复拼接得到 C0。
%
% 输入：
%   data — 长度为 p 的结构体数组，每个 data(k).sigma 均为同尺寸 m×n 矩阵
%
% 输出：
%   C0   — 大矩阵，尺寸 (p·m)×(p·m)，由 M = Λᵀ·Λ 重复拼接而成

    % 样本数量
    p = numel(data);
    % 每个 sigma 矩阵的行数和列数
    [~, n_sigma] = size(data(1).sigma);
    m = size(data(1).X_tensor,1);

    % 1) 横向拼接所有 sigma，得到 m × (n_sigma·p)
    sigma_block = [data.sigma];

    % 2) 抽取每块的第 1 列，步长为 n_sigma，得到 m × p 矩阵
    %    sigma_block(:,1:n_sigma:end) 等价于取每个 data(k).sigma 的首列
    first_cols = sigma_block(:, 1 : n_sigma : end);   % 大小 = m×p

    % 3) 逐行平均，得到 m×1 的 λ 向量
    lambda = mean(first_cols, 2);                     % 大小 = m×1

    % 4) 构建对角矩阵 Λ = diag(λ)
    Lambda = diag(lambda);                            % 大小 = m×m

    % 5) 计算 M = Λᵀ·Λ（这里 Λ 是对角，等同于 diag(λ.^2)）
    M = Lambda' * Lambda/(m-1);                             % 大小 = m×m

    % 6) 在行列方向上各重复 p 次，得到 (p·m)×(p·m) 的 C0
    C0 = repmat(M, p, p);
end
