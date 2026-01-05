function X_tensor_all = replicate_samples_POD(X_tensor_scatter, p)
% replicate_samples 直接复制原始张量 p 次，不添加噪声
%
% 输入：
%   X_tensor_scatter : 原始数据张量，尺寸 [m, n, k]
%   p                : 复制次数（正整数）
%
% 输出：
%   X_tensor_all     : 复制后的张量，尺寸 [p, m, n, k]

    if ~(isscalar(p) && p>=1 && floor(p)==p)
        error('p 必须是正整数');
    end
    if ndims(X_tensor_scatter) ~= 3
        error('X_tensor_scatter 必须是三维张量 [m,n,k]');
    end

    [m, n, k] = size(X_tensor_scatter);
    % 先扩展一维再复制
    X_tensor_all = repmat(reshape(X_tensor_scatter, [1, m, n, k]), [p, 1, 1, 1]);
end
