function X_tensor_scatter = scatter_interpolate_POD(X_all, grid_coords, coords_scatter, method)
% INTERPOLATE_SCATTER_GENERAL  将格点快照 X_all 插值到任意散点 coords_scatter
% 通用到第三维度 K，可插值任意场分量。
%
% 输入：
%   X_all          - M×N×K 张量，N = 网格点数，K = 场分量数
%   grid_coords    - N×2 矩阵，每行是 [x, y] 网格坐标
%   coords_scatter - P×2 矩阵，每行是待插值 [x, y]
%   method (opt.)  - 插值方法：'linear' (默认), 'nearest', 'cubic'
%
% 输出：
%   X_tensor_scatter - M×P×K 张量，第 3 维是对应场分量的插值结果

    if nargin < 4 || isempty(method)
        method = 'linear';
    end

    [M, N, K] = size(X_all);
    P = size(coords_scatter, 1);
    assert(size(grid_coords, 1) == N, ...
        'grid_coords 的行数必须等于 X_all 的第 2 维大小.');

    % 预分配结果
    X_tensor_scatter = nan(M, P, K);

    % 对每个时间快照分别插值
    for ti = 1:M
        % 对每个分量构造插值并评估
        for ki = 1:K
            vals = X_all(ti, :, ki).';  % N×1 列向量
            F = scatteredInterpolant( ...
                grid_coords(:,1), grid_coords(:,2), vals, ...
                method, 'none');
            X_tensor_scatter(ti, :, ki) = ...
                F(coords_scatter(:,1), coords_scatter(:,2)).';
        end
    end
end
