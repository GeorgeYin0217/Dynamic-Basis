function [unique_coords, W_s, J_s] = compute_GLL_weights_quad_POD(coordinates, elements, N_GLL, use_parallel)
% COMPUTE_GLL_WEIGHTS 计算唯一 GLL 插值点坐标及聚合权重
% 
%   [unique_coords, W_s, J_s] = compute_GLL_weights(coordinates, elements, N_GLL, use_parallel)
%   
%   输入参数：
%     coordinates   - n×2 节点物理坐标矩阵
%     elements      - 4×n 单元连通性矩阵, 节点按照与原点距离从大到小编号, 连通性按照网格逆时针排列
%     N_GLL         - 参考单元中每维 GLL 点数
%     use_parallel  - 并行计算标识，true 表示使用并行，false 表示串行
%   
%   输出参数：
%     unique_coords - nUnique×2 唯一 GLL 点的物理坐标
%     W_s           - nUnique×1 每个点的聚合空间权重
%     J_s           - nUnique×1 每个点的聚合雅可比行列式

% 1) 获取参考单元 GLL 节点及权重
[points0, weights0] = get_GLL_nodes_weights(N_GLL, 2);

% 2) 按 y 轴优先、x 轴次序排序，防止负雅可比
[points, sortIdx] = sortrows(points0', [2, 1]);  % points: N_GLL^2×2
weights = weights0(sortIdx);

% 3) 将参考单元 GLL 点映射到物理单元，并计算雅可比行列式
%    map_to_physical_elements_2D 的第一个输入为并行标识
projected_points = map_to_physical_elements_2D( points, weights, coordinates, elements, use_parallel);

% 4) 合并所有单元的 GLL 信息：
%    all_points: (nElems * N_GLL^2)×4 列分别为 [x, y, w_ref, J_elem]
all_points = vertcat(projected_points{:});

% 5) 四舍五入到容差后提取唯一坐标
tol = 1e-10;
all_rounded = round(all_points(:,1:2) / tol) * tol;
[unique_coords, ~, ic] = unique(all_rounded, 'rows', 'stable');
num_unique = size(unique_coords, 1);

% 6) 累加聚合空间权重和雅可比行列式
W_s = accumarray(ic, all_points(:,3), [num_unique, 1]);
J_s = accumarray(ic, all_points(:,4), [num_unique, 1]);

end
