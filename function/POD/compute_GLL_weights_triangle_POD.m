function [unique_coords, W_s, J_s] = compute_GLL_weights_triangle_POD(coordinates, elements, N_GLL, use_parallel)
% COMPUTE_GLL_WEIGHTS_TRIANGLE  计算三角形单元 GLL 唯一节点及聚合权重
%
%   输入参数：
%     coordinates   - nNodes×2 顶点物理坐标矩阵，每行 [x, y]
%     elements      - 3×nElems 三角形单元连通性矩阵，每列为三角形的顶点索引
%     N_GLL         - 参考单元中每维 GLL 点数
%     use_parallel  - 并行计算标识，true 表示使用并行，false 表示串行
%
%   输出参数：
%     unique_coords - nUnique×2 唯一 GLL 点的物理坐标
%     W_s           - nUnique×1 每个节点的聚合空间权重
%     J_s           - nUnique×1 每个节点的聚合雅可比行列式

% 1) 调整三角形网格连通性，保证后两行为奇异边
[~, adjust_elems] = adjust_elements_Tri_2D(elements);

% 2) 获取参考单元 GLL 节点及权重
[points0, weights0] = get_GLL_nodes_weights(N_GLL, 2);
% 按 y 优先、x 次序排序，避免负雅可比问题
[points, sortIdx] = sortrows(points0', [2, 1]);
weights = weights0(sortIdx);

% 3) 去除映射后奇异点并重新分配权重
[filtered_points, filtered_weights, lambda] = adjust_GLLweights_2D(points, weights);

% 4) 将 GLL 点映射到物理三角形单元，并计算雅可比
projected_points = map_to_triangle_elements_2D( filtered_points, filtered_weights, ...
    coordinates, adjust_elems, lambda,use_parallel);

% 5) 合并所有单元的 GLL 数据: [x, y, w_ref, J_elem]
all_points = vertcat(projected_points{:});

% 6) 四舍五入到容差后提取唯一坐标
tol = 1e-10;
all_rounded = round(all_points(:,1:2) / tol) * tol;
[unique_coords, ~, ic] = unique(all_rounded, 'rows', 'stable');
num_unique = size(unique_coords, 1);

% 7) 聚合空间权重和雅可比行列式
W_s = accumarray(ic, all_points(:,3), [num_unique, 1]);
J_s = accumarray(ic, all_points(:,4), [num_unique, 1]);

end
