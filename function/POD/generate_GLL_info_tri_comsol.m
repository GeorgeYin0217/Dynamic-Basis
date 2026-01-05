function [unique_coords, W_s, J_s, coordinates, adjust_elems] = generate_GLL_info_tri_comsol(model, N_GLL, use_parallel, mesh_tag)
    % 获取网格节点的坐标以及索引编号
    [~, data] = mphmeshstats(model, mesh_tag); % 使用字符输入mesh_tag来指定网格标签
    coordinates = data.vertex'; % 获取网格节点坐标
    elements = data.elem{2} + 1; % 获取三角形网格节点的联通关系，matlab索引从1开始，需加1

    % 调整三角形网格的单元连通性顺序，使其后两行节点表示为奇异边
    [~, adjust_elems] = adjust_elements_Tri_2D(elements);

    % 获取标准区间内二维GLL插值点的坐标以及权重
    [points0, weights0] = get_GLL_nodes_weights(N_GLL, 2);
    % y优先，避免雅可比变负
    [points, sortindex] = sortrows(points0', [2, 1]);
    % 对应的调整权重的排列顺序
    weights = weights0(sortindex);

    % 去除三角形网格映射的奇点并重新分配权重
    [filtered_points, filtered_weights, lambda] = adjust_GLLweights_2D(points, weights);

    % 将GLL点映射到物理单元上，并且计算雅可比行列式
    projected_points = map_to_triangle_elements_2D(filtered_points, filtered_weights, ...
        coordinates, adjust_elems, lambda, use_parallel);  % 直接传递并行标识

    % 将所有单元的节点信息整合到一个大矩阵 all_points
    all_points = vertcat(projected_points{:});

    % 获取唯一坐标及其索引
    tol = 1e-10;  % 设置容差
    all_points_rounded = round(all_points / tol) * tol;
    [unique_coords, ~, ic] = unique(all_points_rounded(:, 1:2), 'rows', 'stable');
    num_unique = max(ic);

    % 向量化计算空间权重 W_s 和 雅可比矩阵 J_s
    W_s = accumarray(ic, all_points(:, 3), [num_unique, 1]);
    J_s = accumarray(ic, all_points(:, 4), [num_unique, 1]);
end
