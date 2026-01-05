function [coordinates, elements] = generate_mesh_POD(L, n, meshType)
% GENERATE_MESH 生成二维均匀网格，支持四边形（quad）和三角形（tri）
%
%   [coordinates, elements] = generate_mesh(L, n, meshType)
%
%   输入参数：
%     L        - 空间域长度（正方形区域边长）
%     n        - 每维网格节点数量（不含重复终点）
%     meshType - 网格类型标识字符串，'quad' -> 四边形，'tri' -> 三角形
%
%   输出参数：
%     coordinates - N×2 的节点坐标矩阵，每行 [x, y]
%     elements    - 元素连通性矩阵（quad:4×nElems，tri:3×nElems）

% 1. 构造均匀笛卡尔节点
x2 = linspace(-L/2,L/2, n+1);  % 包含端点
x  = x2(1:n);                   % 去除最后一点，方便周期性处理
y  = x;
[X, Y] = meshgrid(x, y);
coords = [X(:), Y(:)];          % 原始坐标矩阵 N×2
N = n * n;

% 2. 按到原点距离升序编号
d = hypot(coords(:,1), coords(:,2));
[~, sortIdx] = sort(d);
nodeID = zeros(N,1);
nodeID(sortIdx) = 1:N;
% 重排后的节点坐标，编号 1…N
coordinates = coords(sortIdx, :);

% 3. 构造 (n-1)×(n-1) 的单元索引基础
[I, J] = ndgrid(1:n-1, 1:n-1);
idx_bl = (J-1)*n + I;           % 左下
idx_br = idx_bl + 1;            % 右下
idx_tl = idx_bl + n;            % 左上
idx_tr = idx_tl + 1;            % 右上

switch lower(meshType)
    case 'quad'
        % 四边形单元：4×nElems，按逆时针排列
        elements = [
            nodeID(idx_bl(:)).'; ... % 左下
            nodeID(idx_tl(:)).'; ... % 左上
            nodeID(idx_tr(:)).'; ... % 右上
            nodeID(idx_br(:)).'      % 右下
        ];
    case 'tri'
        % 将每个方格拆成两个三角形（逆时针）
        idx_bl = idx_bl(:);
        idx_br = idx_br(:);
        idx_tr = idx_tr(:);
        idx_tl = idx_tl(:);
        % 三角形1 (左下→右上→右下)
        tri1 = [
            nodeID(idx_bl).';
            nodeID(idx_tr).';
            nodeID(idx_br).'
        ];
        % 三角形2 (左下→左上→右上)
        tri2 = [
            nodeID(idx_bl).';
            nodeID(idx_tl).';
            nodeID(idx_tr).'
        ];
        elements = [tri1, tri2];
    otherwise
        error('Unknown meshType: choose ''quad'' or ''tri''');
end
end
