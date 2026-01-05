function animate_spatial_variation_heatmap(X, coords, p_idx, k_idx, t_range, grid_res)
% animate_spatial_variation_heatmap  绘制热力图动画（不显示散点）
%
% 输入：
%   X        - 数据张量，大小 p × m × n × k
%   coords   - 空间节点坐标矩阵，大小 n × 2 ([x, y])
%   p_idx    - 要绘制的实验编号（1≤p_idx≤p）
%   k_idx    - 要绘制的场维度编号（1≤k_idx≤k）
%   t_range  - 时间索引区间 [a, b]，1≤a≤b≤m
%   grid_res - 热图网格分辨率，如 [100, 100]

% 提取尺寸
[~, m, n, ~] = size(X);

% 检查输入合法性
assert(p_idx >= 1 && p_idx <= size(X,1), 'p_idx 超出范围');
assert(k_idx >= 1 && k_idx <= size(X,4), 'k_idx 超出范围');
assert(numel(t_range)==2 && t_range(1)>=1 && t_range(2)<=m && t_range(1)<=t_range(2), ...
    't_range 必须为 [a,b] 且 1≤a≤b≤m');
assert(numel(grid_res)==2, 'grid_res 应为 [nx, ny]');

% 准备插值网格
x = coords(:,1);
y = coords(:,2);
xmin = min(x); xmax = max(x);
ymin = min(y); ymax = max(y);
xi = linspace(xmin, xmax, grid_res(1));
yi = linspace(ymin, ymax, grid_res(2));
[Xi, Yi] = meshgrid(xi, yi);

% 创建动画图窗
figure;
colormap parula
for t = t_range(1):t_range(2)
    % 取出第 p_idx 次实验，第 k_idx 维度，第 t 时间点的数据
    V = squeeze( X(p_idx, t, :, k_idx) );  % n×1 向量
    
    % 插值到规则网格
    Vq = griddata(x, y, V, Xi, Yi, 'natural');
    
    % 绘制热力图
    imagesc(xi, yi, Vq);
    axis equal tight;
    set(gca,'YDir','normal');
    colorbar;
    title(sprintf('Experiment %d, Dim %d, t = %d', p_idx, k_idx, t));
    xlabel('X'); ylabel('Y');
    
    drawnow;
    % 捕获帧（如果需要保存或制作视频，可用 getframe）
    % F(t - t_range(1) + 1) = getframe(gcf);
end

end
