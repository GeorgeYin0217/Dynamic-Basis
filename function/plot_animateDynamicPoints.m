function plot_animateDynamicPoints(DEIM, coords, f_idx, t_idx, fps)
% PLOT_ANIMATEDYNAMICPOINTS  动画展示“时变魔法点”的空间位置
% -------------------------------------------------------------------------
% 用法：
%   plot_animateDynamicPoints(DEIM, coords, f_idx, t_idx)
%   plot_animateDynamicPoints(DEIM, coords, f_idx, t_idx, 30) % 自定义帧率
%
% 输入：
%   DEIM    : 结构体，要求存在字段 field，其中：
%             DEIM.field(i).P_all 为一个 cell，按时间存放索引向量
%             （可为 1×T 或 T×1 等形状，元素为坐标索引，指向 coords 的行）
%   coords  : n×2 的 [x,y] 坐标，顺序与索引一致
%   f_idx   : 需要绘制的场索引（整数标量）
%   t_idx   : 要播放的时间帧下标向量（元素在 1…T 之间，按给定顺序播放）
%   fps     : （可选，默认 15）帧率，用于控制动画播放速度
%
% 说明：
%   - 图中文字为英文；
%   - 背景以浅灰显示全部点，当前帧的“魔法点”以红色实心圆显示；
%   - 自动裁剪/纠正 t_idx 越界，忽略非法索引（<1 或 >n）。

% --------------------------- 输入检查 ---------------------------
if ~isstruct(DEIM) || ~isfield(DEIM, 'field')
    error('DEIM 必须为含字段 field 的结构体。');
end
if nargin < 4 || isempty(t_idx)
    error('t_idx 不能为空。');
end
if ~isscalar(f_idx) || f_idx < 1 || f_idx ~= round(f_idx) || f_idx > numel(DEIM.field)
    error('f_idx 必须为 1…numel(DEIM.field) 的整数标量。');
end
coords = double(coords);
if size(coords,2) ~= 2
    error('coords 必须为 n×2。');
end
n = size(coords,1);

% --------------------------- fps 选项 ---------------------------
if nargin < 5 || isempty(fps)
    fps = 15;   % 默认帧率
end
dt_pause = 1 / fps;

% 取出该场的时间序列 cell
P_all_raw = DEIM.field(f_idx).P_all;
if ~iscell(P_all_raw) || isempty(P_all_raw)
    error('DEIM.field(%d).P_all 必须为非空 cell。', f_idx);
end
P_all = P_all_raw(:);             % 线性化为 T×1 cell
Ttot  = numel(P_all);

% 整理 t_idx：行向量、四舍五入、裁剪到 [1, Ttot]
t_idx = round(t_idx(:)).';
t_idx = max(1, min(Ttot, t_idx));

% --------------------------- 画布与样式 ---------------------------
x = coords(:,1);  y = coords(:,2);
% 统一轴域并留边
xmin = min(x); xmax = max(x);
ymin = min(y); ymax = max(y);
padx = 0.05 * max(xmax - xmin, eps);
pady = 0.05 * max(ymax - ymin, eps);

fig = figure('Color','w');
ax  = axes(fig); hold(ax, 'on');

% 背景：全部点（浅灰）
bgSize = 8;
scatter(ax, x, y, bgSize, 'filled', ...
    'MarkerFaceColor', [0.85 0.85 0.85], ...
    'MarkerEdgeColor', [0.70 0.70 0.70], ...
    'DisplayName','All points');

% 前景：当前帧魔法点（红色）
fgSize = 24;
scMagic = scatter(ax, NaN, NaN, fgSize, 'filled', ...
    'MarkerFaceColor', [0.90 0.10 0.10], ...
    'MarkerEdgeColor', 'k', ...
    'LineWidth', 0.5, ...
    'DisplayName','DEIM points');

axis(ax, 'image');
xlim(ax, [xmin - padx, xmax + padx]);
ylim(ax, [ymin - pady, ymax + pady]);
axis(ax, 'off');

% 初始标题
first_t = t_idx(1);
k0 = countValid(P_all{first_t}, n);
tObj = title(ax, sprintf('Field %d — frame = %d — #points = %d', ...
    f_idx, first_t, k0), 'FontWeight','normal');

% --------------------------- 播放动画 ---------------------------
for tt = t_idx
    idx_vec = P_all{tt};
    if isempty(idx_vec)
        idx_valid = [];
    else
        % 向量化 + 去 NaN/Inf + 四舍五入为整数 + 去重（保持出现顺序）
        idx_vec = idx_vec(:);
        idx_vec = idx_vec(isfinite(idx_vec));
        idx_vec = round(double(idx_vec));
        idx_vec = idx_vec(idx_vec >= 1 & idx_vec <= n);
        idx_valid = unique(idx_vec, 'stable');
    end

    % 更新散点
    if isempty(idx_valid)
        set(scMagic, 'XData', NaN, 'YData', NaN);
        k = 0;
    else
        set(scMagic, 'XData', x(idx_valid), 'YData', y(idx_valid));
        k = numel(idx_valid);
    end

    % 更新标题
    tObj.String = sprintf('Field %d — frame = %d — #points = %d', f_idx, tt, k);

    drawnow limitrate;
    pause(dt_pause);
end

end

% --------------------------- 辅助函数 ---------------------------
function k = countValid(idx_vec, nmax)
% 统计一个索引向量在 1..nmax 内的有效元素数量
if isempty(idx_vec)
    k = 0; return;
end
idx_vec = idx_vec(:);
idx_vec = idx_vec(isfinite(idx_vec));
idx_vec = round(double(idx_vec));
idx_vec = idx_vec(idx_vec >= 1 & idx_vec <= nmax);
k = numel(unique(idx_vec, 'stable'));
end