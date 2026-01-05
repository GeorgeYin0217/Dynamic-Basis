function plot_animateDynamicModes(U4, coords, nGrid, r_idx, f_idx, t_idx, overlap, fps)
% ANIMATEDYNAMICMODES  在二维规则网格上插值并动画展示“时间变化的空间模态”
% -------------------------------------------------------------------------
% 用法：
%   % 原逻辑（每个 r_idx 单开一个窗口）：
%   plot_animateDynamicModes(U4, coords, nGrid, r_idx, f_idx, t_idx)
%
%   % 新增：同窗模式（把 r_idx 对应的动画放在同一窗口不同子图中同步播放）
%   plot_animateDynamicModes(U4, coords, nGrid, r_idx, f_idx, t_idx, true)
%
%   % 进一步：指定帧率
%   plot_animateDynamicModes(U4, coords, nGrid, r_idx, f_idx, t_idx, true, 30)
%
% 输入：
%   U4      : m×n×r×d 张量；若为 m×n×r（d=1），会自动升维为 m×n×r×1
%             约定：U4(t,:,m,α) 为第 t 帧、场 α 的第 m 个模态在 n 个空间点处的取值
%   coords  : n×2 的 [x,y] 实际坐标（顺序需与 U4 的第2维一致）
%   nGrid   : 插值网格在 x/y 方向的节点数（整数）
%   r_idx   : 需要绘制的模态序号（1…r 的子集，如 [1 3 5]）
%   f_idx   : 需要绘制的场序号 α（1…d，标量）
%   t_idx   : 需要播放的时间帧下标向量（元素在 1…m 之间，按给定顺序播放）
%   overlap : （可选，默认 false）true → 多模态放在同一窗口子图；false → 每模态单独开窗
%   fps     : （可选，默认 15）帧率，用于控制动画播放速度
%
% 说明：
%   - 图中文字为英文；
%   - 每个子图的颜色轴在选定帧内固定，避免闪烁；
%   - scatteredInterpolant 需要 double，本函数会把坐标与取值转为 double。

% --------------------------- 统一升维，兼容 d=1 ---------------------------
szU = size(U4);
if numel(szU) < 4
    szU(end+1:4) = 1;
end
U4 = reshape(U4, szU(1), szU(2), szU(3), szU(4));  % m×n×r×d

% --------------------------- 基本尺寸 ---------------------------
[m, n, r, d] = size(U4);

% --------------------------- overlap 选项 ---------------------------
if nargin < 7 || isempty(overlap)
    overlap = false;
else
    overlap = logical(overlap);
end

% --------------------------- fps 选项 ---------------------------
if nargin < 8 || isempty(fps)
    fps = 15;   % 默认帧率
end
dt_pause = 1 / fps;

% --------------------------- 输入检查 ---------------------------
coords = double(coords);  % 插值器要求 double
if size(coords,1) ~= n || size(coords,2) ~= 2
    error('coords 必须为 n×2，且与 size(U4,2)=n 一致。');
end

if isempty(t_idx)
    error('t_idx 不能为空。');
end
t_idx = round(t_idx(:)).';
t_idx = max(1, min(m, t_idx));
Tsel  = numel(t_idx);

if any(f_idx < 1) || any(f_idx > d) || any(f_idx ~= round(f_idx)) || numel(f_idx)~=1
    error('f_idx 必须为 1…d 的整数标量。');
end

if isempty(r_idx) || any(r_idx < 1) || any(r_idx > r) || any(r_idx ~= round(r_idx))
    error('r_idx 必须为 1…r 的整数子集。');
end
r_idx = r_idx(:).';   % 行向量

% --------------------------- 构建规则网格与配色 ---------------------------
x  = coords(:,1);
y  = coords(:,2);
xi = linspace(min(x), max(x), nGrid);
yi = linspace(min(y), max(y), nGrid);
[XI, YI] = meshgrid(xi, yi);   % double

base_cmap = [0,   0,   0.5;
             0,   0.5, 1;
             0.5, 1,   1;
             0.9, 0.9, 0.5;
             1,   0.5, 0;
             1,   0,   0];
atm_cmap = interp1(linspace(0,1,size(base_cmap,1)), base_cmap, linspace(0,1,256));
% 默认色表
% atm_cmap = parula(256);

% --------------------------- 插值器（不显式传三角剖分） ---------------------------
F = scatteredInterpolant(x(:), y(:), zeros(n,1,'double'), 'natural', 'none');

% =========================== 分支 A：同窗多子图（overlap = true） ==================
if overlap
    P = numel(r_idx);
    % 布局：尽量接近正方形
    ncol = ceil(sqrt(P));
    nrow = ceil(P / ncol);

    % 初始化窗口与布局
    fig = figure('Color','w');
    colormap(fig, atm_cmap);
    tlo = tiledlayout(fig, nrow, ncol, 'TileSpacing','compact', 'Padding','compact');

    imgs  = gobjects(1,P);
    tObjs = gobjects(1,P);
    clims = zeros(P,2);
    first_frame = t_idx(1);

    % 预创建各子图，计算并固定颜色轴
    for j = 1:P
        rj = r_idx(j);

        Vj = double(reshape(U4(t_idx, :, rj, f_idx), [Tsel, n]));
        vmin = min(Vj, [], 'all', 'omitnan');
        vmax = max(Vj, [], 'all', 'omitnan');
        if ~isfinite(vmin) || ~isfinite(vmax) || vmin == vmax
            vm = max(abs([vmin, vmax, 1]));
            vmin = -vm; vmax = vm;
        end
        clims(j,:) = [vmin, vmax];

        ax = nexttile(tlo);
        v0 = double(reshape(U4(first_frame, :, rj, f_idx), [n, 1]));
        F.Values = v0;
        ZI = F(XI, YI);

        imgs(j) = imagesc(ax, xi, yi, ZI);
        set(ax, 'YDir','normal');
        axis(ax, 'image');
        axis(ax, 'off');
        clim(ax, clims(j,:));

        tObjs(j) = title(ax, sprintf('Field %d — Mode %d | frame = %d', ...
                              f_idx, rj, first_frame), 'FontWeight','normal');
    end

    % 同步播放动画
    for tt = t_idx
        for j = 1:P
            rj = r_idx(j);
            vj = double(reshape(U4(tt, :, rj, f_idx), [n, 1]));
            F.Values = vj;
            ZI = F(XI, YI);
            set(imgs(j), 'CData', ZI);
            tObjs(j).String = sprintf('Field %d — Mode %d | frame = %d', f_idx, rj, tt);
        end
        drawnow;
        pause(dt_pause);
    end
    return;
end

% =========================== 分支 B：原逻辑（每 r_idx 单窗） =======================
for k = 1:numel(r_idx)
    mk = r_idx(k);

    % 取出所选帧上的该模态取值，形状强制为 Tsel×n 的 double
    Vk = double(reshape(U4(t_idx, :, mk, f_idx), [Tsel, n]));
    vmin = min(Vk, [], 'all', 'omitnan');
    vmax = max(Vk, [], 'all', 'omitnan');
    if ~isfinite(vmin) || ~isfinite(vmax) || vmin == vmax
        vm = max(abs([vmin, vmax, 1]));
        vmin = -vm; vmax = vm;
    end
    climk = [vmin, vmax];

    % --------------------------- 初始化窗口 ---------------------------
    fig = figure('Color','w');
    colormap(fig, atm_cmap);
    ax = axes(fig);

    % n×1 double（避免 squeeze）
    first_frame = t_idx(1);
    v0 = double(reshape(U4(first_frame, :, mk, f_idx), [n, 1]));
    F.Values = v0;
    ZI = F(XI, YI);

    img = imagesc(ax, xi, yi, ZI);
    set(ax, 'YDir','normal');
    axis(ax, 'image');  % 保证正方形区域不会变形
    axis(ax, 'off');
    clim(ax, climk);

    % 初始标题
    tObj = title(ax, sprintf('Field %d — Mode %d | frame = %d', ...
                              f_idx, mk, first_frame), ...
                 'FontWeight','normal');

    % --------------------------- 播放动画 ---------------------------
    for tt = t_idx
        vk = double(reshape(U4(tt, :, mk, f_idx), [n, 1]));  % n×1
        F.Values = vk;
        ZI = F(XI, YI);
        set(img, 'CData', ZI);

        % 更新标题
        tObj.String = sprintf('Field %d — Mode %d | frame = %d', ...
                               f_idx, mk, tt);

        drawnow;
        pause(dt_pause);
    end
end
end