function plotPODModes(V, coords, nGrid, idx, f_idx)
% PLOTPODMODES 在给定空间点上插值并绘制 POD 空间模态
% （每个窗口仅绘制一张图；支持矩阵 n×r 或张量 n×r×d）
%
%   plotPODModes(V, coords, nGrid, idx, f_idx)
%       若 V 为 n×r：对 idx 中的每个模态，各开启一个窗口分别绘制；
%       若 V 为 n×r×d：对 f_idx 和 idx 的笛卡尔组合，各开启一个窗口分别绘制。
%
%   输入参数：
%     V      - n×r 或 n×r×d，n为空间点数，r为模态总数，d为场数量（第3模）
%     coords - n×2，每行是对应空间点的 [x, y] 坐标
%     nGrid  - 网格分辨率（正整数）
%     idx    - 向量，要绘制的模态索引（取值范围 1…r）
%     f_idx  - 必填，仅当 V 为张量时有效，要绘制的场索引（取值范围 1…d）
%
%   说明：
%     - 函数内注释为中文；图内文本使用英文。
%     - 每个窗口仅包含一幅图像，不再创建子图或网格布局。

% —— 基本输入检查 ——
if size(V,1) ~= size(coords,1)
    error('V 和 coords 的第一维 n 必须一致。');
end
if nargin < 4 || isempty(idx)
    error('请提供要绘制的模态索引 idx。');
end
if nargin < 5 || isempty(f_idx)
    error('必须提供 f_idx（即使 V 为矩阵时也需传入，例如 f_idx=1）。');
end

% —— 网格构建 ——
x = coords(:,1);
y = coords(:,2);
xi = linspace(min(x), max(x), nGrid);
yi = linspace(min(y), max(y), nGrid);
[XI, YI] = meshgrid(xi, yi);

% —— 自定义“大气”色表 ——
base_cmap = [0,   0,   0.5;
             0,   0.5, 1;
             0.5, 1,   1;
             0.9, 0.9, 0.5;
             1,   0.5, 0;
             1,   0,   0];
atm_cmap = interp1(linspace(0,1,size(base_cmap,1)), base_cmap, linspace(0,1,256));

% —— 判断矩阵或张量 ——
isTensor = (ndims(V) == 3) && (size(V,3) > 1);
n  = size(V,1);
r  = size(V,2);

if ~isTensor
    % =======================
    % 情形 A：V 为 n×r（单场）
    % =======================
    for m = idx(:).'
        if m < 1 || m > r
            error('idx 中存在越界的模态索引：%d（有效范围 1..%d）', m, r);
        end

        Vm = V(:,m);

        % 插值
        F  = scatteredInterpolant(x, y, Vm, 'natural', 'none');
        ZI = F(XI, YI);

        % 单窗绘图
        figure('Color','w');
        colormap(atm_cmap);
        pcolor(XI, YI, ZI);
        shading interp;
        axis equal tight;
        title(sprintf('Field %d - Mode %d', f_idx, m), 'FontWeight','normal');
    end

else
    % =======================
    % 情形 B：V 为 n×r×d（多场）
    % =======================
    d = size(V,3);

    if any(f_idx < 1 | f_idx > d)
        error('f_idx 中存在越界的场索引（有效范围 1..%d）。', d);
    end

    for f = f_idx(:).'
        for m = idx(:).'
            if m < 1 || m > r
                error('idx 中存在越界的模态索引：%d（有效范围 1..%d）', m, r);
            end

            Vm = V(:,m,f);

            % 插值
            F  = scatteredInterpolant(x, y, Vm, 'natural', 'none');
            ZI = F(XI, YI);

            % 单窗绘图
            figure('Color','w');
            colormap(atm_cmap);
            pcolor(XI, YI, ZI);
            shading interp;
            axis equal tight;
            title(sprintf('Field %d - Mode %d', f, m), 'FontWeight','normal');
        end
    end
end
end
