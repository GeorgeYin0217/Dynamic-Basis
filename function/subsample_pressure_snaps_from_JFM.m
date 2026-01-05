function [P, XY, tspan] = subsample_pressure_snaps_from_JFM(p, gridx, gridy, ts, ns, dtype)
% subsample_pressure_snaps
% -------------------------------------------------------------------------
% 功能：
%   将超音速射流压力快照 p(Nx×Ny×m) 在“时间与空间”上均匀抽取，并重塑为
%   P(m_sub×n_sub)，其中 m_sub 为抽取后的时间帧数，n_sub 为抽取后的空间点数。
%   同时返回空间坐标矩阵 XY(n_sub×2) 与时间向量 tspan(1×m_sub)。
%   可选择输出为 'single' 或 'double' 精度。
%
% 输入：
%   p     ... 原始压力快照张量，尺寸 Nx×Ny×m（第三维为时间）
%   gridx ... 真实 x 坐标；可为长度 Nx 的向量，或 Nx×Ny 的二维网格
%   gridy ... 真实 y 坐标；可为长度 Ny 的向量，或 Nx×Ny 的二维网格
%   ts    ... 时间抽取倍数
%   ns    ... 空间抽取倍数
%   dtype ... 输出数据精度，'single' 或 'double'
%
% 输出：
%   P     ... m_sub×n_sub 的压力矩阵；行对应 tspan 中的时间帧，列对应 XY 中的空间点
%   XY    ... n_sub×2 的空间坐标，每行 [x, y] 对应 P 的一列
%   tspan ... 1×m_sub 的时间帧下标（来自原始 p 的第三维索引）

    %==================== 基本检查 ====================
    narginchk(6,6);
    validateattributes(p, {'numeric'}, {'nonempty','3d'});
    [Nx, Ny, m] = size(p);

    % gridx / gridy 尺寸一致性检查
    if isvector(gridx) && isvector(gridy)
        assert(numel(gridx)==Nx && numel(gridy)==Ny, ...
            '当 gridx/gridy 为向量时，要求 length(gridx)=Nx, length(gridy)=Ny。');
        useVectorGrid = true;
    else
        assert(isequal(size(gridx), [Nx,Ny]) && isequal(size(gridy), [Nx,Ny]), ...
            '当 gridx/gridy 为二维网格时，要求其尺寸均为 Nx×Ny。');
        useVectorGrid = false;
    end

    %==================== 时间下标抽取 ====================
    if ts <= 1
        m_sub = max(1, round(ts * m));       % 按比例抽取
    else
        m_sub = min(m, round(ts));           % 指定个数，限幅到 m
    end
    tspan = unique(round(linspace(1, m, m_sub)));

    %==================== 空间下标抽取 ====================
    if ns <= 1
        fx = sqrt(max(ns, realmin));         % x 方向比例
        fy = fx;                             % y 方向比例
        nx_sub = max(1, round(fx * Nx));
        ny_sub = max(1, round(fy * Ny));
    else
        % 期望的空间点总个数，转化为各向比例
        n_target = min(Nx*Ny, round(ns));
        frac = max(n_target / (Nx*Ny), realmin);
        fx = sqrt(frac); fy = fx;
        nx_sub = max(1, round(fx * Nx));
        ny_sub = max(1, round(fy * Ny));
    end

    ix = unique(round(linspace(1, Nx, nx_sub)));
    iy = unique(round(linspace(1, Ny, ny_sub)));

    %==================== 子采样与重塑 ====================
    % 子采样后的张量：nx_sub × ny_sub × m_sub
    p_sub = p(ix, iy, tspan);

    % 构造与 p_sub 对应的空间坐标矩阵（n_sub×2）
    if useVectorGrid
        x_sub = gridx(ix);
        y_sub = gridy(iy);
        [GXs, GYs] = ndgrid(x_sub, y_sub);
        XY = [GXs(:), GYs(:)];
    else
        GXs = gridx(ix, iy);
        GYs = gridy(ix, iy);
        XY = [GXs(:), GYs(:)];
    end

    % 将 p_sub 展平成列，再转置为 m_sub×n_sub
    P = reshape(p_sub, [], numel(tspan)).';

    %==================== 精度转换 ====================
    switch lower(dtype)
        case 'single'
            P  = single(P);
            XY = single(XY);
        case 'double'
            P  = double(P);
            XY = double(XY);
        otherwise
            error('dtype 必须为 ''single'' 或 ''double''');
    end
end
