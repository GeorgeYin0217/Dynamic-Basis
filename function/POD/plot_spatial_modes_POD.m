function plot_spatial_modes_POD(data, p, fieldname, cd, n, k, coords)
% 精炼安全版：对空间模态画平滑插值热力图，支持 k=1
%
% data(p).(fieldname) 维度：(n*k) x r
% cd = [c,d] 表示第 c..d 个模态
% coords: n×2 空间坐标
%
% 会检查大小，确保传入 griddata 的 x,y,z 都是长度为 n 向量。

    % 基本验证
    if ~isstruct(data), error('data 必须是结构数组'); end
    if ~(isscalar(p) && p>=1 && p<=numel(data) && floor(p)==p), error('p 不是合法样本索引'); end
    if ~(ischar(fieldname) || isstring(fieldname)), error('fieldname 需要是字符串'); end
    if numel(cd)~=2 || cd(1)<1 || cd(2)<cd(1) || floor(cd(1))~=cd(1) || floor(cd(2))~=cd(2)
        error('cd 必须是形如 [c,d] 的整数区间且 c ≤ d');
    end
    if ~(isscalar(n) && isscalar(k) && n>=1 && k>=1 && floor(n)==n && floor(k)==k)
        error('n 和 k 必须是正整数标量');
    end
    if size(coords,1) ~= n || size(coords,2) ~= 2
        error('coords 必须是 n×2 的矩阵');
    end
    if ~isfield(data(p), fieldname)
        error("data(%d) 中缺少字段 '%s'", p, fieldname);
    end

    M = data(p).(fieldname);  % (n*k) x r
    [nk, r] = size(M);
    if nk ~= n * k
        error("字段 '%s' 第一维应为 n*k=%d，但实际是 %d", fieldname, n*k, nk);
    end

    c = cd(1); d = cd(2);
    if d > r
        error('d (%d) 超出模态数 r=%d', d, r);
    end

    % 变换： (n*k)×r -> r×n×k
    Modes = reshape(M.', [r, n, k]);  % r x n x k

    % 构造插值网格（可调分辨率）
    xi = linspace(min(coords(:,1)), max(coords(:,1)), 200);
    yi = linspace(min(coords(:,2)), max(coords(:,2)), 200);
    [Xg, Yg] = meshgrid(xi, yi);

    for idx = c:d
        for kk = 1:k
            % 提取长度为 n 的向量（强制列向量）
            vals_raw = squeeze(Modes(idx, :, kk));  % 可能是 1×n 或 n×1
            vals = reshape(vals_raw, [], 1);  % 保证是 n×1

            if length(vals) ~= n
                error('提取的 vals 长度不是 n (%d)，实际 %d', n, length(vals));
            end
            if any(isnan(vals))
                warning('Mode %d field %d 存在 NaN，插值时会出现空洞', idx, kk);
            end

            % 插值
            Vq = griddata(coords(:,1), coords(:,2), vals, Xg, Yg, 'natural');

            % 绘图
            figure;
            imagesc(xi, yi, Vq);
            set(gca, 'YDir', 'normal');
            axis equal tight;
            hold on;
            % 原始点叠加做参考（轮廓用 scatter）
            % scatter(coords(:,1), coords(:,2), 30, vals, 'o', 'MarkerEdgeColor', 'k', 'LineWidth', 0.6);
            hold off;
            colorbar;
            xlabel('x'); ylabel('y');
            title(sprintf('Mode %d, field dim %d (%s) - smooth heatmap', idx, kk, fieldname));
        end
    end
end
