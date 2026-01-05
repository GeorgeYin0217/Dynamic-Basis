function [R, Eprop] = plotCorrelationMatrix_tensorPOD(Q, S, labels)
% plotCorrelationMatrix_tensorPOD  绘制 Q 与基于核心张量能量加权的场相关矩阵热力图
%
%   [R, Eprop] = plotCorrelationMatrix_tensorPOD(Q, S)
%       左图：Q 的热力图；右图：由核心张量 S 的场模态能量加权得到的
%       场-场相关矩阵 R 的热力图；同时返回相关矩阵 R 与能量占比 Eprop（和为 1）
%
%   [R, Eprop] = plotCorrelationMatrix_tensorPOD(Q, S, labels)
%       使用自定义坐标轴标签 (cell array of char)
%
% 说明：
%   - 图内文本使用英文；函数内注释为简体中文
%   - 标题中不再显示能量占比

    % ---------- 基本尺寸 ----------
    d  = size(Q,1);       % 场变量个数
    r3 = size(Q,2);       % 场模态个数(可 <= d)

    % ---------- 默认标签 ----------
    if nargin < 3 || isempty(labels)
        labels = arrayfun(@(i) sprintf('q%d', i), 1:d, 'UniformOutput', false);
    end

    % ---------- 从 S 计算每个场模态的能量 E_k ----------
    % E_k = ||S(:,:,k)||_F^2
    S_reshaped = reshape(S, [], r3);           % (r1*r2) × r3
    E = sum(S_reshaped.^2, 1).';               % r3×1
    if all(E==0)
        warning('All energies from S are zero. Check S.');
    end
    Eprop = E / max(sum(E), eps);              % 能量占比（和为 1）

    % ---------- 构造能量加权的场“协方差”并标准化为相关矩阵 R ----------
    % C = Q * diag(E) * Q'   (d×d)
    C = Q * diag(E) * Q.';
    % 相关矩阵标准化：R = D^{-1/2} * C * D^{-1/2}
    dC = sqrt(max(diag(C), 0));                % 防止数值误差导致负零
    Dinv = diag(1 ./ max(dC, eps));
    R = Dinv * C * Dinv;
    % 设对角线为 1（去除数值误差）
    R(1:d+1:end) = 1;

    % ---------- 绘图布局 ----------
    fig = figure('Color','w');
    tl = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');

    % ===== 左：Q 热力图 =====
    nexttile(tl,1);
    imagesc(Q);
    axis image;
    colormap(blueWhiteRed(256));
    clim([-1 1]);  % 将 Q 视为方向余弦，便于对比
    cb1 = colorbar; cb1.Label.String = 'Value';
    ax1 = gca;
    ax1.TickLength = [0 0];
    ax1.XTick = 1:d;  ax1.YTick = 1:d;
    ax1.XTickLabel = labels;  ax1.YTickLabel = labels;
    ax1.XTickLabelRotation = 0;
    ax1.FontName = 'Times New Roman';
    ax1.FontSize = 12;
    ax1.TickLabelInterpreter = 'tex';
    title({'Field Basis Matrix {\itQ}'}, 'FontWeight','bold');
    ax1.XAxisLocation = 'top';

    hold on;
    for k = 0.5:1:(d+0.5)
        plot([0.5 d+0.5],[k k],'k-','LineWidth',0.25);
        plot([k k],[0.5 d+0.5],'k-','LineWidth',0.25);
    end
    % 在格点中心标数值（矩阵不太大时）
    if d <= 15
        for i = 1:d
            for j = 1:r3
                val = Q(i,j);
                if ~isnan(val)
                    txtColor = [0 0 0];
                    if abs(val) > 0.5, txtColor = [1 1 1]; end
                    text(j, i, sprintf('%.2f', val), ...
                        'HorizontalAlignment','center', ...
                        'VerticalAlignment','middle', ...
                        'Color', txtColor, 'FontSize', 10);
                end
            end
        end
    end
    hold off;

    % ===== 右：能量加权的场相关矩阵 R 热力图 =====
    nexttile(tl,2);
    imagesc(R);
    axis image;
    colormap(blueWhiteRed(256));
    clim([-1 1]);
    cb2 = colorbar; cb2.Label.String = 'Correlation';
    ax2 = gca;
    ax2.TickLength = [0 0];
    ax2.XTick = 1:d;  ax2.YTick = 1:d;
    ax2.XTickLabel = labels;  ax2.YTickLabel = labels;
    ax2.XTickLabelRotation = 0;
    ax2.FontName = 'Times New Roman';
    ax2.FontSize = 12;
    ax2.TickLabelInterpreter = 'tex';
    title('Energy-weighted Field Correlation  {\itR}', 'FontWeight','bold');
    ax2.XAxisLocation = 'top';

    hold on;
    for k = 0.5:1:(d+0.5)
        plot([0.5 d+0.5],[k k],'k-','LineWidth',0.25);
        plot([k k],[0.5 d+0.5],'k-','LineWidth',0.25);
    end
    if d <= 15
        for i = 1:d
            for j = 1:d
                val = R(i,j);
                if ~isnan(val)
                    txtColor = [0 0 0];
                    if abs(val) > 0.5, txtColor = [1 1 1]; end
                    text(j, i, sprintf('%.2f', val), ...
                        'HorizontalAlignment','center', ...
                        'VerticalAlignment','middle', ...
                        'Color', txtColor, 'FontSize', 10);
                end
            end
        end
    end
    hold off;

end

% === 内嵌 colormap 函数（保持不变）===
function cmap = blueWhiteRed(n)
    if nargin < 1, n = 256; end
    half = floor(n/2);
    up   = [linspace(0,1,half)', linspace(0,1,half)', ones(half,1)];
    down = [ones(half,1), linspace(1,0,half)', linspace(1,0,half)'];
    cmap = [up; down];
end
