function plotFieldTimeEvolution_POD(A_full, tspan, np)
% PLOTTIMEEVOLUTION 根据 A_full 和 tspan 绘制第 np(1):np(2) 列的时间演化
%
% 输入:
%   A_full - M×r 矩阵，行对应时间快照，列对应模式系数
%   tspan  - 长度为 M 的时间向量
%   np     - [a, b] 向量，表示要绘制从第 a 列到第 b 列
%
    [M, r] = size(A_full);
    % 验证 tspan
    if numel(tspan) ~= M
        error('tspan 长度 (%d) 应与 A_full 行数 (%d) 一致。', numel(tspan), M);
    end
    % 验证 np
    if numel(np)~=2 || np(1)<1 || np(2)>r || np(1)>np(2)
        error('np 必须为 [a b], 且 1 <= a <= b <= %d。', r);
    end

    % 绘图
    figure;
    hold on;
    for col = np(1):np(2)
        plot(tspan, A_full(:, col), 'LineWidth', 1.2);
    end
    hold off;
    xlabel('Time');
    ylabel('Mode Coefficient');
    title(sprintf('Time evolution of modes %d to %d', np(1), np(2)));
    grid on;
end
