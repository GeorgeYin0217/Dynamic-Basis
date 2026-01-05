function [X1, grid_coords] = generate_nonstationary_tensor(M, n, k, L, amp_rate, freq_rate)
% GENERATE_NONSTATIONARY_TENSOR 生成一个非平稳示例数据张量及其网格坐标
%   [X1, grid_coords] = generate_nonstationary_tensor(M, n, k, L, amp_rate, freq_rate)
%
% 输入:
%   M        - 时间点个数
%   n        - 空间网格每维点数
%   k        - 场分量/通道数
%   L        - 正方形域边长
%   amp_rate - 振幅线性变化速率（默认 0.5）
%   freq_rate- 频率振荡速率因子，控制 sin 调制周期（默认 1）
%
% 输出:
%   X1           - 大小为 M×(n^2)×k 的非平稳数据张量
%   grid_coords  - 大小为 (n^2)×2 的网格节点坐标矩阵

    % 参数默认
    if nargin < 6 || isempty(freq_rate)
        freq_rate = 1;
    end
    if nargin < 5 || isempty(amp_rate)
        amp_rate = 0.5;
    end

    % 生成网格坐标
    x = linspace(-L/2, L/2, n);
    y = x;
    [Xg, Yg] = meshgrid(x, y);
    grid_coords = [Xg(:), Yg(:)];

    % 时间轴
    t = linspace(0, 1, M)';    % 归一化时间 [0,1]

    % 预分配数据张量，第二维为 n^2
    N = n * n;
    X1 = zeros(M, N, k);

    % 生成每个分量
    for ci = 1:k
        % 随机初始相位与基频
        phase0   = 2*pi*rand;
        base_freq = 1 + rand;
        for ti = 1:M
            % 振幅随时间线性变化，速率由 amp_rate 控制
            amp = 1 + amp_rate * t(ti);
            % 频率基于 base_freq，加上 sin 调制; 调制速率由 freq_rate 控制
            freq = base_freq * (1 + 0.8 * sin(2*pi * freq_rate * t(ti)));
            % 构造 2D 正弦波并叠加噪声
            Z = amp * sin(freq * (Xg + phase0)) ;
            % 展平为行向量
            X1(ti, :, ci) = Z(:)';
        end
    end
end
