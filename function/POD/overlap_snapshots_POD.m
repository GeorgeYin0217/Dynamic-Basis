function [X, dp] = overlap_snapshots_POD(X1, t, m, cw)
    % OVERLAP_SNAPSHOTS_POD  按固定长度 m 和重叠率 cw 切分 X1，并输出每窗时间长度 dp
    %
    % 输入:
    %   X1 : M×n×k 张量，其中 M 为时间点数，n 为空间点数，k 为场维度
    %   t  : M×1 时间向量，对应 X1 的第一维采样时刻
    %   m  : 窗口长度（时间点数）
    %   cw : 重叠率，0 <= cw < 1
    % 输出:
    %   X  : p×m×n×k 张量，切分后的重叠窗口数据，
    %        p = floor((M - o) / (m - o)) 为窗口总数
    %   dp : p×1 向量，第 j 窗口的时间跨度 t(end) - t(start)

    % 检查输入
    [M, n, k] = size(X1);
    assert(numel(t) == M, '时间向量 t 长度应与 X1 的第一维一致');
    assert(m <= M, '窗口长度 m 不可大于总时间点数 M');

    % 计算重叠点数 o 和步长 s
    o = floor(cw * m);      % 每窗与下一窗重叠点数
    s = m - o;              % 窗口起始步长
    % 计算窗口数 p
    p = floor((M - o) / s);

    % 预分配输出
    X  = zeros(p, m, n, k);
    dp = zeros(p, 1);

    % 滑动切分并计算每窗时间跨度
    for j = 1 : p
        istart = (j-1) * s + 1;
        iend   = istart + m - 1;
        % 切分数据快照
        X(j, :, :, :) = X1(istart:iend, :, :);
        % 计算时间跨度
        dp(j) = t(iend) - t(istart);
    end
end
