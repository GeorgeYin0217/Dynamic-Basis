function [T_global, weights] = reconstruct_time_factors_POD( ...
        data_struct, T_field, Phi_field, m, cw, window_type)
% RECONSTRUCT_TIME_FACTORS_POD   WOLA + 模态跟踪 (基于 Phi)
%
%   [T_global, weights] = reconstruct_time_factors_POD( ...
%       data_struct, T_field, Phi_field, m, cw, window_type)
%
% 输入：
%   data_struct  – 长度 p 的结构体数组，每个元素含
%                  · T_field   (m×r) 时间系数矩阵
%                  · Phi_field (nk×r) 空间模态矩阵
%   m            – 每窗快照数
%   cw           – 重叠率 ∈ [0,1)，重叠 o = floor(cw*m)
%   window_type  – 窗函数：'rect'|'hann'|'roothann'|'triang'|'hamming'
%
% 输出：
%   T_global     – M×r 合成后的全局时间系数
%   weights      – M×1 窗权重和，用于归一化检查
%
% 原理要点：
%  1) 用 COLA-safe 窗口保证加权叠加连续
%  2) 在每对相邻窗口，用 Phi_field 做内积匹配模式并校正符号

    %% 参数与预分配
    p = numel(data_struct);
    assert(p>0, 'data_struct 不能为空');
    o = floor(cw * m);
    s = m - o;
    M = s*(p-1) + m;

    % 窗函数
    switch lower(window_type)
        case 'hann',     w = hann(m);
        case 'roothann', w = sqrt(hann(m));
        case 'triang',   w = bartlett(m);
        case 'hamming',  w = hamming(m);
        otherwise,       w = ones(m,1);
    end

    % 样本维度检查
    T0   = data_struct(1).(T_field);
    Phi0 = data_struct(1).(Phi_field);
    [mm, r]   = size(T0);      assert(mm==m,              'T_field 行数应==m');
    [nk, r2]  = size(Phi0);    assert(r2==r,              'Phi_field 列数应==r');

    T_global = zeros(M, r);
    weights  = zeros(M, 1);
    prev_Phi = [];  % 上一窗的 Phi，用于匹配

    %% 滑动窗口 WOLA + 基于 Phi 的模式跟踪
    for j = 1:p
        Tj   = data_struct(j).(T_field);   % m × r
        Phij = data_struct(j).(Phi_field); % nk × r

        if j > 1
            % —— 模式匹配 —— 
            % 计算前后窗模式在空间维度的相关矩阵
            C = prev_Phi' * Phij;       % r×r
            Cabs = abs(C);

            % 贪心一对一映射
            mapping = zeros(1, r);
            for k = 1:r
                [~, idx] = max(Cabs(:));
                [i_prev, i_curr] = ind2sub([r,r], idx);
                mapping(i_curr) = i_prev;
                Cabs(i_prev, :) = -inf;
                Cabs(:, i_curr) = -inf;
            end

            % 重排并校正符号
            Tj_new   = zeros(size(Tj));
            Phij_new = zeros(size(Phij));
            for ii = 1:r
                currIdx = find(mapping==ii, 1);
                if isempty(currIdx)
                    currIdx = ii;
                end
                sgn = sign( prev_Phi(:,ii)' * Phij(:,currIdx) );
                if sgn==0, sgn = 1; end
                Tj_new(:,  ii)   = Tj(:,   currIdx) * sgn;
                Phij_new(:, ii)  = Phij(:, currIdx) * sgn;
            end
            Tj   = Tj_new;
            Phij = Phij_new;
        end

        % —— WOLA 加权叠加 —— 
        ist = (j-1)*s + 1;
        ien = ist + m - 1;
        T_global(ist:ien, :) = T_global(ist:ien, :) + (w * ones(1,r)) .* Tj;
        weights(ist:ien)     = weights(ist:ien)     + w;

        prev_Phi = Phij;  % 更新
    end

    %% 归一化
    T_global = T_global ./ weights;
end