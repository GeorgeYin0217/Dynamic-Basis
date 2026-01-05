function [T_rec, Phi_ref] = overlap_Add_Reconstruct_POD(T_tensor, Phi_tensor, cw, w_win)
%OVERLAPADDRECONSTRUCT_POD 合并重叠窗口的时间因子并输出新空间模态
%   T_tensor: p×m×r 窗口时间系数张量
%   Phi_tensor: p×n×r 窗口空间模态张量
%   cw: 重叠率 (0<=cw<1)
%   w_win: m×1 窗权重向量
%   T_rec: M×r 重构后的全局时间系数矩阵
%   Phi_ref: n×r 最终对齐的空间模态矩阵

[p, m, r] = size(T_tensor);
[~, n, ~] = size(Phi_tensor);
o = floor(cw * m);
s = m - o;
M = s * (p - 1) + m;
% 初始化累加
T_acc  = zeros(M, r);
w_acc  = zeros(M, 1);
prev_Phi = [];

for j = 1:p
    % 当前窗口数据
    Tj   = squeeze(T_tensor(j, :, :));   % m×r
    Phij = squeeze(Phi_tensor(j, :, :)); % n×r
    % 模式匹配与重排
    if j > 1
        C    = prev_Phi' * Phij; % r×r
        Cabs = abs(C);
        mapping = zeros(1, r);
        for k = 1:r
            [~, idx] = max(Cabs(:));
            [i_prev, i_curr] = ind2sub([r, r], idx);
            mapping(i_curr) = i_prev;
            Cabs(i_prev, :) = -inf;
            Cabs(:, i_curr) = -inf;
        end
        Tj_new   = zeros(size(Tj));
        Phij_new = zeros(size(Phij));
        for ii = 1:r
            currIdx = find(mapping == ii, 1);
            if isempty(currIdx), currIdx = ii; end
            sgn = sign(prev_Phi(:, ii)' * Phij(:, currIdx));
            if sgn == 0, sgn = 1; end
            Tj_new(:, ii)   = Tj(:,   currIdx) * sgn;
            Phij_new(:, ii) = Phij(:, currIdx) * sgn;
        end
        Tj   = Tj_new;
        Phij = Phij_new;
    end
    % 叠加 Tj
    ist = (j - 1)*s + 1;
    for t = 1:m
        idx = ist + t - 1;
        T_acc(idx, :) = T_acc(idx, :) + w_win(t) * Tj(t, :);
        w_acc(idx)    = w_acc(idx)    + w_win(t);
    end
    prev_Phi = Phij;
end
% 归一化时间因子
w_acc(w_acc==0)=1;
T_rec = bsxfun(@rdivide, T_acc, w_acc);
% 输出最终空间模态
Phi_ref = prev_Phi;
end
