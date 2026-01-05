function [X_D, A_D, p] = deim_approx(Qd, Qr, X)
%DEIM_APPROX 一步计算 DEIM 插值近似和降维时间因子
%
%  输入：
%    Qd - 截断后的DEIM空间降维模态矩阵
%    Qr - 截断后的整体空间降维模态矩阵
%    X - 原始快照矩阵，尺寸 m×n
%
%  输出：
%    X_D - DEIM 插值近似矩阵，尺寸 m×N2
%    A_D - 降维时间因子矩阵，尺寸 m×r
%    p   - 魔法点索引，r×1 向量

    % 1. 找到魔法点
    p = deim(Qd);   % r×1 索引
    
    % 分步构造插值近似矩阵
    % P = sparse(p, 1:l, 1, N*N, l); % 魔法索引矩阵
    % T = sparse(Q * ((P' * Q) \ P'));  % 插值算子矩阵
    % X_D = X*T'; % DEIM插值近似矩阵(m*n),使用矩阵乘法
    
    % 直接构造
    X_D = (Qd(p,:)\X(:,p)')'*Qd';  % DEIM插值近似矩阵,一步计算

    % 2. 用魔法点和最小二乘“一步”算出 DEIM 降维系数 A_D
    A1 = Qd(p,:) \ X(:, p)';   % m×r
    A_D = A1'*Qd'*Qr;

end
