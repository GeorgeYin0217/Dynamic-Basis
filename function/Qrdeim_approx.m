function [X_D, A_D, p] = Qrdeim_approx(Qd,Qr, X)
%DEIM_APPROX 一步计算 DEIM 插值近似和降维时间因子
%
%  输入：
%    Qd - 截断后的DEIM插值模态矩阵
%    Qr - 截断后的整体降维模态矩阵
%    X - 原始快照矩阵，尺寸 m×n
%
%  输出：
%    X_D - DEIM 插值近似矩阵，尺寸 m×n
%    A_D - 降维时间因子矩阵，尺寸 m×r
%    p   - 魔法点索引，r×1 向量


% 插值近似
[p,T] = QR_deim(Qd); % QR-DEIM
X_D = X(:,p)*T';  % DEIM插值近似矩阵

% 降维
A_D = X(:,p)*T'*Qr;

end
