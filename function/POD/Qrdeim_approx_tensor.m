function [A_D, p] = Qrdeim_approx_tensor(Qd,Qr,Q,X)
%DEIM_APPROX 一步计算 DEIM 插值近似和降维时间因子
%
%  输入：
%    Qd - 截断后的DEIM插值模态矩阵
%    Qr - 截断后的整体降维模态矩阵
%    Q -  场模态
%    r2 - 空间DEIM 截断阶数
%    X - 原始快照张量，尺寸 m×n×k
%
%  输出：
%    X_D - DEIM 插值近似张量，尺寸  m×n×k
%    A_D - 降维时间因子展平矩阵，尺寸 m×kr2
%    p   - 魔法点索引，r×1 向量

[m,n,k]=size(X);

% 插值近似
[p,~] = QR_deim(Qd); % QR-DEIM
X_sel = X(:,p,:);
X_mag = reshape(X_sel,m,[]);
% X_D = X_mag*T';  % DEIM插值近似矩阵
pphi = kron(Q,Qd(p,:));
Qd = kron(Q,Qd);
Qr = kron(Q,Qr);
% 降维
A1 =pphi\X_mag';
A_D = A1'*Qd'*Qr;

end
