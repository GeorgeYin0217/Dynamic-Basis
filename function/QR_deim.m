function [S, T] = QR_deim(U)
% 输入：U，n×m 矩阵，列正交归一的基矩阵
% 输出：S，m 个魔法点的行索引，以列向量形式返回
%      T，插值矩阵 M = U * inv(U(S,:))
% 该函数使用 QR 带主元分解选择 DEIM 点，保证 norm(inv(U(S,:))) 有上界。
% 作者：Zlatko Drmac，2015 年 4 月

[n, m] = size(U);

if nargout == 1
    % 仅输出索引 S
    [~, ~, P] = qr(U', 'vector');
    S = P(1:m)';         % 魔法点索引，转置为列向量
else
    % 输出索引 S 和插值矩阵 T
    [~, R, P] = qr(U', 'vector');
    S = P(1:m)';         % 魔法点索引，转置为列向量
    % 构造插值矩阵的中间形式（按 pivot 后顺序）
    T = [eye(m); (R(:,1:m) \ R(:,m+1:n))'];
    % 恢复原始行顺序
    Pinverse(P) = 1:n;
    T = T(Pinverse, :);
end
end
