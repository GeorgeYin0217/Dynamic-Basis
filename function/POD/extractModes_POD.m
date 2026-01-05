function [T_tensor, Phi_tensor] = extractModes_POD(data_struct, timeField, phiField)
%EXTRACTMODES 从 data_struct 中提取时间因子张量和空间模态张量
%   输入:
%     data_struct – 结构体数组，长度为 p
%     timeField   – 时间因子字段名（字符串）
%     phiField    – 空间模态字段名（字符串）
%   输出:
%     T_tensor    – p×m×r 张量，其中 m 是时间因子维度长度，r 是模式数
%     Phi_tensor  – p×n×r 张量，其中 n 是空间模态维度长度

p = numel(data_struct);
firstT   = data_struct(1).(timeField);
firstPhi = data_struct(1).(phiField);
[m, r] = size(firstT);
[n, ~] = size(firstPhi);
T_tensor   = zeros(p, m, r);
Phi_tensor = zeros(p, n, r);
for j = 1:p
    Tj   = data_struct(j).(timeField);   % m×r
    Phij = data_struct(j).(phiField);    % n×r
    assert(all(size(Tj)==[m, r]), '窗口 %d 时间因子维度不匹配', j);
    assert(all(size(Phij)==[n, r]), '窗口 %d 空间模态维度不匹配', j);
    T_tensor(j, :, :)   = Tj;
    Phi_tensor(j, :, :) = Phij;
end
end