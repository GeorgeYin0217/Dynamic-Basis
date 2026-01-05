function compareFieldDifferenceEvolution(data_struct, fieldName1, fieldName2, tspan, np)
% COMPAREFIELDDIFFERENCEEVOLUTION 绘制 data_struct 中两个字段拼接后矩阵差值随时间的演化
%
%   compareFieldDifferenceEvolution(data_struct, fieldName1, fieldName2, tspan, np)
%
%   输入：
%     data_struct – 结构体数组，长度为 p
%     fieldName1  – 第一个字段名字符串
%     fieldName2  – 第二个字段名字符串
%     tspan       – 时间向量，长度应等于拼接后行数 p·m
%     np          – 要绘制的前 np 列
%
%   要求：
%     对于所有 i，data_struct(i).(fieldName1) 和 data_struct(i).(fieldName2)
%     尺寸均为 m×r，且 m、r 对所有 i 相同。

    % 窗口数
    p = numel(data_struct);

    % 检查两个字段是否存在
    if ~isfield(data_struct, fieldName1)
        error('结构体中没有字段 "%s".', fieldName1);
    end
    if ~isfield(data_struct, fieldName2)
        error('结构体中没有字段 "%s".', fieldName2);
    end

    % 获取第一个窗口的尺寸
    [m, r1] = size(data_struct(1).(fieldName1));
    [m2, r2] = size(data_struct(1).(fieldName2));
    if m2~=m || r2~=r1
        error('第1个窗口字段 "%s" 的尺寸 (%d×%d) 与 "%s" 的尺寸 (%d×%d) 不一致.', ...
              fieldName1, m, r1, fieldName2, m2, r2);
    end

    % 检查后续窗口尺寸一致性
    for i = 2:p
        [mi1, ri1] = size(data_struct(i).(fieldName1));
        [mi2, ri2] = size(data_struct(i).(fieldName2));
        if mi1~=m || ri1~=r1
            error('第 %d 个窗口字段 "%s" 的尺寸 (%d×%d) 与第1个窗口 (%d×%d) 不一致.', ...
                  i, fieldName1, mi1, ri1, m, r1);
        end
        if mi2~=m || ri2~=r2
            error('第 %d 个窗口字段 "%s" 的尺寸 (%d×%d) 与第1个窗口 (%d×%d) 不一致.', ...
                  i, fieldName2, mi2, ri2, m, r2);
        end
    end

    % 拼接两个字段的矩阵
    B1_full = data_struct(1).(fieldName1);
    B2_full = data_struct(1).(fieldName2);
    for i = 2:p
        B1_full = [B1_full; data_struct(i).(fieldName1)];  %#ok<AGROW>
        B2_full = [B2_full; data_struct(i).(fieldName2)];  %#ok<AGROW>
    end

    % 验证行数与 tspan 一致
    if size(B1_full,1) ~= numel(tspan)
        error('拼接后行数 %d ≠ tspan 长度 %d.', size(B1_full,1), numel(tspan));
    end

    % 限制 np 不超 r1
    np = min(np, r1);

    % 计算差值矩阵
    % 差值计算： \mathbf{D}_\text{full} = \mathbf{B}_\text{full}^{(1)} - \mathbf{B}_\text{full}^{(2)}
    D_full = B1_full - B2_full;

    % 绘图
    figure; hold on;
    for col = 1:np
        plot(tspan, D_full(:,col), 'LineWidth', 1.2);
    end
    hold off;
    xlabel('Time');
    ylabel(sprintf('差值 %s - %s', fieldName1, fieldName2));
    title(sprintf('字段 %s 与 %s 差值前 %d 列随时间演化', fieldName1, fieldName2, np));
    grid on;
end