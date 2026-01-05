function plot_field_evolution_POD(data, t, p, ab, fieldname)
% plot_field_evolution 画出 data(p).(fieldname) 的第 a 到 b 列随时间的曲线
%
% 输入：
%   data      : 结构数组，假定 data(p).(fieldname) 是尺寸 [m, r]
%   t         : 时间向量，长度 m （对应该字段的行）
%   p         : 要绘制的实验样本索引（正整数）
%   ab        : 形如 [a, b] 的二元向量，表示要画的列区间 a 到 b（包含端点）
%   fieldname : 字段名，字符串或字符向量，例如 'B'，'U'，'velocity'
%
% 示例：
%   plot_field_evolution(data, t, 2, [3, 7], 'B')
%
% 备注：
%   会做基本输入检查并加图例/标签。

    % 基本检查
    if ~isstruct(data)
        error('data 必须是结构数组');
    end
    if ~ischar(fieldname) && ~isstring(fieldname)
        error('fieldname 需要是字符串或字符向量');
    end
    if p < 1 || p > numel(data) || floor(p)~=p
        error('样本索引 p 越界或不是整数');
    end
    if ~isfield(data(p), fieldname)
        error("data(%d) 中没有字段 '%s'", p, fieldname);
    end

    F = data(p).(fieldname);  % 假定为 m×r
    if ~ismatrix(F)
        error("字段 '%s' 的数据不是二维矩阵，当前维度为 %d", fieldname, ndims(F));
    end
    [m, r] = size(F);

    if length(t) ~= m
        error('时间向量 t 的长度必须等于字段矩阵的行数（m=%d）', m);
    end
    if numel(ab) ~=2 || ab(1) < 1 || ab(2) > r || ab(1) > ab(2)
        error('ab 必须是合法的区间 [a, b]，且 1 ≤ a ≤ b ≤ %d', r);
    end

    a = ab(1);
    b = ab(2);
    cols = a:b;
    Fsub = F(:, cols);  % m x (b-a+1)

    % 绘图
    figure;
    plot(t, Fsub, 'LineWidth', 1.5);
    xlabel('Time');
    ylabel(sprintf('%s components', fieldname));
    title(sprintf('Sample %d: %s columns %d to %d vs time', p, fieldname, a, b));
    % legend_labels = arrayfun(@(c) sprintf('%s_{%d}', fieldname, c), cols, 'UniformOutput', false);
    % legend(legend_labels, 'Location', 'best');
    grid on;
end