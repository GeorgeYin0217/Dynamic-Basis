function X_sel = select_X_by_aDEIM(X, DEIM)
% select_X_by_DEIM
% 向量化抽取：按 DEIM.field(a).P_all{t} 从张量 X(m×n×d) 中抽取得到 X_sel(m×p×d)
%
% 输入
%   X    : m×n×d （时间×空间×场）
%   DEIM : 结构体，要求 DEIM.field(a).P_all{t} = 索引向量（长度恒为 p）
%
% 输出
%   X_sel : m×p×d，满足 X_sel(t,:,a) = X(t, DEIM.field(a).P_all{t}, a)
%
% 说明：全程无显式 for 循环，使用 cellfun/arrayfun + 线性索引实现。

    % ------------ 基本检查 ------------
    if nargin < 2
        error('调用方式：X_sel = select_X_by_DEIM(X, DEIM)');
    end
    if ~isstruct(DEIM) || ~isfield(DEIM, 'field')
        error('DEIM 必须为包含字段 .field 的结构体。');
    end
    [m, n, d] = size(X);
    if numel(DEIM.field) ~= d
        error('DEIM.field 的长度 (%d) 必须等于 X 的场数 d=%d。', numel(DEIM.field), d);
    end

    % ------------ 1) 推断并校验 p ------------
    % len_cells: 1×d cell，每个元素是 m×1，记录该场每个时间点索引长度
    len_cells = arrayfun(@(fld) cellfun(@numel, fld.P_all(:)), DEIM.field, 'UniformOutput', false);
    % len_mat: d×m，便于一致性检查
    len_mat   = cell2mat(cellfun(@(v) v(:).', len_cells, 'UniformOutput', false).');
    p         = mode(len_mat(:));
    if any(len_mat(:) ~= p)
        error('DEIM 索引长度不一致：存在 |P_{t,α}| ≠ p 的情况。');
    end
    if p <= 0 || p > n
        error('推断到的 p=%d 非法（应在 1..n 之间）。', p);
    end

    % ------------ 2) 组装索引张量 P_stack (m×p×d) ------------
    % 将每个场 a 的 {P_all{t}}（1×p 行向量）纵向拼成 m×p，再沿第三维拼成 m×p×d
    P_row_cells = arrayfun(@(a) cellfun(@(v) reshape(v,1,[]), ...
                                 DEIM.field(a).P_all(:), 'UniformOutput', false), ...
                           1:d, 'UniformOutput', false);       % 1×d cell，每个是 m×1 cell(1×p)
    P_mats      = cellfun(@(C) cell2mat(C), P_row_cells, 'UniformOutput', false); % 1×d cell，每个 m×p
    P_stack     = cat(3, P_mats{:});                           % m×p×d（索引）

    % ------------ 3) 构造线性索引并一次性抽取 ------------
    Tgrid = repmat((1:m).', 1, p, d);                % m×p×d：时间索引 t
    Agrid = repmat(reshape(1:d,1,1,d), m, p, 1);     % m×p×d：场索引 α
    L     = sub2ind([m n d], Tgrid, P_stack, Agrid); % m×p×d：线性索引

    X_sel = reshape(X(L), m, p, d);                  % 结果：m×p×d
end
