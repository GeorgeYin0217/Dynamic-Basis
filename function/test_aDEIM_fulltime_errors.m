function Report = test_aDEIM_fulltime_errors(X, DEIM)
% test_aDEIM_fulltime_errors
% -------------------------------------------------------------------------
% 修改要点：
%   - 不再存储 Report.field
%   - 将每个场的三项统计（静态均值、动态均值、提升幅度均值）
%     汇总为一个矩阵 Report.overall.by_field （d×3）：
%       第 i 行对应场 i，三列依次为：
%         [ avg_rel_err_stat(i),  avg_rel_err_dyn(i),  avg_improve(i) ]
%
% 其余误差计算与原实现完全一致（覆盖 t=1..m 全时刻）。
% -------------------------------------------------------------------------

    % === 基本尺寸检查 ===
    [m, n, d] = size(X);
    if ~isfield(DEIM, 'U4') || ~isfield(DEIM, 'init')
        error('DEIM 结构体缺少必要字段（U4/init）。');
    end
    if ~isfield(DEIM.init, 'U0') || ~isfield(DEIM.init, 'P0')
        error('DEIM.init 缺少 U0 或 P0。');
    end

    % === 取基础对象 ===
    U0 = DEIM.init.U0;           % n×r
    P0 = DEIM.init.P0(:);        % r×1
    r  = size(U0, 2);
    if numel(P0) ~= r
        error('DEIM.init.P0 长度必须等于 r。');
    end

    % === 误差容错参数（与主程序一致风格） ===
    eps_guard = 1e-12;

    % === 预分配输出矩阵（m×d） ===
    err_dyn  = NaN(m, d);
    err_stat = NaN(m, d);
    improve  = NaN(m, d);

    % === 主循环：逐场逐时间 ===
    for a = 1:d
        for t = 1:m
            % 真实量（n×1）
            x_true = (X(t, :, a)).';
            denom  = max(1, norm(x_true));

            % ---- 动态重构（U_{tα}, P_{tα}）----
            U_ta = squeeze(DEIM.U4(t, :, :, a));    % n×r
            P_ta = DEIM.field(a).P_all{t};          % 注意：这里读取已有 P_all 仅用于误差评估
            if isempty(P_ta)
                % 正常不应发生；若发生则回退到静态选点
                P_ta = P0;
            else
                P_ta = P_ta(:);
            end
            if numel(P_ta) ~= r
                error('场 %d 时间 %d：P_all{t} 长度不是 r。', a, t);
            end

            y_dyn     = (X(t, P_ta, a)).';          % r×1
            c_dyn     = U_ta(P_ta, :) \ y_dyn;      % r×1
            x_rec_dyn = U_ta * c_dyn;                % n×1
            err_dyn(t, a) = norm(x_true - x_rec_dyn) / denom;

            % ---- 静态重构（U0, P0）----
            y_stat     = (X(t, P0, a)).';           % r×1
            c_stat     = U0(P0, :) \ y_stat;        % r×1
            x_rec_stat = U0 * c_stat;               % n×1
            err_stat(t, a) = norm(x_true - x_rec_stat) / denom;
        end

        % 改进比例（逐时刻）
        improve(:, a) = (err_stat(:, a) - err_dyn(:, a)) ./ max(err_stat(:, a), eps_guard);
    end

    % === 每个场的三项统计 ===
    avg_stat_by_field   = mean(err_stat, 1, 'omitnan').';   % d×1
    avg_dyn_by_field    = mean(err_dyn,  1, 'omitnan').';   % d×1
    avg_impr_by_field   = mean(improve,  1, 'omitnan').';   % d×1

    % === 全局统计（所有 (t,a) 汇总） ===
    overall = struct();
    overall.avg_rel_err_dyn   = mean(err_dyn(:),  'omitnan');     % 标量
    overall.avg_rel_err_stat  = mean(err_stat(:), 'omitnan');     % 标量
    overall.avg_improve       = mean(improve(:),  'omitnan');     % 标量

    % d×3 矩阵：每行对应一个场，列顺序为 [avg_stat, avg_dyn, avg_improve]
    overall.by_field = [avg_stat_by_field, avg_dyn_by_field, avg_impr_by_field];

    % === 组装输出 ===
    Report = struct();
    Report.params   = DEIM.params;            % 保留原参数
    Report.params.eps_guard = eps_guard;
    Report.err_dyn  = err_dyn;                % m×d
    Report.err_stat = err_stat;               % m×d
    Report.improve  = improve;                % m×d
    Report.overall  = overall;                % 含 by_field（d×3）

    % （可选）简短打印
    fprintf('Full-time error report:\n');
    fprintf('  overall mean err (static) = %.3e\n', overall.avg_rel_err_stat);
    fprintf('  overall mean err (dynamic)= %.3e\n', overall.avg_rel_err_dyn);
    fprintf('  overall mean improvement  = %.2f%%\n', 100*overall.avg_improve);
    fprintf('  by_field (d×3) columns: [avg_stat, avg_dyn, avg_improve]\n');
end