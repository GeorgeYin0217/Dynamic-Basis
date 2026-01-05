function plot_metrics_time(Metrics, t, f_idx)
% plot_metrics_time
% -------------------------------------------------------------------------
% 功能：
%   绘制指定场 f_idx 的所有指标随时间的变化曲线，所有曲线画在同一张图上。
%   不返回图窗句柄；图例放在图内（Location='best'）。
%
% 输入：
%   Metrics : 由 eval_basis_subspace_rates 返回的结构体
%   t       : 时间向量（长度 m），与 DEIM.U4 的第一维一致
%   f_idx   : 场索引（1..d）
%
% 图中说明（英文）：
%   - v_subspace, v_basis 为 “radian/time”
%   - v_proj, v_normal, driftD 为 “1/time”；eta 无量纲
%   - maxTheta 为 “radian”
% -------------------------------------------------------------------------

    % ---- 基本检查 ----
    if nargin < 3
        error('Usage: plot_metrics_time(Metrics, t, f_idx)');
    end
    req = {'v_subspace','v_basis','v_proj','v_normal','maxTheta'};
    for k = 1:numel(req)
        if ~isfield(Metrics, req{k})
            error('Metrics 缺少字段：%s', req{k});
        end
    end
    [d, L] = size(Metrics.v_subspace);   % L = m-1
    if numel(t) ~= L+1
        error('时间向量 t 的长度应为 m，且满足 m-1 = size(Metrics.v_subspace,2)。');
    end
    if f_idx < 1 || f_idx > d
        error('f_idx 越界：应在 1..%d 之间。', d);
    end

    % ---- 取数据（第 f_idx 个场）----
    tt   = t(2:end);                               % 指标对应的时间点
    vsub = squeeze(Metrics.v_subspace(f_idx,:));   % 子空间变化率（rad/time）
    vbas = squeeze(Metrics.v_basis   (f_idx,:));   % 基底变化率（rad/time）
    vprj = squeeze(Metrics.v_proj    (f_idx,:));   % 投影差速率（1/time）
    vnor = squeeze(Metrics.v_normal  (f_idx,:));   % 法向分量速率（1/time）
    mth  = squeeze(Metrics.maxTheta  (f_idx,:));   % 最大主角度（rad）

    hasEta    = isfield(Metrics,'eta')    && size(Metrics.eta,1)    >= f_idx;
    hasDriftD = isfield(Metrics,'driftD') && size(Metrics.driftD,1) >= f_idx;
    if hasEta,    eta  = squeeze(Metrics.eta   (f_idx,:)); else, eta = []; end
    if hasDriftD, dD   = squeeze(Metrics.driftD(f_idx,:)); else, dD  = []; end

    % ---- 绘图 ----
    figure('Color','w','Name',sprintf('Field %d metrics', f_idx));
    hold on; grid on;

    % 依次绘制（所有曲线在同一张图）
    plot(tt, vsub, 'LineWidth',1.6, 'DisplayName','Subspace rate (rad/s)');
    plot(tt, vbas, 'LineWidth',1.6, 'DisplayName','Basis rate (rad/s)');
    plot(tt, vprj, 'LineWidth',1.6, 'DisplayName','Projection rate (1/s)');
    plot(tt, vnor, 'LineWidth',1.6, 'DisplayName','Normal rate (1/s)');
    plot(tt, mth , 'LineWidth',1.6, 'DisplayName','MaxTheta (rad)');

    if hasEta
        plot(tt, eta, 'LineWidth',1.6, 'DisplayName','Novelty \eta (-)');
    end
    if hasDriftD
        plot(tt, dD , 'LineWidth',1.6, 'DisplayName','Drift power proxy (1/s)');
    end

    % 轴与标题（英文）
    xlabel('Time');
    ylabel('Value (mixed units)');
    title(sprintf('All metrics over time — Field %d', f_idx));

    % 图例放在图内
    legend('Location','best');

    hold off;
end
