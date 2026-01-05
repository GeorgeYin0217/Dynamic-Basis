function Metrics = eval_basis_subspace_rates(DEIM, dt)
% eval_basis_subspace_rates
% -------------------------------------------------------------------------
% 功能：
%   基于 DEIM 结构体评估“基底变化率”（子空间内角速度）与“子空间变化率”（Grassmann 漂移），
%   返回逐场/逐时刻指标与场级/全局汇总统计；并在函数结束时打印“每个场的主要平均结果”。
%   【本次修改】新增打印 maxTheta 的平均值（mean(MaxTheta)）。
%
% 输入：
%   DEIM : 结构体，至少包含 U4 ∈ ℝ^{m×n×r×d}（每步列近似正交）
%          （可选）DEIM.field(a).alpha{t} ∈ ℝ^{n×q_t}，DEIM.field(a).beta{t} ∈ ℝ^{r×q_t}
%   dt   : 标量，时间步长（若为空或未提供，默认 1）
%
% 输出：
%   Metrics : 结构体，含下列字段
%       .v_subspace(d, m-1)  —— 子空间变化率（||θ||_2 / dt）
%       .v_proj(d, m-1)      —— 投影差速率（||P_t-P_{t-1}||_F / dt）
%       .v_basis(d, m-1)     —— 基底变化率（||Ω||_F）
%       .v_normal(d, m-1)    —— 法向分量速率（||Δ||_F / dt）
%       .maxTheta(d, m-1)    —— 最大主角度
%       .eta(d, m-1)         —— 新颖度（可选，若有 alpha）
%       .driftD(d, m-1)      —— 漂移功率代理（可选，若有 alpha/beta）
%       .field_summary       —— 每个场的分位/极值统计（含 mean_maxTheta）
%       .global              —— 全局统计（中位数）
% -------------------------------------------------------------------------

    if nargin < 2 || isempty(dt), dt = 1.0; end

    % —— 基本检查与尺寸 —— 
    if ~isfield(DEIM,'U4')
        error('DEIM.U4 缺失（应为 m×n×r×d 四阶张量）。');
    end
    U4 = DEIM.U4;
    [mT,~,r,d] = size(U4);

    hasAB = isfield(DEIM,'field') && ~isempty(DEIM.field) ...
            && isfield(DEIM.field(1),'alpha') && iscell(DEIM.field(1).alpha) ...
            && isfield(DEIM.field(1),'beta')  && iscell(DEIM.field(1).beta);

    % —— 预分配指标 —— 
    v_subspace = nan(d, mT-1);   % 子空间变化率
    v_proj     = nan(d, mT-1);   % 投影差速率
    v_basis    = nan(d, mT-1);   % 基底变化率
    v_normal   = nan(d, mT-1);   % 法向分量速率
    maxTheta   = nan(d, mT-1);   % 最大主角度
    eta        = nan(d, mT-1);   % 新颖度（可选）
    driftD     = nan(d, mT-1);   % 漂移功率代理（可选）

    % —— 主循环：逐场、逐时间 —— 
    for a = 1:d
        for t = 2:mT
            Uprev = squeeze(U4(t-1,:,:,a));   % n×r
            Ucurr = squeeze(U4(t  ,:,:,a));   % n×r
            if isempty(Uprev) || isempty(Ucurr), continue; end

            % 轻量正交化（稳健）
            [Uprev,~] = qr(Uprev,0);
            [Ucurr,~] = qr(Ucurr,0);

            % 过渡矩阵
            Rk = Uprev' * Ucurr;             % r×r

            % —— 列符号对齐并去反射，使 Rk_al ≈ I 且 det>0 —— 
            Sdiag = sign(diag(Rk)); Sdiag(Sdiag==0) = 1;
            S = diag(Sdiag);
            Rk_al    = Rk * S;
            Ucurr_al = Ucurr * S;
            if det(Rk_al) < 0
                S(end,end) = -S(end,end);
                Rk_al    = Rk * S;
                Ucurr_al = Ucurr * S;
            end

            % 主角度（用对齐后的 Rk_al）
            cs = svd(Rk_al);
            cs = max(min(cs,1),-1);
            theta = acos(cs);                 % r×1
            gdist = norm(theta,2);

            % 子空间变化率与投影差速率
            v_subspace(a,t-1) = gdist / dt;
            v_proj(a,t-1)     = sqrt(2*sum(sin(theta).^2)) / dt;
            maxTheta(a,t-1)   = max(theta);

            % —— 实 Schur 分解构造“角速度生成元”Ω —— 
            [Qsch, Tsch] = schur(Rk_al,'real');   % Rk_al = Qsch*Tsch*Qsch'
            Lblock = zeros(r);
            i = 1; eps_pi = 1e-8;
            while i <= r
                if i<r && abs(Tsch(i+1,i)) > 1e-12
                    % 2×2 旋转块 [c -s; s c]
                    c = Tsch(i,i); s = Tsch(i,i+1);
                    theta2 = atan2(s, c);         % (-pi, pi]
                    if abs(abs(theta2)-pi) < eps_pi
                        theta2 = sign(theta2) * (pi - eps_pi);
                    end
                    J = [0 -1; 1 0];
                    Lblock(i:i+1, i:i+1) = theta2 * J;
                    i = i + 2;
                else
                    % 1×1 块（通常 ~ +1），斜对称对角为 0，无需处理
                    i = i + 1;
                end
            end
            Ok_try = (1/dt) * Qsch * Lblock * Qsch';   % 斜对称

            % 数值健壮性回退
            if ~all(isfinite(Ok_try(:))) || norm(Ok_try,'fro') > 1e6
                Ok = (0.5/dt) * (Rk_al - Rk_al');      % 小角近似
            else
                Ok = Ok_try;
            end
            v_basis(a,t-1) = norm(Ok,'fro');

            % —— 法向分量速率（避免构造 I）——
            % Δ = (Ucurr_al - Uprev*(Uprev'*Ucurr_al)) / (Uprev'*Ucurr_al)
            Tmat  = Uprev' * Ucurr_al;                % r×r
            Delta = (Ucurr_al - Uprev*Tmat) / Tmat;   % n×r
            v_normal(a,t-1) = norm(Delta,'fro') / dt;

            % —— 若有 alpha/beta：新颖度与漂移功率代理 —— 
            if hasAB
                alpha_t = DEIM.field(a).alpha{t};     % n×q_t 或 []
                beta_t  = DEIM.field(a).beta{t};      % r×q_t
                if ~isempty(alpha_t) && ~isempty(beta_t)
                    alpha_perp = alpha_t - Uprev*(Uprev'*alpha_t);
                    na  = norm(alpha_t,'fro');
                    nap = norm(alpha_perp,'fro');
                    if na > 0
                        eta(a,t-1) = nap / na;
                    end
                    driftD(a,t-1) = nap * norm(beta_t,'fro') / dt;
                end
            end
        end
    end

    % —— 场级与全局汇总（使用统计工具箱）—— 
    field_summary = struct( ...
        'mean_v_subspace', nan(d,1), 'median_v_subspace', nan(d,1), 'p95_v_subspace', nan(d,1), 'max_v_subspace', nan(d,1), ...
        'mean_v_basis',    nan(d,1), 'median_v_basis',    nan(d,1), 'p95_v_basis',    nan(d,1), 'max_v_basis',    nan(d,1), ...
        'mean_v_normal',   nan(d,1), 'median_v_normal',   nan(d,1), 'p95_v_normal',   nan(d,1), 'max_v_normal',   nan(d,1), ...
        'mean_v_proj',     nan(d,1), 'median_v_proj',     nan(d,1), 'p95_v_proj',     nan(d,1), 'max_v_proj',     nan(d,1), ...
        'mean_maxTheta',   nan(d,1) ...
        );
    if hasAB
        field_summary.mean_eta     = nan(d,1);
        field_summary.median_eta   = nan(d,1);
        field_summary.p95_eta      = nan(d,1);
        field_summary.mean_driftD  = nan(d,1);
        field_summary.median_driftD= nan(d,1);
        field_summary.p95_driftD   = nan(d,1);
    end

    for a = 1:d
        vs = v_subspace(a,:); vb = v_basis(a,:); vn = v_normal(a,:); vp = v_proj(a,:); th = maxTheta(a,:);
        field_summary.mean_v_subspace(a)   = mean(vs,'omitnan');
        field_summary.median_v_subspace(a) = median(vs,'omitnan');
        field_summary.p95_v_subspace(a)    = quantile(vs(~isnan(vs)), 0.95);
        field_summary.max_v_subspace(a)    = max(vs,[],'omitnan');

        field_summary.mean_v_basis(a)      = mean(vb,'omitnan');
        field_summary.median_v_basis(a)    = median(vb,'omitnan');
        field_summary.p95_v_basis(a)       = quantile(vb(~isnan(vb)), 0.95);
        field_summary.max_v_basis(a)       = max(vb,[],'omitnan');

        field_summary.mean_v_normal(a)     = mean(vn,'omitnan');
        field_summary.median_v_normal(a)   = median(vn,'omitnan');
        field_summary.p95_v_normal(a)      = quantile(vn(~isnan(vn)), 0.95);
        field_summary.max_v_normal(a)      = max(vn,[],'omitnan');

        field_summary.mean_v_proj(a)       = mean(vp,'omitnan');
        field_summary.median_v_proj(a)     = median(vp,'omitnan');
        field_summary.p95_v_proj(a)        = quantile(vp(~isnan(vp)), 0.95);
        field_summary.max_v_proj(a)        = max(vp,[],'omitnan');

        field_summary.mean_maxTheta(a)     = mean(th,'omitnan');   % <<< 新增：平均 maxTheta

        if hasAB
            et = eta(a,:); dd = driftD(a,:);
            if any(~isnan(et))
                field_summary.mean_eta(a)     = mean(et,'omitnan');
                field_summary.median_eta(a)   = median(et,'omitnan');
                field_summary.p95_eta(a)      = quantile(et(~isnan(et)), 0.95);
            end
            if any(~isnan(dd))
                field_summary.mean_driftD(a)  = mean(dd,'omitnan');
                field_summary.median_driftD(a)= median(dd,'omitnan');
                field_summary.p95_driftD(a)   = quantile(dd(~isnan(dd)), 0.95);
            end
        end
    end

    % 全局（中位数）
    all_vs = v_subspace(:); all_vb = v_basis(:); all_vn = v_normal(:); all_vp = v_proj(:);
    global_summary = struct( ...
        'median_v_subspace', median(all_vs,'omitnan'), ...
        'median_v_basis',    median(all_vb,'omitnan'), ...
        'median_v_normal',   median(all_vn,'omitnan'), ...
        'median_v_proj',     median(all_vp,'omitnan') ...
        );
    if hasAB
        all_eta = eta(:); all_dd = driftD(:);
        global_summary.median_eta    = median(all_eta,'omitnan');
        global_summary.median_driftD = median(all_dd,'omitnan');
    end

    % —— 组装输出 —— 
    Metrics = struct();
    Metrics.v_subspace = v_subspace;
    Metrics.v_proj     = v_proj;
    Metrics.v_basis    = v_basis;
    Metrics.v_normal   = v_normal;
    Metrics.maxTheta   = maxTheta;
    if hasAB
        Metrics.eta    = eta;
        Metrics.driftD = driftD;
    end
    Metrics.field_summary = field_summary;
    Metrics.global        = global_summary;

    % —— 打印主要结果：每个场的“平均值”，新增 mean(MaxTheta) —— 
    fprintf('=== Basis/Subspace rates (dt=%.3g): per-field time averages ===\n', dt);
    hdr = 'Field | mean(Subspace)  mean(Basis)     mean(Normal)    mean(Projection)    mean(MaxTheta)';
    if hasAB
        hdr = [hdr, '    mean(eta)       mean(driftD)'];
    end
    fprintf('%s\n', hdr);
    for a = 1:d
        line = sprintf('%5d | %14.6e   %14.6e   %14.6e   %14.6e   %14.6e', ...
            a, ...
            field_summary.mean_v_subspace(a), ...
            field_summary.mean_v_basis(a), ...
            field_summary.mean_v_normal(a), ...
            field_summary.mean_v_proj(a), ...
            field_summary.mean_maxTheta(a));
        if hasAB
            line = sprintf('%s   %14.6e   %14.6e', line, ...
                field_summary.mean_eta(a), field_summary.mean_driftD(a));
        end
        fprintf('%s\n', line);
    end
end
