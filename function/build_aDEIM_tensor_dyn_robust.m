function DEIM = build_aDEIM_tensor_dyn_robust(X, U, win, ms, gamma)
% build_aDEIM_tensor_dyn_robust  （阶段式窗口 + 遗忘因子 + 条件触发自适应缩放）
% -------------------------------------------------------------------------
% 与上一版差异：
% 1) 传入窗口矩阵 win (s×2) 取代单一窗口 w：
%    win(i,1) 为时间分段的右端比例（累积，∈(0,1] 且严格递增），
%    win(i,2) 为该分段使用的窗口长度（正整数）。
%    例如 win=[0.1,5; 0.3,20; 1,10] 表示：
%      t/m ∈ [0,0.1]      用 5；
%      t/m ∈ (0.1,0.3]    用 20；
%      t/m ∈ (0.3,1]      用 10。
% 2) 每步实际窗口 w_eff = min( floor(w_scale * w_stage(t)), t )，其中 w_stage(t) 由 win 决定；
% 3) 若出现复数，不再改 ms，而是根据回归条件性（rcondGram）**整体缩放窗口表**：
%    w_scale ← w_scale * grow_fac（扩大）或 * shrink_fac（缩短），并整场重算；
% 4) 条件性仅在“在线抽查点”或失败时刻计算，降低开销；
% 5) 遗忘因子 gamma 传入 aDEIM（你已将 aDEIM 改为带 gamma）。
%
% 输入：
%   X    : m×n×d 快照张量
%   U    : n×r 初始基底
%   win  : s×2 阶段窗口表（见上）
%   ms   : 每步新增随机采样点数
%   gamma: （可选）遗忘因子，标量 ∈(0,1]；缺省 0.95；=1 表示等权
%
% 输出同原版（并在 params 中记录 win 与最终缩放因子 w_scale_final）。
% -------------------------------------------------------------------------

    % === 基础尺寸/参数检查 ===
    if nargin < 5 || isempty(gamma), gamma = 0.95; end
    [m,n,d] = size(X);
    [nU,r]  = size(U);
    if nU~=n || ~ismatrix(win) || size(win,2)~=2 || ~(isscalar(ms))
        error('输入非法：size(U,1)=n；win 为 s×2；ms 为标量。');
    end
    if ~(ms>=1), error('参数范围非法：ms ≥ 1。'); end

    % --- 检查/规范化 win ---
    win = double(win);
    if any(~isfinite(win(:))) || any(win(:,1)<=0) || any(win(:,1)>1) ...
       || any(diff(win(:,1))<=0) || win(end,1) < 1-1e-12
        error('win 的第一列需严格递增且落在 (0,1]，最后一段右端应为 1。');
    end
    if any(win(:,2) < 1)
        error('win 的第二列（窗口长度）必须 ≥ 1。');
    end

    % === 初始 DEIM 选点（静态基底 U 上） ===
    [P0, ~] = QR_deim(U);               % r×1
    if numel(P0) ~= r, error('QR_deim(U) 必须返回 r 个点。'); end
    P0 = P0(:);

    % === 鲁棒重试：仅缩放窗口表（不改 ms） ===
    maxRetries = 10;
    attempt    = 0;
    w_scale    = 1.0;                    % 窗口表的全局缩放因子
    success_all_fields = false;

    % 条件性阈值（用 rcondGram = rcond( (U(S,:))^T U(S,:) )）
    rcond_warn = 1e-10;                  % ≈ cond2(U(S,:)) > 1e5
    rcond_bad  = 1e-12;                  % ≈ cond2(U(S,:)) > 1e6
    shrink_fac = 0.8;                    % 窗口缩放（缩短）
    grow_fac   = 1.25;                   % 窗口缩放（扩大）

    % === 预分配集中张量 ===
    D4     = zeros(m, r, r, d);
    D4_inv = zeros(m, r, r, d);
    T4     = zeros(m, r, n, d);
    U4     = zeros(m, n, r, d);

    field_template = struct( ...
        'P_all',            {cell(1,m)}, ...
        'check_idx',        [], ...
        'avg_rel_err_dyn',  NaN, ...
        'avg_rel_err_stat', NaN, ...
        'avg_improve',      NaN, ...
        'avg_Pu_len',       NaN, ...
        'rcondGram_median', NaN, ...
        'rcondGram_min',    NaN ...
    );
    field_out = repmat(field_template,1,d);

    while ~success_all_fields && attempt < maxRetries
        attempt = attempt + 1;

        % --- 只读副本 ---
        X_local   = X;
        U0_local  = U;
        P0_local  = P0;
        win_local = win;
        ms_local  = ms;
        w_scale_local = w_scale;

        % 在线抽查点：1..floor(m/2) 随机 ≤10 个
        if m >= 1
            t_lo = 1;  t_hi = max(1, floor(m/2));
            cand = t_lo:t_hi;  K = min(10, numel(cand));
            if K > 0
                rp = randperm(numel(cand), K);
                t_check_global = sort(cand(rp));
            else
                t_check_global = [];
            end
        else
            t_check_global = [];
        end
        Kcheck = numel(t_check_global);

        complex_flag  = false(1,d);
        rcond_med_all = nan(1,d);
        rcond_min_all = nan(1,d);

        % ========================= 并行：按场 α =========================
        parfor a = 1:d
            % 局部页
            D4_a     = zeros(m, r, r);
            D4inv_a  = zeros(m, r, r);
            T4_a     = zeros(m, r, n);
            U4_a     = zeros(m, n, r);

            Fout = field_template;
            Ucur = U0_local;
            Pcur = P0_local;

            errs_dyn  = [];
            errs_stat = [];
            pu_lens   = [];
            chk_idx   = [];

            rcond_at_checks = NaN(1, Kcheck);
            rcond_at_fail   = NaN;

            % === 主循环 t = 1..m ===
            for t = 1:m
                % (1) 采样点集合
                Pu = unique([Pcur; randi(n, ms_local, 1)]);

                % (2) 阶段窗口（按 win_local & w_scale_local），再切到 t
                frac = t / m;
                idx  = find(frac <= win_local(:,1), 1, 'first');
                if isempty(idx), idx = size(win_local,1); end
                w_stage = win_local(idx,2);
                w_eff   = min(t, max(1, floor(w_scale_local * w_stage)));

                % 构造窗口数据 F
                t0    = max(1, t - w_eff + 1);
                idx_w = t0:t;
                Fmat  = X_local(idx_w, Pu, a).';   % |Pu|×w_eff

                % (2.5) 若 t 是抽查点，计算一次 rcondGram
                if ~isempty(t_check_global)
                    pos = find(t_check_global==t, 1);
                    if ~isempty(pos)
                        US = Ucur(Pu, :);           % |S|×r
                        G  = US.' * US;             % r×r Gram
                        rcond_at_checks(pos) = rcond(G);
                    end
                end

                % (3) aDEIM 更新（带遗忘因子）
                Uprev = Ucur;  Sprev = Pu;         % 供失败时记录条件性
                [Ucur, Pcur] = aDEIM(Ucur, Pcur, Pu, Fmat, gamma);
                Pcur = Pcur(:);

                % (4) 复数检测
                if ~isreal(Ucur)
                    US_fail = Uprev(Sprev, :);
                    G_fail  = US_fail.' * US_fail;
                    rcond_at_fail = rcond(G_fail);
                    complex_flag(a) = true;
                    break;
                end

                % (5) 写入张量页
                A  = Ucur(Pcur, :);              % r×r
                DT = (A \ eye(r)).';             % r×r
                D4_a(t,:,:)    = DT;
                D4inv_a(t,:,:) = A.';
                T4_a(t,:,:)    = DT * (Ucur.');
                U4_a(t,:,:)    = Ucur;
                Fout.P_all{t}  = Pcur;

                % (6) 在线抽查误差
                if ~isempty(t_check_global) && any(t == t_check_global)
                    pu_lens(end+1) = numel(Pu); %#ok<AGROW>
                    truth = (X_local(t, :, a)).';
                    denom = max(1, norm(truth));
                    xr_dyn  = (X_local(t, Pcur, a)).';
                    rec_dyn = Ucur * (Ucur(Pcur, :) \ xr_dyn);
                    err_dyn = norm(truth - rec_dyn) / denom;
                    xs_stat  = (X_local(t, P0_local, a)).';
                    rec_stat = U0_local * (U0_local(P0_local, :) \ xs_stat);
                    err_stat = norm(truth - rec_stat) / denom;
                    errs_dyn(end+1)  = err_dyn; %#ok<AGROW>
                    errs_stat(end+1) = err_stat; %#ok<AGROW>
                    chk_idx(end+1)   = t;       %#ok<AGROW>
                end
            end % t

            % === 场内统计 ===
            rc_all = rcond_at_checks;
            if ~isnan(rcond_at_fail), rc_all = [rc_all, rcond_at_fail]; end %#ok<AGROW>
            rc_all = rc_all(isfinite(rc_all));
            if ~isempty(rc_all)
                rcond_med_all(a) = median(rc_all);
                rcond_min_all(a) = min(rc_all);
            end

            if ~isempty(errs_stat)
                Fout.avg_rel_err_stat = mean(errs_stat);
                Fout.avg_rel_err_dyn  = mean(errs_dyn);
                eps_guard = 1e-12;
                improve_vec = (errs_stat - errs_dyn) ./ max(errs_stat, eps_guard);
                Fout.avg_improve = mean(improve_vec);
            end
            if ~isempty(pu_lens), Fout.avg_Pu_len = mean(pu_lens); end
            Fout.check_idx        = chk_idx;
            Fout.rcondGram_median = rcond_med_all(a);
            Fout.rcondGram_min    = rcond_min_all(a);

            % 回填
            D4(:,:,:,a)     = D4_a;
            D4_inv(:,:,:,a) = D4inv_a;
            T4(:,:,:,a)     = T4_a;
            U4(:,:,:,a)     = U4_a;
            field_out(a)    = Fout;
        end
        % ======================= 并行结束 =======================

        % === 若复数，则按 rcondGram 调整窗口表缩放因子，再整体重算 ===
        success_all_fields = ~any(complex_flag);
        if ~success_all_fields
            rc_med = median(rcond_med_all);
            rc_min = min(rcond_min_all);

            if ~isfinite(rc_min)
                % 极早失败：先扩大窗口
                new_scale = grow_fac * w_scale;
                warning('复数/无统计 → 扩大窗口表：scale %.3g → %.3g（attempt %d/%d）。', ...
                        w_scale, new_scale, attempt, maxRetries);
                w_scale = new_scale;
            elseif rc_min < rcond_bad
                new_scale = grow_fac * w_scale;
                warning(['复数且 rcondGram_min=%.3e<%.1e（≈ cond>1e6）→ 扩大窗口表：', ...
                         'scale %.3g → %.3g（attempt %d/%d）。'], ...
                        rc_min, rcond_bad, w_scale, new_scale, attempt, maxRetries);
                w_scale = new_scale;
            elseif rc_med < rcond_warn
                new_scale = grow_fac * w_scale;
                warning(['复数且 rcondGram_median=%.3e<%.1e（≈ cond>1e5）→ 略扩：', ...
                         'scale %.3g → %.3g（attempt %d/%d）。'], ...
                        rc_med, rcond_warn, w_scale, new_scale, attempt, maxRetries);
                w_scale = new_scale;
            else
                new_scale = max(0.2, shrink_fac * w_scale);  % 不让过小
                warning(['复数但 rcond 尚可（median=%.3e, min=%.3e）→ 缩短窗口表：', ...
                         'scale %.3g → %.3g（attempt %d/%d）。'], ...
                        rc_med, rc_min, w_scale, new_scale, attempt, maxRetries);
                w_scale = new_scale;
            end
        end
    end

    if ~success_all_fields
        error('aDEIM 在最大重试次数内仍出现复数（最终窗口缩放因子 w_scale=%.3g）。', w_scale);
    end

    % === 组装输出 ===
    DEIM = struct();
    DEIM.params = struct('m',m,'n',n,'d',d,'r',r, ...
                         'win',win,'w_scale_final',w_scale, ...
                         'ms',ms,'gamma',gamma, ...
                         'attempts',attempt);
    DEIM.init   = struct('U0',U,'P0',P0);

    % 集中张量
    DEIM.D4     = D4;        % m×r×r×d
    DEIM.D4_inv = D4_inv;    % m×r×r×d
    DEIM.T4     = T4;        % m×r×n×d
    DEIM.U4     = U4;        % m×n×r×d

    % 场级元数据
    DEIM.field  = field_out;

    % === 打印统计（将 rcondGram 近似为 cond2 便于直观） ===
    for a = 1:d
        kchk = numel(DEIM.field(a).check_idx);
        rc_med = DEIM.field(a).rcondGram_median;
        rc_min = DEIM.field(a).rcondGram_min;
        cond_med_est = 1./sqrt(max(rc_med, eps));
        cond_max_est = 1./sqrt(max(rc_min, eps));
        fprintf('Field %d:\n', a);
        if kchk > 0
            fprintf(['mean err (static)=%.3e\n' ...
                     'mean err (dynamic)=%.3e\n' ...
                     'mean improvement=%.2f%%\n' ...
                     'mean |Pu| at checks=%.2f\n' ...
                     'cond_est median≈%.3e, max≈%.3e\n'], ...
                DEIM.field(a).avg_rel_err_stat, ...
                DEIM.field(a).avg_rel_err_dyn, ...
                100*DEIM.field(a).avg_improve, ...
                DEIM.field(a).avg_Pu_len, ...
                cond_med_est, cond_max_est);
        else
            fprintf(['no online checks performed.\n' ...
                     'cond_est median≈%.3e, max≈%.3e\n'], ...
                cond_med_est, cond_max_est);
        end
        fprintf('\n');
    end
end
