function DEIM = build_aDEIM_tensor_dyn(X, U, w, ms)
% build_aDEIM_dynamic  (v2: 从 t=1 开始自适应更新)
% -------------------------------------------------------------------------
% 自适应 DEIM（并行按场）主程序：对快照张量 X(m×n×d) 执行 aDEIM，并以“张量”
% 形式集中存储每个时间点 t、每个场 α 的关键量：
%   - DEIM.D4     : m×r×r×d，          其中 D4(t,:,:,a)     = 𝐃_{tα}^⊤
%   - DEIM.D4_inv : m×r×r×d，          其中 D4_inv(t,:,:,a) = (𝐃_{tα}^⊤)^{-1}
%   - DEIM.T4     : m×r×n×d，          其中 T4(t,:,:,a)     = 𝐃_{tα}^⊤ · 𝐔_{tα}^⊤
%   - DEIM.U4     : m×n×r×d，          其中 U4(t,:,:,a)     = 𝐔_{tα}
% 同时，为方便后续快速子采样重构，保留每场的“选点序列”：
%   - DEIM.field(a).P_all{t} = 𝐏_{tα}（长度 r 的列向量，存样本点索引）
%
% 记号与维度：
%   m : 时间步数（mode-1）
%   n : 空间自由度（mode-2）
%   d : 物理场个数（mode-3）
%   r : 模态截断数（= size(U,2)）
%   𝐗 ∈ ℝ^{m×n×d}，第 α 个场的 t 时刻全场真值为 𝐱_{tα} = X(t,:,a)^⊤ ∈ ℝ^n
%   𝐔_{tα} ∈ ℝ^{n×r} 为 t 时刻 α 场的“时变空间模态矩阵”
%   𝐏_{tα} ∈ ℤ^{r×1} 为 DEIM 选点索引；取样算子可写为 𝐒_{tα} = 𝐈(:,𝐏_{tα})
%   定义 𝐀_{tα} := 𝐔_{tα}(𝐏_{tα},:) ∈ ℝ^{r×r}
%   𝐃_{tα}^⊤ := (𝐀_{tα}\𝐈_r)^⊤ = (𝐀_{tα}^{-1})^⊤ = 𝐀_{tα}^{-⊤}
%   因此 (𝐃_{tα}^⊤)^{-1} = 𝐀_{tα}^⊤ = 𝐔_{tα}(𝐏_{tα},:)^⊤
%
% 与上一版的区别：
%   ✔ 去除“预热阶段”，改为 t=1..m 每一步都进行 aDEIM 更新；
%   ✔ 对于 t<w，滑窗长度自动取 w_eff = t（仅用已获得的在线帧）。
%
% 输入：
%   X  : m×n×d 的快照张量（mode-1 时间，mode-2 空间，mode-3 场）
%   U  : n×r 的静态初始基底（用于 warm-up 与在线对比评估）
%   w  : 滑动窗口最大长度
%   ms : 每步扩展的随机候选点个数（与 Pcur 合并去重后形成 Pu）
%
% 输出结构体 DEIM：
%   .params      : 记录 m,n,d,r,w 及自适应尝试次数、最终 ms 等
%   .init        : 初始静态基底与初始 DEIM 选点 {U0, P0}
%   .D4, .D4_inv : 见上（集中张量存储）
%   .T4, .U4     : 见上（集中张量存储）
%   .field(a)    : 场级元数据：P_all{t}、在线误差统计、|Pu| 平均值等
%
% 数值与实现要点：
%   1) 计算 𝐃_{tα}^⊤ 时使用 (A\I)^⊤，避免显式 inv(A)；稳定性更好。
%   2) (𝐃_{tα}^⊤)^{-1} = 𝐀_{tα}^⊤，可直接由 Ucur( Pcur,: ).' 得到（O(r^2)）。
%   3) 自 t=1 起每步更新：对 t<w 自动使用 w_eff=t 的短窗（无需离线帧）。
%   4) 并行策略：按场 α 使用 parfor；场内按时间 t 递推。
%   5) 若检测到复数基底（非实 𝐔_{tα}），逐次降低 ms（×0.9）并重试（至多 10 次）。
%
% 依赖：
%   [P0,~]      = QR_deim(U)                 % 初始 DEIM 选点
%   [Unew,Pnew] = aDEIM(U, P, Pu, F)         % 自适应更新（F ∈ ℝ^{|Pu|×w_eff}）
% -------------------------------------------------------------------------

    % === 基础尺寸/参数检查 ===
    [m,n,d] = size(X);
    [nU,r]  = size(U);
    if nU~=n || ~(isscalar(w) && isscalar(ms))
        error('输入非法：size(U,1) 必须等于 n，w 与 ms 需为标量。');
    end
    if ~(w>=1 && w<=m && ms>=1)
        error('参数范围非法：需满足 1 ≤ w ≤ m 且 ms ≥ 1。');
    end

    % === 初始 DEIM 选点（静态基底 U 上） ===
    [P0, ~] = QR_deim(U);               % P0: r×1
    if numel(P0) ~= r, error('QR_deim(U) 返回长度必须等于 r。'); end
    P0 = P0(:);

    % === 外层重试：若出现复数基底，逐次降低 ms 并全场重算（至多 10 次） ===
    maxRetries = 10;
    ms_try     = max(1, floor(ms));
    attempt    = 0;
    success_all_fields = false;

    % === 场级元数据模板（保留 P_all 与在线误差统计） ===
    field_template = struct( ...
        'P_all',            {cell(1,m)}, ...   % 每时刻 t 的选点 𝐏_{tα}（r×1）
        'check_idx',        [], ...
        'avg_rel_err_dyn',  NaN, ...
        'avg_rel_err_stat', NaN, ...
        'avg_improve',      NaN, ...
        'avg_Pu_len',       NaN ...
    );
    field_out = repmat(field_template,1,d);

    % === 预分配集中张量 ===
    D4     = zeros(m, r, r, d);
    D4_inv = zeros(m, r, r, d);
    T4     = zeros(m, r, n, d);
    U4     = zeros(m, n, r, d);

    while ~success_all_fields && attempt < maxRetries
        attempt = attempt + 1;

        % --- parfor 捕获的只读副本 ---
        X_local  = X;      U0_local = U;      P0_local = P0;
        w_local  = w;      ms_local = ms_try;

        % === 在线抽查点：从 1 到 floor(m/2) 随机取 ≤10 个时刻（可保留/调整） ===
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

        complex_flag = false(1,d);  % 标记是否出现非实 𝐔_{tα}

        % ========================= 并行：按场 α =========================
        parfor a = 1:d
            % ---- 场内临时三张量页（写完后一次性回填全局）----
            D4_a     = zeros(m, r, r);
            D4inv_a  = zeros(m, r, r);
            T4_a     = zeros(m, r, n);
            U4_a     = zeros(m, n, r);

            Fout = field_template;  % 本场元数据
            Ucur = U0_local;        % 当前（随时间更新的）基底 𝐔_{tα}
            Pcur = P0_local;        % 当前（随时间更新的）选点 𝐏_{tα}

            errs_dyn  = [];                  % 动态基底在线相对误差
            errs_stat = [];                  % 静态基底在线相对误差
            chk_idx   = [];
            pu_lens   = [];

            % ---- 自适应阶段：t = 1..m，逐步递推 ----
            for t = 1:m
                % 1) 扩展候选集：Pu = unique([Pcur; 随机 ms 个])
                Pu = unique([Pcur; randi(n, ms_local, 1)]);

                % 2) 构造滑窗 F ∈ ℝ^{|Pu|×w_eff}：使用最近 w_eff 帧（w_eff = min(w, t)）
                t0    = max(1, t - w_local + 1);
                idx_w = t0:t;
                Fmat  = X_local(idx_w, Pu, a).';   % |Pu|×w_eff

                % 3) aDEIM 更新（返回新 𝐔_{tα}, 𝐏_{tα}）
                [Ucur, Pcur] = aDEIM(Ucur, Pcur, Pu, Fmat);
                Pcur = Pcur(:);

                % 4) 复数检测：若 𝐔_{tα} 非实，记录并终止本场，待全局降 ms 重试
                if ~isreal(Ucur)
                    complex_flag(a) = true;
                    break;
                end

                % 5) 写入张量页与 P_all
                A  = Ucur(Pcur, :);          % r×r
                DT = (A \ eye(r)).';         % r×r

                D4_a(t,:,:)    = DT;
                D4inv_a(t,:,:) = A.';              % (𝐃_{tα}^⊤)^{-1}
                T4_a(t,:,:)    = DT * (Ucur.');    % r×n
                U4_a(t,:,:)    = Ucur;             % n×r
                Fout.P_all{t}  = Pcur;

                % 6) 在线抽查误差（≤10 次）
                if ~isempty(t_check_global) && any(t == t_check_global)
                    pu_lens(end+1) = numel(Pu); %#ok<AGROW>

                    % 真值 𝐱_{tα}
                    truth = (X_local(t, :, a)).';             % n×1
                    denom = max(1, norm(truth));

                    % 动态基底重构：𝐱̂_dyn = 𝐔_{tα} ( 𝐔_{tα}(𝐏_{tα},:) \ (𝐒_{tα}^⊤ 𝐱) )
                    xr_dyn  = (X_local(t, Pcur, a)).';        % r×1
                    rec_dyn = Ucur * (Ucur(Pcur, :) \ xr_dyn);
                    err_dyn = norm(truth - rec_dyn) / denom;

                    % 静态基底重构：𝐱̂_stat = 𝐔 ( 𝐔(𝐏0,:) \ (𝐒0^⊤ 𝐱) )
                    xs_stat  = (X_local(t, P0_local, a)).';   % r×1
                    rec_stat = U0_local * (U0_local(P0_local, :) \ xs_stat);
                    err_stat = norm(truth - rec_stat) / denom;

                    errs_dyn(end+1)  = err_dyn;   %#ok<AGROW>
                    errs_stat(end+1) = err_stat;  %#ok<AGROW>
                    chk_idx(end+1)   = t;         %#ok<AGROW>
                end
            end

            % ---- 在线统计：均值与改进比例 ----
            if ~isempty(errs_stat)
                Fout.avg_rel_err_stat = mean(errs_stat);
                Fout.avg_rel_err_dyn  = mean(errs_dyn);
                eps_guard = 1e-12;
                improve_vec = (errs_stat - errs_dyn) ./ max(errs_stat, eps_guard);
                Fout.avg_improve = mean(improve_vec);
            end
            Fout.check_idx  = chk_idx;
            if ~isempty(pu_lens)
                Fout.avg_Pu_len = mean(pu_lens);
            end

            % ---- 回填至全局张量（第 a 个场）----
            D4(:,:,:,a)     = D4_a;
            D4_inv(:,:,:,a) = D4inv_a;
            T4(:,:,:,a)     = T4_a;
            U4(:,:,:,a)     = U4_a;

            field_out(a) = Fout;
        end
        % ======================= 并行结束 =======================

        % 若任一场出现复数基底，则降低 ms 并整体重算
        success_all_fields = ~any(complex_flag);
        if ~success_all_fields
            old_ms = ms_try;
            ms_try = max(1, floor(0.9 * ms_try));   % 每次降低 10%
            warning('检测到复数：ms 从 %d 降至 %d，重试（attempt %d/%d）。', ...
                    old_ms, ms_try, attempt, maxRetries);
        end
    end

    if ~success_all_fields
        error('aDEIM 在最大重试次数内仍出现复数（ms 最终降至 %d）。', ms_try);
    end

    % === 组装输出 ===
    DEIM = struct();
    DEIM.params = struct('m',m,'n',n,'d',d,'r',r, ...
                         'w',w,'ms_initial',ms,'ms_final',ms_try, ...
                         'attempts',attempt);
    DEIM.init   = struct('U0',U,'P0',P0);

    % 集中张量
    DEIM.D4     = D4;        % m×r×r×d
    DEIM.D4_inv = D4_inv;    % m×r×r×d
    DEIM.T4     = T4;        % m×r×n×d
    DEIM.U4     = U4;        % m×n×r×d

    % 场级元数据（含 P_all 与在线误差统计）
    DEIM.field  = field_out;

    % === 打印每个场的在线检查统计（如有） ===
    for a = 1:d
        kchk = numel(DEIM.field(a).check_idx);
        fprintf('Field %d:\n', a);
        if kchk > 0
            fprintf(['mean err (static)=%.3e\n' ...
                     'mean err (dynamic)=%.3e\n' ...
                     'mean improvement=%.2f%%\n' ...
                     'mean |Pu| at checks=%.2f\n'], ...
                DEIM.field(a).avg_rel_err_stat, ...
                DEIM.field(a).avg_rel_err_dyn, ...
                100*DEIM.field(a).avg_improve, ...
                DEIM.field(a).avg_Pu_len);
        else
            fprintf('no online checks performed.\n');
        end
        fprintf('\n');
    end
end