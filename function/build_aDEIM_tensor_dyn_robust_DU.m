function DEIM = build_aDEIM_tensor_dyn_robust_DU(X, U_all, win, ms, gamma)
% build_aDEIM_tensor_dyn_robust_DU
% -------------------------------------------------------------------------
% 自适应 DEIM（按场并行、阶段式滑窗、遗忘因子、条件触发窗口缩放）
% 目标：
%   对快照张量 𝓧 ∈ ℝ^{m×n×d} 执行 aDEIM。与传统“共享静态基底”不同，本函数
%   允许“按场初始化静态基底”：输入基底张量 𝐔_all ∈ ℝ^{n×r×d（或 n×r）}，
%   在不同物理场 α 上使用各自的初始静态基底 𝐔_all(:,:,α) 进行 QR_deim 选点、
%   aDEIM 递推与在线对比评估。过程中的关键量集中以“张量页”形式存储，便于后续
%   快速子采样重构与离线分析。
%
% 与先前版本的差异（关键改动）
% -------------------------------------------------------------------------
% 1) 初始静态基底“按场独立”：
%    - 输入 𝐔_all 为 n×r×d 的基底张量；第 α 场使用 𝐔_all(:,:,α) 作为其初始基底。
%    - 若传入二维矩阵 n×r（共享基底），将在内部复制到所有场（与旧用法兼容）。
% 2) 取消 T 的存储，改为存储动态基底的左伪逆：
%    - 不再计算/存储 T4（原 T4(t,:,:,a) = 𝐃_{tα}^⊤·𝐔_{tα}^⊤）。
%    - 新增存储 𝐔_{tα} 的左伪逆 𝐔_{tα}^+ = (𝐔_{tα}^⊤𝐔_{tα})^{-1}𝐔_{tα}^⊤：
%         DEIM.U4inv : m×r×n×d，U4inv(t,:,:,a) = (𝐔_{tα}^⊤𝐔_{tα})^{-1}𝐔_{tα}^⊤
% 3) 其余流程保持与 build_aDEIM_tensor_dyn_robust_pf 一致：
%    - 使用阶段式窗口表 win(s×2) 而非固定窗口；
%    - 出现复数基底时，不改变 ms，而是按条件性缩放“窗口表”并整场重算；
%    - 在线仅在抽查点/失败时计算条件性 rcond，降低开销；
%    - 遗忘因子 gamma 通过 aDEIM 传入。
%
% 记号与维度（遵循：向量 𝐚、矩阵 𝐀、张量 𝓧）
% -------------------------------------------------------------------------
%   m : 时间步数（mode-1）
%   n : 空间自由度（mode-2）
%   d : 物理场个数（mode-3）
%   r : 模态截断数（= size(𝐔_all,2)）
%
%   𝓧 ∈ ℝ^{m×n×d}，第 α 个场在 t 时刻的全场向量 𝐱_{tα} = X(t,:,a)^⊤ ∈ ℝ^n
%   𝐔_{tα} ∈ ℝ^{n×r}：t 时刻 α 场的“时变空间模态”
%   𝐏_{tα} ∈ 𝕫^{r×1}：DEIM 选点索引（长度 r 的列向量）；采样算子 𝐒_{tα} = 𝐈(:,𝐏_{tα})
%   𝐀_{tα} := 𝐔_{tα}(𝐏_{tα},:) ∈ ℝ^{r×r}
%   𝐃_{tα}^⊤ := (𝐀_{tα}\𝐈_r)^⊤ = 𝐀_{tα}^{-⊤}
%   ⇒ (𝐃_{tα}^⊤)^{-1} = 𝐀_{tα}^⊤ = 𝐔_{tα}(𝐏_{tα},:)^⊤
%   𝐔_{tα}^+ := (𝐔_{tα}^⊤𝐔_{tα})^{-1}𝐔_{tα}^⊤ ∈ ℝ^{r×n}  （左伪逆）
%
% 集中张量输出（每个时间 t、每个场 α 的页）：
%   DEIM.D4     : m×r×r×d，          D4(t,:,:,a)     = 𝐃_{tα}^⊤
%   DEIM.D4_inv : m×r×r×d，          D4_inv(t,:,:,a) = (𝐃_{tα}^⊤)^{-1} = (𝐔_{tα}^⊤𝐔_{tα})^{-1}·𝐀_{tα}^⊤
%   DEIM.U4     : m×n×r×d，          U4(t,:,:,a)     = 𝐔_{tα}
%   DEIM.U4inv  : m×r×n×d，          U4inv(t,:,:,a)  = 𝐔_{tα}^+ = (𝐔_{tα}^⊤𝐔_{tα})^{-1}𝐔_{tα}^⊤
%
% 为快速子采样重构保留每场选点序列：
%   DEIM.field(a).P_all{t} = 𝐏_{tα}（长度 r 的列向量：样本点索引）
%
% 输入参数
% -------------------------------------------------------------------------
%   X     : m×n×d 快照张量（mode-1 时间，mode-2 空间，mode-3 场）
%   U_all : n×r×d 初始静态基底张量；若为 n×r，将在内部复制为 n×r×d（共享基底）
%   win   : s×2 的阶段式窗口表：
%           · win(i,1) 为该阶段的右端比例（累积、严格递增，落在 (0,1]，最后一行应为 1）
%           · win(i,2) 为该阶段使用的窗口长度（正整数）
%           例如 win = [0.1,5; 0.3,20; 1,10]：
%              t/m ∈ [0,0.1]      使用窗口 5
%              t/m ∈ (0.1,0.3]    使用窗口 20
%              t/m ∈ (0.3,1]      使用窗口 10
%   ms    : 每步新增随机候选点个数（与当前 𝐏 合并去重后形成候选集 𝒫_u），标量，ms ≥ 1
%   gamma : （可选）遗忘因子 ∈ (0,1]，缺省 0.95；gamma=1 表示等权
%
% 输出结构体字段
% -------------------------------------------------------------------------
%   DEIM.params :
%       .m, .n, .d, .r
%       .win, .w_scale_final   % 最终窗口缩放因子
%       .ms, .gamma
%       .attempts              % 全局重试次数（窗口表缩放后整场重算）
%
%   DEIM.init :
%       .U0  = 𝐔_all           % 初始静态基底张量（若为共享，已复制为 n×r×d）
%       .P0  = 𝐏₀(场1)         % 兼容保留：第 1 场由 QR_deim(𝐔_all(:,:,1)) 得到的初始选点
%                              % 实际每场 α 的初始选点已在 field(a).P_all{1} 中体现
%
%   DEIM.D4, DEIM.D4_inv, DEIM.U4, DEIM.U4inv : 见“集中张量输出”
%
%   DEIM.field(a)  （每个场 α 的统计与元数据）：
%       .P_all{t}           % 𝐏_{tα} 的时间序列
%       .check_idx          % 在线抽查时刻索引（≤10 个，位于 1..⌊m/2⌋）
%       .avg_rel_err_dyn    % 动态（aDEIM）重构相对误差的抽查均值
%       .avg_rel_err_stat   % 静态（初始基底+初始选点）重构相对误差的抽查均值
%       .avg_improve        % (stat - dyn) / max(stat, ε) 的抽查均值（提升比例）
%       .avg_Pu_len         % 抽查时刻候选集 |𝒫_u| 的均值
%       .rcondGram_median   % 抽查/失败点 Gram 条件性的 rcond 中位数
%       .rcondGram_min      % 抽查/失败点 Gram 条件性的 rcond 最小值
%
% 核心流程（按场并行、场内按时间递推）
% -------------------------------------------------------------------------
% 0) 初始化（每个场 α 独立）：
%    · 𝐔_cur ← 𝐔_all(:,:,α)，通过 QR_deim(𝐔_cur) 得到初始选点 𝐏₀(α)
% 1) 对 t = 1..m：
%    (a) 形成候选集：𝒫_u = unique( [𝐏_cur; 随机 ms 个索引] )
%    (b) 阶段式窗口与缩放：
%        · 根据 t/m 在 win 中定位当前阶段，得到 w_stage(t)
%        · w_eff = min( t, max(1, floor(w_scale * w_stage(t))) )
%        · 取窗口帧 idx_w = t0:t（长度 w_eff），构造 𝐅 = 𝓧(idx_w, 𝒫_u, α)^⊤ ∈ ℝ^{|𝒫_u|×w_eff}
%    (c) 在线抽查点时条件性：rcond( (𝐔_cur(𝒫_u,:))^⊤ 𝐔_cur(𝒫_u,:) )
%    (d) aDEIM 更新（带遗忘因子）：[𝐔_cur, 𝐏_cur] = aDEIM(𝐔_cur, 𝐏_cur, 𝒫_u, 𝐅, gamma)
%    (e) 复数检测：若 𝐔_cur 含复数，记录失败点条件性并触发“整场重算”（见“鲁棒策略”）
%    (f) 写入张量：
%        · 𝐀_{tα} = 𝐔_cur(𝐏_cur,:)          （r×r）
%        · 𝐃_{tα}^⊤ = (𝐀_{tα}\𝐈_r)^⊤ = 𝐀_{tα}^{-⊤}
%        · D4(t,:,:,a)     = 𝐃_{tα}^⊤
%        · D4_inv(t,:,:,a) = (𝐃_{tα}^⊤)^{-1} = (𝐔_{tα}^⊤𝐔_{tα})^{-1}·𝐀_{tα}^⊤
%        · U4(t,:,:,a)     = 𝐔_cur
%        · U4inv(t,:,:,a)  = 𝐔_{tα}^+ = (𝐔_{tα}^⊤𝐔_{tα})^{-1}𝐔_{tα}^⊤
%        · field(a).P_all{t} = 𝐏_cur
%    (g) 在线抽查误差：
%        以当前 𝐔_cur, 𝐏_cur 与静态 𝐔_all(:,:,α), 𝐏₀(α) 分别做一次子采样重构，
%        记录相对误差 err_dyn/err_stat 以统计平均与提升比例。
%
% 鲁棒与自适应策略（窗口表缩放）
% -------------------------------------------------------------------------
% · 若任一场在任一时刻出现复数基底（非实 𝐔_cur），则本轮判定“失败”并整场重算：
%   依据已记录的 Gram 条件性 rcond（抽查/失败时刻）对“窗口表缩放因子” w_scale 调整：
%     - rcond 极差/过早失败：适度“扩大窗口”（w_scale ← w_scale * grow_fac）
%     - rcond 表现一般但非劣：可“缩短窗口”（w_scale ← max(0.2, w_scale * shrink_fac)）
%   然后使用新的 w_scale 从 t=1 重新计算全体场（最多重试 maxRetries 次）。
% · 注意：**不改变 ms**，仅缩放窗口表以改善数值稳定性。
%
% 数值与实现要点
% -------------------------------------------------------------------------
% 1) 计算 𝐃_{tα}^⊤ 建议使用 (A\I)^⊤ 而非 inv(A)^⊤，稳定性更好。
% 2) (𝐃_{tα}^⊤)^{-1} = (𝐔^⊤𝐔)^{-1}·𝐀^⊤ 可用 “G \ (A.')” 得到（避免显式求逆）。
% 3) 计算 𝐔_{tα}^+ 用 “G \ (Ucur.')”，其中 G = 𝐔^⊤𝐔 为对称正定（满列秩），效率/稳定性好。
% 4) 在线抽查次数 ≤ 10，集中在 1..⌊m/2⌋，以控制额外开销。
% 5) 并行策略：按场 α 使用 parfor；场内按时间 t 顺序递推，保证 aDEIM 依赖。
%
% 依赖
% -------------------------------------------------------------------------
%   [P0,~]      = QR_deim(𝐔)                      % 初始 DEIM 选点
%   [Unew,Pnew] = aDEIM(𝐔, 𝐏, 𝒫_u, 𝐅, gamma)      % 自适应更新（𝐅 ∈ ℝ^{|𝒫_u|×w_eff}）
%
% 失败处理
% -------------------------------------------------------------------------
%   若在最大重试次数内（窗口表缩放）仍出现复数基底，将抛出错误并报告最终 w_scale。
%
% 备注
% -------------------------------------------------------------------------
% · DEIM.init.P0 仅为“第 1 场”的初始选点（兼容旧接口）；实际各场初始选点请查看
%   DEIM.field(a).P_all{1}。
% · 若传入共享二维基底（n×r），函数将自动复制到各场，行为与旧版一致。

    % === 基础尺寸/参数检查 ===
    if nargin < 5 || isempty(gamma), gamma = 0.95; end
    [m,n,d] = size(X);

    % --- 规范/检查 U_all 的形状（支持 n×r 或 n×r×d） ---
    if ismatrix(U_all)
        [nU, r] = size(U_all);
        if nU ~= n
            error('输入非法：size(U_all,1) 必须等于 n（X 的第2维）。');
        end
        % 将二维基底复制到所有场，兼容旧用法
        U_all = repmat(U_all, 1, 1, d);   % n×r×d
    elseif ndims(U_all) == 3
        [nU, r, dU] = size(U_all);
        if nU ~= n || dU ~= d
            error('输入非法：U_all 应为 n×r×d，且与 X 的 n、d 一致。');
        end
    else
        error('输入非法：U_all 需为 n×r 或 n×r×d。');
    end

    if ~ismatrix(win) || size(win,2)~=2 || ~(isscalar(ms))
        error('输入非法：win 为 s×2；ms 为标量。');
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

    % === （兼容保留）初始 DEIM 选点：用第 1 个场的静态基底做示例 P0 ===
    [P0_first, ~] = QR_deim(U_all(:,:,1));   % r×1
    if numel(P0_first) ~= r, error('QR_deim(U(:,:,1)) 必须返回 r 个点。'); end
    P0_first = P0_first(:);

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
    D4      = zeros(m, r, r, d);
    % D4_inv  = zeros(m, r, r, d);
    U4      = zeros(m, n, r, d);
    U4inv   = zeros(m, r, n, d);   % 新增：存储每步动态基底的左伪逆 U^+（r×n）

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
        U_all_local = U_all;
        P0_first_local = P0_first; %#ok<NASGU>  % 兼容占位（保留）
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
            D4_a      = zeros(m, r, r);
            % D4inv_a   = zeros(m, r, r);
            U4_a      = zeros(m, n, r);
            U4inv_a   = zeros(m, r, n);

            Fout = field_template;

            % 每个场的初始静态基底与初始选点
            U0_local = U_all_local(:,:,a);          % n×r
            [P0_local, ~] = QR_deim(U0_local);      % r×1
            P0_local = P0_local(:);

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
                        Gc = US.' * US;             % r×r Gram（抽查）
                        rcond_at_checks(pos) = rcond(Gc);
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
                A  = Ucur(Pcur, :);               % r×r, A = P^T U
                G  = (Ucur.' * Ucur);             % r×r, Gram = U^T U（U 非正交时需计入）

                DT = (A \ eye(r)).' * G;          % r×r, D^T = (P^T U)^{-T} * (U^T U)
                D4_a(t,:,:)     = DT;
                % D4inv_a(t,:,:)  = G \ (A.');      % (U^T U)^{-1} * A^T，避免显式求逆

                U4_a(t,:,:)     = Ucur;           % n×r
                UplusT          = G \ (Ucur.');   % r×n, U^+ = (U^T U)^{-1} U^T（转置形态）
                U4inv_a(t,:,:)  = UplusT;

                Fout.P_all{t}   = Pcur;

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
            if ~isnan(rcond_at_fail), rc_all = [rc_all, rcond_at_fail]; end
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
            D4(:,:,:,a)      = D4_a;
            % D4_inv(:,:,:,a)  = D4inv_a;
            U4(:,:,:,a)      = U4_a;
            U4inv(:,:,:,a)   = U4inv_a;
            field_out(a)     = Fout;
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

    % （保持字段名不变）U0 现保存“基底张量”；P0 为第 1 个场的初始选点（兼容保留）
    DEIM.init   = struct('U0',U_all,'P0',P0_first);

    % 集中张量
    DEIM.D4     = D4;        % m×r×r×d
    % DEIM.D4_inv = D4_inv;    % m×r×r×d
    DEIM.U4     = U4;        % m×n×r×d
    DEIM.U4inv  = U4inv;     % m×r×n×d（左伪逆 U^+）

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
