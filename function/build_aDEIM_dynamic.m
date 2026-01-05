function DEIM = build_aDEIM_dynamic(X, U, w, ms)
% build_aDEIM_dynamic
% 自适应 DEIM（并行按场）：对 X(m×n×d) 执行 aDEIM，存储每个时间点的
% p_{tα}、D_{tα}^T（记作 DT_{tα}）、B_{tα}^T 以及时变空间模态 U_{tα}。
%
% 依赖：
%   [P0,~]      = QR_deim(U)
%   [Unew,Pnew] = aDEIM(U, P, Pu, F)
%
% 行为：
%   - 若某场出现复数 Ucur，警告并将 ms ← max(1, floor(0.9*ms)) 后对所有场整批重算；最多重试 10 次
%   - 在线近似检查：每个场仅检查 10 次（全场共用检查点，位于 [w, floor(m/2)]）
%   - 同时给出静态基底（U,P0）与动态基底（Ucur,Pcur）的重构误差均值及改进比例
%
% 输出结构 DEIM：
%   .params: m,n,d,r,w,ms_initial,ms_final,attempts
%   .init  : U0,P0
%   .field(a):
%       P_all{t}  : r×1
%       DT_all{t} : r×r（即 D_{tα}^T）
%       BT_all{t} : n×r（= I(:,P_{tα})*D_{tα}^T，稀疏）
%       U_all{t}  : n×r（时变基底）
%       check_idx : 长度≤10 的检查点索引
%       avg_rel_err_stat : 静态误差均值
%       avg_rel_err_dyn  : 动态误差均值
%       avg_improve      : (stat-dyn)/stat 的均值（比例）

    % --- 基础尺寸/参数 ---
    [m,n,d] = size(X);
    [nU,r]  = size(U);
    if nU~=n || ~(isscalar(w) && isscalar(ms))
        error('输入非法：size(U,1) 必须等于 n，w 与 ms 需为标量。');
    end
    if ~(w>=1 && w<=m && ms>=1)
        error('参数范围非法：需满足 1 ≤ w ≤ m 且 ms ≥ 1。');
    end

    % --- 初始 DEIM 选点（静态） ---
    [P0, ~] = QR_deim(U);         % r×1
    if numel(P0) ~= r, error('QR_deim(U) 返回长度必须等于 r。'); end
    P0 = P0(:);

    % --- 选择矩阵（用于 B^T = I(:,P)*D^T） ---
    S = speye(n);                  % 稀疏单位阵

    % --- 外层重试控制（复数 → 降低 ms 重算） ---
    maxRetries = 10;
    ms_try     = max(1, floor(ms));
    attempt    = 0;
    success_all_fields = false;

    % 结果模板
    % field_template = struct( ...
    %     'P_all',        {cell(1,m)}, ...
    %     'DT_all',       {cell(1,m)}, ...
    %     'BT_all',       {cell(1,m)}, ...
    %     'U_all',        {cell(1,m)}, ...
    %     'check_idx',    [], ...
    %     'avg_rel_err_dyn',  NaN, ...
    %     'avg_rel_err_stat', NaN, ...
    %     'avg_improve',      NaN ...
    % );

    % 结果模板
    field_template = struct( ...
        'P_all',        {cell(1,m)}, ...
        'DT_all',       {cell(1,m)}, ...
        'U_all',        {cell(1,m)}, ...
        'check_idx',    [], ...
        'avg_rel_err_dyn',  NaN, ...
        'avg_rel_err_stat', NaN, ...
        'avg_improve',      NaN ...
    );

    field_out = repmat(field_template,1,d);

    while ~success_all_fields && attempt < maxRetries
        attempt = attempt + 1;

        % 供 parfor 捕获的快照
        X_local  = X;      U0_local = U;      P0_local = P0;
        w_local  = w;      ms_local = ms_try; S_local = S;

        % 全场共用的 10 个检查点（位于 [w, floor(m/2)]）
        if m >= w_local
            t_lo = w_local;
            t_hi = max(w_local, floor(m/2));
            cand = t_lo:t_hi;
            K    = min(10, numel(cand));
            if K > 0
                rp = randperm(numel(cand), K);
                t_check_global = sort(cand(rp));
            else
                t_check_global = [];
            end
        else
            t_check_global = [];
        end

        complex_flag = false(1,d);

        % ========= 并行按场 =========
        parfor a = 1:d
            Fout = field_template;
            Ucur = U0_local;
            Pcur = P0_local;

            % 前 w-1 帧：沿用初始 (U,P)
            t_end0 = min(w_local-1, m);
            for t = 1:t_end0
                DT = (Ucur(Pcur, :) \ eye(r)).';  % r×r = D_{tα}^T 
                Fout.P_all{t}  = Pcur;
                Fout.DT_all{t} = DT;
                % BT = S_local(:, Pcur) * DT;       % n×r 稀疏
                % Fout.BT_all{t} = BT;
                Fout.U_all{t}  = Ucur;
            end

            % 自适应阶段
            errs_dyn   = [];   % 动态误差
            errs_stat  = [];   % 静态误差
            chk_idx    = [];   % 实际检查点索引

            for t = w_local:m
                % 扩展采样集
                Pu = unique([Pcur; randi(n, ms_local, 1)]);

                % 滑窗 F：|Pu|×w
                Fmat = X_local(t-w_local+1:t, Pu, a).';   % |Pu|×w

                % aDEIM 更新
                [Ucur, Pcur] = aDEIM(Ucur, Pcur, Pu, Fmat);
                Pcur = Pcur(:);

                % 复数检测
                if ~isreal(Ucur)
                    complex_flag(a) = true;
                    break;
                end

                % 保存 p、DT、BT、U
                DT = (Ucur(Pcur, :) \ eye(r)).';    % r×r
                Fout.P_all{t}  = Pcur;
                Fout.DT_all{t} = DT;
                % BT = S_local(:, Pcur) * DT;         % n×r
                % Fout.BT_all{t} = BT;
                Fout.U_all{t}  = Ucur;

                % 在线检查（仅 10 次）
                if ~isempty(t_check_global) && any(t == t_check_global)
                    truth = (X_local(t, :, a)).';          % n×1
                    denom = max(1, norm(truth));

                    % 动态基底重构
                    xr_dyn  = (X_local(t, Pcur, a)).';                   % r×1
                    rec_dyn = Ucur * (Ucur(Pcur, :) \ xr_dyn);           % n×1
                    err_dyn = norm(truth - rec_dyn) / denom;

                    % 静态基底重构（U0,P0）
                    xs_stat  = (X_local(t, P0_local, a)).';              % r×1
                    rec_stat = U0_local * (U0_local(P0_local, :) \ xs_stat);
                    err_stat = norm(truth - rec_stat) / denom;

                    errs_dyn(end+1)  = err_dyn;   %#ok<AGROW>
                    errs_stat(end+1) = err_stat;  %#ok<AGROW>
                    chk_idx(end+1)   = t;         %#ok<AGROW>
                end
            end

            % 统计均值与改进比例
            if ~isempty(errs_stat)
                Fout.avg_rel_err_stat = mean(errs_stat);
                Fout.avg_rel_err_dyn  = mean(errs_dyn);
                eps_guard = 1e-12;
                improve_vec = (errs_stat - errs_dyn) ./ max(errs_stat, eps_guard);
                Fout.avg_improve = mean(improve_vec);
            end
            Fout.check_idx = chk_idx;

            field_out(a) = Fout;
        end
        % ========= 结束并行 =========

        success_all_fields = ~any(complex_flag);

        % 失败则降低 ms 并重算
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

    % --- 组装输出 ---
    DEIM = struct();
    DEIM.params = struct('m',m,'n',n,'d',d,'r',r, ...
                         'w',w,'ms_initial',ms,'ms_final',ms_try, ...
                         'attempts',attempt);
    DEIM.init   = struct('U0',U,'P0',P0);
    DEIM.field  = field_out;

    % 打印每个场的检查统计
    for a = 1:d
        k = numel(DEIM.field(a).check_idx);
        fprintf('Field %d:\n', a);
        if k > 0
            fprintf('mean err (static)=%.3e\nmean err (dynamic)=%.3e\nmean improvement=%.2f%%\n', ...
                DEIM.field(a).avg_rel_err_stat, ...
                DEIM.field(a).avg_rel_err_dyn, ...
                100*DEIM.field(a).avg_improve);
        else
            fprintf('no online checks performed.\n');
        end
        fprintf('\n');
    end
end
