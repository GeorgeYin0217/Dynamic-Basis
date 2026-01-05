function L = block_ldl_psdsqrt_L(C_block, opts)
%BLK_LDL_PSDSQRT_L  Block LDLᵀ + PSD 修正，返回“块下三角”因子 L（内存优化版，cell 形式）
%
%   L = BLK_LDL_PSDSQRT_L(C_block)
%   L = BLK_LDL_PSDSQRT_L(C_block, opts)
%
% 输入参数
%   C_block : p×p cell，仅提供对角块与下三角块 C_block{i,j}(i>=j)。整体需块级对称
%   opts    : 结构体，可选字段
%       .verbose           (1)     0=无打印；1=摘要+每步简要；2=更详细
%       .symmetrize_diag   (true)  对角块数值对称化 0.5*(A+A')
%       .fill_empty        (true)  为空的下三角块自动补零
%       .eps_rel           (1e-12) 相对阈值，用于正定化/求解正则
%       .eps_abs           ([])    绝对阈值，默认 ~ 1e-12 *（对角块范数和）
%       .regularize_solve  (true)  解 S_ik / D_kk 时对 D_kk 加微正则
%       .memory_efficient  (true)  启用内存优化模式
%       .clear_freq        (10)    每隔多少步清理一次内存
%
% 输出参数
%   L : p×p 的 cell（块下三角存储）。满足（在块意义下）：
%       - L{i,j} 为 n_i×n_j 的矩阵（仅当 i>=j 时非空/非零）
%       - L{i,j} = [] 当 i<j
%     用法提示：若需构造稠密 L，可后处理拼装；一般建议直接使用块形式做 L*L' 的块运算以节省内存。
%
% 内存优化改进：
%   1. 及时清理不再需要的Schur补块
%   2. 避免不必要的矩阵拷贝
%   3. 分阶段组装 L 的块（cell）
%   4. 定期触发垃圾回收（drawnow + pause）

% ---------- 0) 参数解析 ----------
if nargin < 2, opts = struct(); end
opts = i_parse_opts(opts);

tStart = tic;

% ---------- 1) 基本检查与尺寸读入 ----------
[p1, p2] = size(C_block);
assert(p1 == p2, 'C_block 必须是 p×p 方阵 cell。');
p = p1;

nblk = zeros(p,1);
for ii = 1:p
    Aii = C_block{ii,ii};
    assert(~isempty(Aii) && size(Aii,1) == size(Aii,2), ...
        '缺少或非法对角块 (%d,%d)。', ii, ii);
    if opts.symmetrize_diag
        % 【内存优化1】直接在原地修改，避免拷贝
        C_block{ii,ii} = 0.5*(Aii + Aii.');
        clear Aii; % 立即清理临时变量
    end
    nblk(ii) = size(C_block{ii,ii}, 1);
end

% 为空的下三角块补零并检查尺寸
T = class(C_block{1,1}); if isempty(T), T = 'double'; end
if opts.fill_empty
    for ii = 2:p
        for jj = 1:ii-1
            Bij = C_block{ii,jj};
            if isempty(Bij)
                C_block{ii,jj} = zeros(nblk(ii), nblk(jj), T);
            else
                assert(isequal(size(Bij), [nblk(ii), nblk(jj)]), ...
                    '块(%d,%d) 尺寸应为 %dx%d。', ii, jj, nblk(ii), nblk(jj));
            end
            clear Bij; % 清理临时变量
        end
    end
end

% 规模估计
scaleC = 0;
for ii = 1:p, scaleC = scaleC + norm(C_block{ii,ii}, 'fro'); end
if isempty(opts.eps_abs)
    epsAbs = max(1e-12 * max(scaleC, 1), 0);
else
    epsAbs = opts.eps_abs;
end

if opts.verbose >= 1
    nTotal = sum(nblk);
    fprintf('[blk-ldl-psdsqrt] p=%d, n=%d, 块尺寸=%s\n', p, nTotal, mat2str(nblk.'));
    fprintf('[blk-ldl-psdsqrt] eps_abs=%.3e, eps_rel=%.3e, regularize_solve=%d\n', ...
        epsAbs, opts.eps_rel, opts.regularize_solve);
    fprintf('[blk-ldl-psdsqrt] memory_efficient=%d, clear_freq=%d\n', ...
        opts.memory_efficient, opts.clear_freq);
end

% ---------- 2) 工作副本（仅维护下三角 Schur 补） ----------
S = C_block;                % S{i,j} 仅定义于 i>=j

% 【内存优化2】不预分配整个 Lb 矩阵，而是按需分配
if opts.memory_efficient
    Lb = cell(p,p);         % 稀疏分配（仅 i>=j）
    for ii = 1:p
        Lb{ii,ii} = cast(eye(nblk(ii)), T);
    end
else
    % 原始方式
    Lb = cell(p,p);
    for ii = 1:p
        for jj = 1:ii-1, Lb{ii,jj} = zeros(nblk(ii), nblk(jj), T); end
        Lb{ii,ii} = cast(eye(nblk(ii)), T);
    end
end

Db = cell(p,1);             % 对角块 D_kk

epsFloor = @(A) max(epsAbs, opts.eps_rel * max(1, norm(A,'fro')));

% ---------- 3) 主循环：块 LDLᵀ（无枢轴） ----------
nDiagFast   = 0;
nRegSolved  = 0;

for k = 1:p
    % 3.1 D_kk = S_kk（数值对称化以减漂移）
    Dkk = 0.5*(S{k,k} + S{k,k}.');
    Db{k} = Dkk;

    % 3.2 解 L_ik = S_ik / D_kk（i=k+1..p）
    isDiag = i_is_diagonal(Dkk);
    if isDiag
        nDiagFast = nDiagFast + 1;
        d    = diag(Dkk);
        thr  = epsFloor(Dkk);
        mask = (abs(d) < thr);
        if any(mask), d(mask) = sign(d(mask)) .* thr; end
        dRow = reshape(d, 1, []);

        for i = k+1:p
            Sik = S{i,k};
            if isempty(Sik)
                if opts.memory_efficient
                    % 不预分配零矩阵，保持为空
                    Lb{i,k} = [];
                else
                    Lb{i,k} = zeros(nblk(i), nblk(k), T);
                end
            else
                % 列除
                Lb{i,k} = bsxfun(@rdivide, Sik, dRow);
            end
        end
        clear d dRow mask; % 清理临时变量
    else
        if opts.regularize_solve
            thr   = epsFloor(Dkk);
            Dsolve = Dkk + thr * eye(nblk(k), T);
            nRegSolved = nRegSolved + 1;
        else
            Dsolve = Dkk;
        end

        for i = k+1:p
            Sik = S{i,k};
            if isempty(Sik)
                if opts.memory_efficient
                    Lb{i,k} = [];
                else
                    Lb{i,k} = zeros(nblk(i), nblk(k), T);
                end
            else
                Lb{i,k} = Sik / Dsolve;  % 右除
            end
        end
        clear Dsolve; % 清理临时变量
    end

    % 3.3 更新尾随 Schur 补：S_ij -= L_ik * D_kk * L_jk'
    if isDiag
        d = diag(Dkk).';
        for i = k+1:p
            Lik = Lb{i,k}; 
            if isempty(Lik) || ~any(Lik(:)), continue; end
            LikD = bsxfun(@times, Lik, d);   % 列缩放

            for j = k+1:i
                Ljk = Lb{j,k};
                if isempty(Ljk), continue; end

                if isempty(S{i,j})
                    S{i,j} = zeros(nblk(i), nblk(j), T);
                end
                S{i,j} = S{i,j} - LikD * Ljk.';
            end
            clear LikD; % 清理临时变量
        end
        clear d; % 清理临时变量
    else
        for i = k+1:p
            Lik = Lb{i,k}; 
            if isempty(Lik) || ~any(Lik(:)), continue; end

            for j = k+1:i
                Ljk = Lb{j,k};
                if isempty(Ljk), continue; end

                if isempty(S{i,j})
                    S{i,j} = zeros(nblk(i), nblk(j), T);
                end
                S{i,j} = S{i,j} - Lik * (Dkk * Ljk.');
            end
        end
    end

    % 【内存优化3】清理已用完的Schur补块
    if opts.memory_efficient
        % 清理第k列的S块（除了对角块，已保存到Db中）
        for i = k+1:p
            S{i,k} = []; % 不再需要
        end

        % 定期强制垃圾回收
        if mod(k, opts.clear_freq) == 0
            if opts.verbose >= 2
                fprintf('  [k=%d] 强制垃圾回收...\n', k);
            end
            drawnow; pause(0.01); % 新写法：强制刷新并释放内存
        end
    end

    % 3.4 诊断打印（每步）
    if opts.verbose >= 1
        eBefore = i_min_eig_est(Dkk);
        fprintf('  [k=%d] n_k=%d, isDiag=%d, min eig(Dkk)=%.3e\n', ...
            k, nblk(k), isDiag, eBefore);
    end
end

% 【内存优化4】清理Schur补矩阵S，不再需要
clear S;

% ---------- 4) 让 D_kk 变 PSD 并取块平方根 ----------
Ld = cell(p,1);
minBefore = +inf; minAfter = +inf; bumpedCnt = 0;

for k = 1:p
    Dkk = 0.5*(Db{k} + Db{k}.');        % 数值对称化
    eBefore = i_min_eig_est(Dkk);       % 仅诊断打印用
    minBefore = min(minBefore, eBefore);

    % 4.1 直接试 chol：若已是 SPD 就不需要 eig
    [R, pflag] = chol(Dkk, 'lower');
    if pflag == 0
        Ld{k} = R;
        if opts.verbose >= 2
            fprintf('  [k=%d] chol(Dkk) 成功，无需 eig。\n', k);
        end
        minAfter = min(minAfter, min(diag(R).^2));
        continue;
    end

    % 4.2 若 Dkk 是对角阵：仅做"对角裁剪"，避免 eig
    if i_is_diagonal(Dkk)
        thr = epsFloor(Dkk);
        d   = max(diag(Dkk), thr);
        Ld{k} = diag(sqrt(d));
        if opts.verbose >= 2
            fprintf('  [k=%d] diag-clip：仅裁剪对角并开方。\n', k);
        end
        minAfter = min(minAfter, min(d));
        continue;
    end

    % 4.3 一般情形：用 eig 做最近 SPD 投影，再 chol
    [V, Lmb] = eig(Dkk);
    lam      = real(diag(Lmb));
    thr      = epsFloor(Dkk);
    lamPos   = max(lam, thr);
    Dpos     = V * diag(lamPos) * V';
    Dpos     = 0.5*(Dpos + Dpos');      % 数值对称化

    try
        Ld{k} = chol(Dpos, 'lower');
    catch
        bump  = max(1e-12, 1e-12*norm(Dpos,'fro'));
        Ld{k} = chol(Dpos + bump*eye(size(Dpos), 'like', Dpos), 'lower');
        bumpedCnt = bumpedCnt + 1;
    end

    if opts.verbose >= 2
        fprintf('  [k=%d] eig-project：minEig %.3e → %.3e（thr=%.3e）\n', ...
            k, eBefore, min(lamPos), thr);
    end
    minAfter = min(minAfter, min(lamPos));

    % 清理临时变量
    clear V Lmb lam lamPos Dpos;
end

% 【内存优化5】清理Db，不再需要
clear Db;

% ---------- 5) 组装“块下三角” L（cell 形式，避免分配巨大稠密矩阵） ----------
if opts.verbose >= 1
    fprintf('[blk-ldl-psdsqrt] 以块(cell)形式组装 L（仅下三角）...\n');
end

% 预分配 p×p 的 cell，并显式置空上三角
L = cell(p,p);
for i = 1:p
    for j = i+1:p
        L{i,j} = []; % 上三角为空
    end
end

% 填充下三角块：L{i,k} = Lb{i,k} * Ld{k}；对角块 L{k,k} = Ld{k}
for k = 1:p
    % 对角块
    L{k,k} = Ld{k};

    % 非对角下三角块
    for i = k+1:p
        Lik_factor = Lb{i,k};
        if ~isempty(Lik_factor)
            L{i,k} = Lik_factor * Ld{k};
        else
            % 若未分配且需要保持结构一致，可置为零块；此处保持 [] 更省内存
            L{i,k} = [];
        end

        % 清理已使用的块，释放内存
        if opts.memory_efficient
            Lb{i,k} = [];
        end
    end

    % 清理当前对角块
    if opts.memory_efficient
        Ld{k} = [];
        Lb{k,k} = [];

        % 定期垃圾回收
        if mod(k, opts.clear_freq) == 0
            if opts.verbose >= 2
                fprintf('  组装进度: %d/%d, 强制垃圾回收...\n', k, p);
            end
            drawnow; pause(0.01);
        end
    end
end

% 最终清理
clear Lb Ld;

% ---------- 6) 摘要打印 ----------
if opts.verbose >= 1
    fprintf('[blk-ldl-psdsqrt] diag-fast=%d/%d, reg-solve=%d step(s), chol-bumped=%d\n', ...
        nDiagFast, p, nRegSolved, bumpedCnt);
    fprintf('[blk-ldl-psdsqrt] minEig(Dkk): before=%.3e, after=%.3e\n', minBefore, minAfter);
    fprintf('[blk-ldl-psdsqrt] done in %.3f s\n', toc(tStart));
end
end

% ========================= 辅助函数 =========================

function opts = i_parse_opts(opts)
%I_PARSE_OPTS  解析并填充缺省选项
def.verbose           = 1;
def.symmetrize_diag   = true;
def.fill_empty        = true;
def.eps_rel           = 1e-12;
def.eps_abs           = [];
def.regularize_solve  = true;
def.memory_efficient  = true;   % 新增：默认启用内存优化
def.clear_freq        = 10;     % 新增：每10步清理一次内存

f = fieldnames(def);
for k = 1:numel(f)
    name = f{k};
    if ~isfield(opts, name) || isempty(opts.(name))
        opts.(name) = def.(name);
    end
end
end

function tf = i_is_diagonal(A)
%I_IS_DIAGONAL  严格判断是否为对角矩阵（数值一致性）
tf = isequal(size(A,1), size(A,2)) && nnz(A - diag(diag(A))) == 0;
end

function m = i_min_eig_est(A)
%I_MIN_EIG_EST  最小本征值估计（小规模直接 eig；大规模可替换为更快估计）
A = 0.5*(A + A');
e = eig(A);
m = min(real(e));
end