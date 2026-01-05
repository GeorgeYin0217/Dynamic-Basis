function L_cell = block_chol(C_block, opts)
% BLKCHOL_LOWER_CELL 分块 Cholesky 分解，返回**块下三角 cell**矩阵 L_cell（内存优化版）
% L_cell = block_chol(C_block, opts)
%
% 输入:
%   C_block : p×p cell，仅提供对角块和下三角块 (i>=j)，上三角可留空。
%             要求整体矩阵 C 对称（A_ji = A_ij'），对角块 A_ii 为方阵。各块尺寸可不等。
%   opts    : 可选结构体
%     .jitter           (0)      初始对角线平移幅度，默认 0
%     .jitter_step      (10)     失败时每次放大倍数，默认 10
%     .max_tries        (5)      单个对角块最多重试次数，默认 5
%     .memory_efficient (true)   启用内存优化模式
%     .clear_freq       (10)     每隔多少步清理一次内存
%     .verbose          (0)      打印级别：0=静默，1=基本信息，2=详细
%
% 输出:
%   L_cell : p×p 的 cell，仅**下三角（含对角）**非空。满足（块意义下） C ≈ L*L'，
%            其中 L 的块表示即为 L_cell；上三角 L_cell{i,j} (i<j) 为空 [] 以节省内存。
%
% 说明：与原版相比，仅把“稠密 L 的组装与存储”改为“cell 下三角存储”，并将 pack
%       替换为 drawnow; pause(0.01)；其余数值流程保持不变。

% ---------- 参数解析 ----------
if nargin < 2, opts = struct(); end
opts = i_parse_opts(opts);

tStart = tic;

% ---------- 基本检查 ----------
[p1,p2] = size(C_block);
assert(p1==p2, 'C_block 必须是方阵 cell。');
p = p1;

% 读取各块尺寸（对角块）
nblk = zeros(p,1);
for i = 1:p
    Ai = C_block{i,i};
    assert(~isempty(Ai), '缺少对角块 (%d,%d)。', i, i);
    assert(size(Ai,1)==size(Ai,2), '对角块 (%d,%d) 不是方阵。', i, i);
    nblk(i) = size(Ai,1);
    clear Ai; % 【内存优化1】立即清理临时变量
end

% 填空的下三角块为零块，并检查尺寸
T = class(C_block{1,1}); if isempty(T), T = 'double'; end
for i = 2:p
    for j = 1:i-1
        Bij = C_block{i,j};
        if isempty(Bij)
            if opts.memory_efficient
                % 【内存优化2】延迟分配，仅在需要时创建
                C_block{i,j} = [];
            else
                C_block{i,j} = zeros(nblk(i), nblk(j), T);
            end
        else
            assert(isequal(size(Bij),[nblk(i),nblk(j)]), ...
                '块(%d,%d) 尺寸应为 %dx%d。', i, j, nblk(i), nblk(j));
        end
        clear Bij;
    end
end

% === 保留原有 offs/idx 的构造（虽不再用于稠密装配，但不影响其余逻辑一致性）===
offs = zeros(p+1,1);
for i = 1:p
    offs(i+1) = offs(i) + nblk(i);
end
n = offs(end);
idx = @(b) (offs(b)+1):offs(b+1);

if opts.verbose >= 1
    fprintf('[block-chol] p=%d blocks, total n=%d, block sizes=%s\n', ...
        p, n, mat2str(nblk.'));
    fprintf('[block-chol] memory_efficient=%d, clear_freq=%d\n', ...
        opts.memory_efficient, opts.clear_freq);
end

% ====== 与原实现不同：不再预分配稠密 L，而是预分配块下三角 cell ======
L_cell = cell(p,p);
for i = 1:p
    for j = i+1:p
        L_cell{i,j} = []; % 上三角显式置空
    end
end

% 工作副本 S（仅下三角）
S = C_block;

% 【内存优化4】预计算索引以避免重复计算（此处仅保留结构一致性）
block_indices = cell(p,1);
for k = 1:p
    block_indices{k} = idx(k);
end

% ---------- 主循环：分块Cholesky ----------
total_jitter_used = 0;
jitter_blocks = [];

for k = 1:p
    if opts.verbose >= 2
        fprintf('  [k=%d/%d] 处理块 %dx%d\n', k, p, nblk(k), nblk(k));
    end
    
    % 1) 分解 S_kk，必要时加 jitter
    Skk = S{k,k};
    delta = opts.jitter; 
    tries = 0;
    
    while true
        try
            if delta > 0
                Lkk = chol(Skk + delta*eye(nblk(k),T), 'lower');
            else
                Lkk = chol(Skk, 'lower');
            end
            break;
        catch
            tries = tries + 1;
            if tries > opts.max_tries
                error('块(%d,%d) Cholesky失败(含jitter)。', k, k);
            end
            if delta == 0
                delta = max(1e-12, 1e-12*norm(Skk,'fro'));
            else
                delta = delta * opts.jitter_step;
            end
            
            if opts.verbose >= 2
                fprintf('    重试 %d: jitter=%.3e\n', tries, delta);
            end
        end
    end
    
    % 记录jitter使用情况
    if delta > 0
        S{k,k} = Skk + delta*eye(nblk(k),T);
        total_jitter_used = total_jitter_used + delta;
        jitter_blocks = [jitter_blocks, k]; %#ok<AGROW>
    end
    
    % 2) 写入 L_cell 的对角块
    L_cell{k,k} = Lkk;
    
    % 【内存优化5】临时存储当前列的块，避免重复提取
    current_col_blocks = cell(p-k,1);
    
    % 3) 解当前列下方块
    for i = k+1:p
        Sik = S{i,k};
        
        % 【内存优化6】处理延迟分配的空块
        if isempty(Sik)
            Lik = []; % 为空等价于零块，后续更新会被跳过
        else
            % Solve Lik * Lkk' = Sik  => Lik = Sik / Lkk'
            Lik = Sik / (Lkk.');
        end
        
        % 写入下三角块
        L_cell{i,k} = Lik;
        
        % 存储以供后续Schur补更新使用
        current_col_blocks{i-k} = Lik;
    end
    
    % 4) 更新 Schur 补（仅下三角）
    for i = k+1:p
        Lik = current_col_blocks{i-k};
        if isempty(Lik) || ~any(Lik(:)), continue; end % 跳过零块/空块
        
        for j = k+1:i
            Ljk = current_col_blocks{j-k};
            if isempty(Ljk), continue; end % 跳过零块/空块
            
            % 【内存优化7】延迟分配Schur补块
            if isempty(S{i,j})
                S{i,j} = zeros(nblk(i), nblk(j), T);
            end
            S{i,j} = S{i,j} - Lik * (Ljk.');
        end
    end
    
    % 【内存优化8】清理已用完的数据
    if opts.memory_efficient
        % 清理第k列的S块（已经用完）
        for i = k+1:p
            S{i,k} = []; % 释放内存
        end
        S{k,k} = []; % 对角块也用完了
        
        % 定期“垃圾回收”（修复 pack → drawnow; pause）
        if mod(k, opts.clear_freq) == 0
            if opts.verbose >= 2
                fprintf('    [k=%d] 强制垃圾回收...\n', k);
            end
            drawnow; pause(0.01); % 新写法：强制刷新并给调度器时间
        end
    end
    
    % 清理临时变量
    clear Skk Lkk current_col_blocks Lik;
end

% 【内存优化9】最终清理
clear S block_indices;

% ---------- 结果统计 ----------
if opts.verbose >= 1
    fprintf('[block-chol] 完成分解（cell 下三角形式），总耗时 %.3f 秒\n', toc(tStart));
    if total_jitter_used > 0
        fprintf('[block-chol] 使用了 jitter：总量=%.3e，涉及块=%s\n', ...
            total_jitter_used, mat2str(jitter_blocks));
    end
    fprintf('[block-chol] L_cell: %dx%d cell，下三角非空，上三角为空 []\n', p, p);
end

end

% ========================= 辅助函数 =========================

function opts = i_parse_opts(opts)
%I_PARSE_OPTS 解析并填充默认选项

defaults.jitter           = 0;
defaults.jitter_step      = 10;
defaults.max_tries        = 5;
defaults.memory_efficient = true;   % 默认启用内存优化
defaults.clear_freq       = 10;     % 每10步清理一次内存
defaults.verbose          = 0;      % 默认静默模式

field_names = fieldnames(defaults);
for i = 1:numel(field_names)
    name = field_names{i};
    if ~isfield(opts, name) || isempty(opts.(name))
        opts.(name) = defaults.(name);
    end
end
end
