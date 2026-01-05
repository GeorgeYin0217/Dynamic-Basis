function [A, info] = compute_Amix_tensor_aDEIM(Xt_w, C4, method, useParallel)
% compute_Amix_tensor_aDEIM
% -------------------------------------------------------------------------
% 计算 A(t,:,alpha) = Xt_w(t,:,alpha) * C4(t,:,:,alpha)，输出 A 为 m×r×d
%
% 兼容 d=1 的输入：
%   - Xt_w 若为 m×n（二维），将自动升维为 m×n×1
%   - C4   若为 m×n×r（三维），将自动升维为 m×n×r×1
%
% 输入
%   Xt_w        : m×n×d（或 m×n）张量
%   C4          : m×n×r×d（或 m×n×r）张量，C4(t,:,:,alpha) = B_{tα}^T（n×r）
%   method      : 'cpu-sum' | 'cpu-page' | 'cpu-parfor' | 'gpu-sum' | 'gpu-page'（默认）
%   useParallel : 仅对 'cpu-parfor' 有效，默认 true
%
% 输出
%   A     : m×r×d（即使 d=1 也保留第三维）
%   info  : 计时与方法信息

    if nargin < 3 || isempty(method),      method      = 'gpu-page'; end
    if nargin < 4 || isempty(useParallel), useParallel = true;        end

    % -------- 统一升维：确保 Xt_w 为 m×n×d，C4 为 m×n×r×d --------
    % （即使 d=1 也保留“场维”）
    szX = size(Xt_w);
    if numel(szX) < 3, szX(end+1:3) = 1; end         % m×n -> m×n×1
    Xt_w = reshape(Xt_w, szX(1), szX(2), szX(3));    % m×n×d

    szC = size(C4);
    if numel(szC) < 4, szC(end+1:4) = 1; end         % m×n×r -> m×n×r×1
    C4   = reshape(C4, szC(1), szC(2), szC(3), szC(4)); % m×n×r×d

    % -------- 尺寸读取与一致性检查（不再用 ndims 严格卡死）--------
    m = szX(1); n = szX(2); d = szX(3);
    if szC(1) ~= m || szC(2) ~= n || szC(4) ~= d
        error('尺寸不匹配：Xt_w=[%d,%d,%d], C4=[%d,%d,%d,%d]（需满足 [m,n,*,d] 对齐）', ...
              m, n, d, szC(1), szC(2), szC(3), szC(4));
    end
    r = szC(3);

    % -------- 方法名规范化 --------
    method = lower(strtrim(method));
    switch method
        case 'gpub', method = 'gpu-page';
        case 'gpua', method = 'gpu-sum';
    end

    % -------- GPU 可用性 --------
    hasGPU = false;
    if exist('gpuDevice','file')==2
        try hasGPU = parallel.gpu.GPUDevice.isAvailable; catch, hasGPU=false; end
    end
    if startsWith(method,'gpu') && ~hasGPU
        warning('未检测到可用 GPU，方法 "%s" 自动回退到 "cpu-page"。', method);
        method = 'cpu-page';
    end

    % -------- 计时 --------
    tStart = tic;

    switch method
        %=========================== CPU: 隐式扩展 + 求和 ===========================
        case 'cpu-sum'
            % (m×n×1×d) .* (m×n×r×d) -> sum_2 -> m×1×r×d -> permute/reshape -> m×r×d
            tmp = sum( reshape(Xt_w, [m, n, 1, d]) .* C4 , 2 ); % m×1×r×d
            A   = permute(tmp, [1, 3, 4, 2]);                   % m×r×d×1
            A   = reshape(A, [m, r, d]);                        % m×r×d

        %=========================== CPU: pagemtimes 合并页 ==========================
        case 'cpu-page'
            % 合并 (t,alpha) 为页： (1×n) × (n×r)
            Bt_pages = reshape(permute(C4,  [2, 3, 1, 4]), [n, r, m*d]); % n×r×P
            X_pages  = reshape(permute(Xt_w,[2, 1, 3]),   [1, n, m*d]); % 1×n×P
            A_pages  = pagemtimes(X_pages, Bt_pages);                    % 1×r×P
            A4       = reshape(A_pages, [1, r, m, d]);                   % 1×r×m×d
            A        = permute(A4, [3, 2, 4, 1]);                        % m×r×d×1
            A        = reshape(A, [m, r, d]);                            % m×r×d

        %=========================== CPU: parfor / for ==============================
        case 'cpu-parfor'
            A = zeros(m, r, d, 'like', Xt_w);

            % 尝试启动并行池
            if useParallel && exist('gcp','file')==2
                pool = gcp('nocreate');
                if isempty(pool)
                    try parpool('threads'); catch, try parpool('local'); catch, useParallel=false; end, end
                end
            else
                useParallel = false;
            end

            if useParallel
                parfor t = 1:m
                    At = zeros(r, d, 'like', Xt_w);
                    for a = 1:d
                        % 1×n · (n×r) -> 1×r；避免 squeeze，用 reshape 保形状
                        Bt = reshape(C4(t,:,:,a), [n, r]);
                        At(:, a) = Xt_w(t,:,a) * Bt;
                    end
                    A(t,:,:) = reshape(At, [1, r, d]);
                end
            else
                for t = 1:m
                    for a = 1:d
                        Bt = reshape(C4(t,:,:,a), [n, r]);
                        A(t,:,a) = Xt_w(t,:,a) * Bt;
                    end
                end
            end

        %=========================== GPU: 隐式扩展 + 求和 ===========================
        case 'gpu-sum'
            gXt = gpuArray(Xt_w);
            gC4 = gpuArray(C4);
            gtmp = sum( reshape(gXt, [m, n, 1, d]) .* gC4 , 2 ); % m×1×r×d
            gA   = permute(gtmp, [1, 3, 4, 2]);                  % m×r×d×1
            A    = reshape(gather(gA), [m, r, d]);               % m×r×d

        %=========================== GPU: pagemtimes 合并页（默认） =================
        case 'gpu-page'
            gXt       = gpuArray(Xt_w);
            gC4       = gpuArray(C4);
            gBt_pages = reshape(permute(gC4, [2, 3, 1, 4]), [n, r, m*d]); % n×r×P
            gX_pages  = reshape(permute(gXt,  [2, 1, 3]),   [1, n, m*d]); % 1×n×P
            gA_pages  = pagemtimes(gX_pages, gBt_pages);                   % 1×r×P
            gA4       = reshape(gA_pages, [1, r, m, d]);                   % 1×r×m×d
            gA        = permute(gA4, [3, 2, 4, 1]);                        % m×r×d×1
            A         = reshape(gather(gA), [m, r, d]);                    % m×r×d

        otherwise
            error('未知的方法名 "%s"。可选：cpu-sum | cpu-page | cpu-parfor | gpu-sum | gpu-page', method);
    end

    tElapsed = toc(tStart);

    if nargout >= 2
        info = struct('method',method,'m',m,'n',n,'r',r,'d',d,'hasGPU',hasGPU,'seconds',tElapsed);
    end
end
