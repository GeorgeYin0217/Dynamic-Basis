function r = estimate_multilinear_rank(X, tol, method)
% ESTIMATE_MULTILINEAR_RANK 估计三阶或多阶张量的多线性秩向量 r
% 用法：
%   r = estimate_multilinear_rank(X, tol, method)
%
% 输入：
%   X      : 数值数组或 Tensor Toolbox 的 tensor 对象
%   tol    : 容差（建议 1e-6 ~ 1e-3）
%            - 对 'svd'/'svds'/'rand'：能量容差，选最小 r 使
%              sum(s(1:r).^2)/||M||_F^2 >= 1 - tol
%            - 对 'rrqr'：相对幅值阈值（diag(R) > tol * max(diag(R))）
%   method : 'svd' | 'svds' | 'rand' | 'rrqr'（不区分大小写）
%
% 输出：
%   r      : 1×d 的多线性秩向量（d = ndims(X)）
%
% 说明：
%   - 'svd' 精度最高但最慢（完整奇异值分解）
%   - 'svds' 迭代抓前部奇异值，自适应增量，兼顾精度与效率
%   - 'rand' 随机化 SVD（Halko），矩阵-矩阵乘主导，适合大规模
%   - 'rrqr' 极快粗估，可能偏保守/不稳定（不走能量准则）

    if nargin < 2 || isempty(tol),    tol = 1e-6; end
    if nargin < 3 || isempty(method), method = 'svds'; end
    method = lower(string(method));

    % 转为 tensor 对象
    if isa(X, 'tensor')
        Xt = X;
    elseif isnumeric(X)
        Xt = tensor(X);
    else
        error('X 必须是数值数组或 Tensor Toolbox 的 tensor 对象。');
    end

    d = ndims(Xt);
    r = zeros(1, d);

    for mode = 1:d
        % 模式-mode 展开矩阵  M = X_(mode)
        M = double(tenmat(Xt, mode));
        [mR, mC] = size(M);
        rmax = min(mR, mC);

        % 零矩阵快速返回
        nf2 = norm(M, 'fro')^2;
        if nf2 == 0 || rmax == 0
            r(mode) = 0;
            continue;
        end

        switch method
            case "svd"
                % ---- 完整 SVD（最准确，最耗时）----
                s = svd(M, 'econ');                 % 降序
                r(mode) = rank_from_energy(s, nf2, tol);

            case "svds"
                % ---- 迭代/自适应前部奇异值 ----
                s = min(20, rmax);                  % 初始抓取数
                got = false;
                while true
                    try
                        [~, S, ~] = svds(M, s);     % 最大的 s 个奇异值
                        sval = diag(S);             % 降序
                    catch
                        % 极端情况下 svds 失败，回退到完整 svd
                        sval = svd(M, 'econ');
                    end
                    r_est = rank_from_energy(sval, nf2, tol);
                    if r_est < s || s == rmax || length(sval) == rmax
                        r(mode) = min(r_est, rmax);
                        got = true;
                        break;
                    else
                        s = min(rmax, max(s+10, 2*s));  % 扩大抓取数
                    end
                end
                if ~got, r(mode) = rmax; end

            case "rand"
                % ---- 随机化 SVD（Halko 范式）----
                ell = min(rmax, max(10, ceil(0.05*rmax)));  % 初始采样宽度
                q   = 1;                                    % 幂迭代次数（1~2 通常足够）
                step = max(10, ceil(0.05*rmax));

                while true
                    % 采样 + 幂迭代
                    Omega = randn(mC, ell);
                    Y = M * Omega;             % mR×ell
                    [Q, ~] = qr(Y, 0);
                    for it = 1:q
                        Y = (M') * Q;  [Q, ~] = qr(Y, 0);
                        Y = M * Q;     [Q, ~] = qr(Y, 0);
                    end
                    B = Q' * M;                % (<=ell) × mC
                    sb = svd(B, 'econ');       % 近似奇异值（降序）
                    r_est = rank_from_energy(sb, nf2, tol);

                    if r_est <= size(B,1) || ell == rmax
                        r(mode) = min(r_est, rmax);
                        break;
                    else
                        ell = min(rmax, ell + step);   % 增大采样宽度
                    end
                end

            case "rrqr"
                % ---- 列主元 QR（极快粗估；使用幅值阈值而非能量）----
                [~, R, ~] = qr(M, 0);
                diagR = abs(diag(R));
                if isempty(diagR)
                    r(mode) = 0;
                else
                    thr = tol * max(diagR);           % 相对幅值阈值
                    idx = find(diagR > thr, 1, 'last');
                    if isempty(idx), idx = 0; end
                    r(mode) = idx;
                end

            otherwise
                error('未知的方法：%s（可选：svd | svds | rand | rrqr）。', method);
        end

        % 防御性截断
        r(mode) = max(0, min(r(mode), rmax));
    end
end

% ====== 局部工具函数：按能量阈值选秩 ======
function rE = rank_from_energy(s, nf2, tol)
    % s: 降序奇异值向量；nf2: ||M||_F^2；tol: 能量容差
    cs = cumsum(s.^2);
    target = (1 - tol) * nf2;
    idx = find(cs >= target, 1, 'first');
    if isempty(idx)
        rE = numel(s);
    else
        rE = idx;
    end
end