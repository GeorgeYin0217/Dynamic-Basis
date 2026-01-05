function [X_c, C_spd] = forcing_spd_sqrt(C)
% ROBUST_SPD_SQRT  为可能非正定/病态的对称矩阵构造“平方根”因子 X_c
% 使得  X_c * X_c' ≈ C_spd  且 C_spd 为对称正定的重构矩阵（尽力接近原 C）。
%
% 输入：
%   C      : n×n 矩阵（期望为对称正定，但可能数值上不满足）
%
% 输出：
%   X_c    : n×n，下三角“因子”或广义平方根，使得 X_c*X_c' 近似 C_spd
%   C_spd  : 经过修正/加扰后用于分解的对称正定矩阵（尽量接近 C）
%
% 求解流程：
%   1) 尝试直接 Cholesky；
%   2) 若失败，用特征分解裁剪负/过小特征值重构最近的 SPD，再 chol；
%   3) 若仍失败，对角线逐步加扰（jitter）再 chol；
%   4) 若都失败，最后用 SVD 得到平方根因子。

    % —— 基础尺寸与对称化 ——
    n = size(C,1);
    if size(C,2) ~= n
        error('C 必须为方阵');
    end
    C_sym = (C + C')/2;   % 保证对称性

    % —— 1) 直接 Cholesky ——
    disp('尝试直接 Cholesky 分解...');
    try
        X_c   = chol(C_sym, 'lower');
        C_spd = C_sym;
        disp('成功：使用直接 Cholesky 分解');
        return;
    catch
        disp('失败：直接 Cholesky 分解不可行');
    end

    % —— 2) 特征分解裁剪为 SPD 并再次 Cholesky ——
    disp('尝试特征分解裁剪负值并重构 SPD...');
    [V, D] = eig(C_sym);
    lambda = diag(D);

    % 打印最小的负特征值（如果有）
    neg_eigs = lambda(lambda < 0);
    if ~isempty(neg_eigs)
        fprintf('最小的负特征值: %.3e\n', min(neg_eigs));
    else
        disp('未检测到负特征值（可能存在接近零的特征值）');
    end

    lam_ref = max(abs(lambda));
    if lam_ref == 0
        lam_ref = 1;  % 避免全零矩阵导致除零
    end
    tol = 1e-12 * lam_ref;  % 容差

    lambda_clipped = max(lambda, tol);
    C_spd = V * diag(lambda_clipped) * V';

    try
        X_c   = chol((C_spd + C_spd')/2, 'lower');
        disp('成功：使用特征分解裁剪后的 Cholesky 分解');
        return;
    catch
        disp('失败：特征分解裁剪后的 Cholesky 仍不可行');
    end

    % —— 3) 对角线加扰（jitter）并再次 Cholesky ——
    disp('尝试对角线加扰 (jitter) 后的 Cholesky 分解...');
    jitter_base = max(tol, eps(lam_ref)); % jitter 基础值
    for k = 0:6
        jitter = (10^k) * jitter_base;
        C_jit  = C_spd + jitter * eye(n);
        try
            X_c   = chol((C_jit + C_jit')/2, 'lower');
            C_spd = C_jit;
            fprintf('成功：使用 jitter = %.3e 的 Cholesky 分解\n', jitter);
            return;
        catch
            fprintf('失败：jitter = %.3e 仍不可行\n', jitter);
        end
    end

    % —— 4) 最终兜底：SVD 平方根 ——
    disp('切换到 SVD 分解计算矩阵平方根...');
    C_sym2 = (C_spd + C_spd')/2;
    [U_s, S_s, ~] = svd(C_sym2);
    S_s(S_s < 0) = 0;
    X_c   = U_s * sqrt(S_s);
    C_spd = C_sym2;
    disp('成功：使用 SVD 计算矩阵平方根');
end
