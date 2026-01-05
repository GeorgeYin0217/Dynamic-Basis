function phiDelta = construct_shift_modes(Xs_w, Xt_mean, V)
% compute_shift_mode  基于稳态解与瞬态均值，为每个场维度构造 shift-mode（欧氏正交于给定 POD 子空间）
%
% 输入：
%   Xs_w    : m×n×d  稳态解（若为常量，时间维 m 上各帧相同；若仅一帧也可 m=1）
%   Xt_mean : 1×n×d 或 n×d 或 m×n×d  瞬态解的时间均值（或包含时间维的原始数据，函数内部会取时间均值）
%   V       : n×r×d 或 n×r           POD 基底；若为 n×r，表示所有场维共用同一组基
%
% 说明：
% - 你已在预处理阶段完成加权，故此处全部使用欧氏内积（V 在欧氏意义下列正交）。
% - 对每个场维度 k，shift-mode 构造为：
%       sa = u0(:,k) - us(:,k)
%       sb = sa - Vk*(Vk.'*sa)      % 从 POD 子空间剔除
%       phiDelta(:,k) = sb / ||sb|| % 方向对齐到与 sa 夹角≤90°
% - 若 sb 退化（数值上接近 0），则从 Vk 的正交补中取一列与 sa 最接近的向量作为方向。
%
% 输出：
%   phiDelta : n×d  每个场维度的一条单位范数 shift 模态

    %% --- 尺寸解析 ---
    [~, n, d] = size(Xs_w);

    % 处理 Xt_mean 到 u0 : n×d
    if ndims(Xt_mean) == 3
        sz = size(Xt_mean);
        if isequal(sz, [1, n, d])
            u0 = squeeze(Xt_mean(1, :, :));     % 1×n×d -> n×d
        elseif sz(2) == n && sz(3) == d
            % m×n×d -> 沿时间做均值
            u0 = squeeze(mean(Xt_mean, 1));     % n×d
        else
            error('Xt_mean 的尺寸应为 1×n×d 或 m×n×d（给定 n=%d, d=%d）。', n, d);
        end
    elseif ismatrix(Xt_mean)
        if all(size(Xt_mean) == [n, d])
            u0 = Xt_mean;                        % n×d
        elseif all(size(Xt_mean) == [d, n])
            u0 = Xt_mean.';                      % 转置到 n×d
        else
            error('Xt_mean 的二维尺寸应为 n×d 或 d×n（给定 n=%d, d=%d）。', n, d);
        end
    else
        error('Xt_mean 的维度不支持。');
    end

    % 稳态 us : n×d （若 Xs_w 在时间上常量，取均值等价于自身）
    us = squeeze(mean(Xs_w, 1));                 % n×d

    % 处理 V 到 Vrep : n×r×d
    if ismatrix(V)
        [nV, r] = size(V);
        if nV ~= n
            error('V 的行数（%d）需等于空间维 n（%d）。', nV, n);
        end
        Vrep = repmat(reshape(V, [n, r, 1]), 1, 1, d);  % 为每个场维复用同一基
    elseif ndims(V) == 3
        [nV, r, dV] = size(V);
        if nV ~= n || dV ~= d
            error('V 的尺寸应为 n×r×d，给定 V:(%d,%d,%d) 与 n=%d, d=%d 不一致。', nV, r, dV, n, d);
        end
        Vrep = V;
    else
        error('V 的维度不支持。');
    end

    %% --- 主循环：逐个场维构造 shift 模态 ---
    phiDelta = zeros(n, d);
    tol = 1e-10 * sqrt(n);   % 数值阈值，用于判断 sb 退化

    for k = 1:d
        Vk = Vrep(:, :, k);          % n×r（可能 r=0）
        sa = u0(:, k) - us(:, k);    % n×1

        if isempty(Vk)
            % 无 POD 子空间时，直接取 sa 的归一化方向
            sb = sa;
        else
            % 从 POD 子空间剔除（欧氏内积下的正交投影）
            sb = sa - Vk * (Vk.' * sa);
        end

        nb = norm(sb);
        if nb < tol
            % 退化处理：取 Vk 的正交补中与 sa 最接近的一列
            if ~isempty(Vk) && size(Vk,2) < n
                Z = null(Vk.', 'r');         % n×(n-r)
                if isempty(Z)
                    error('null(Vk.'') 为空，但 Vk 并未满秩覆盖 R^n（k=%d）。', k);
                end
                coeff = Z.' * sa;
                [~, idx] = max(abs(coeff));
                sb = Z(:, idx);
                nb = norm(sb);
            elseif norm(sa) > 0
                % 若 Vk 已充满 R^n 或 Vk 为空但 sb≈0，则回退到 sa 方向（将失去正交性）
                sb = sa;
                nb = norm(sb);
                if nb < eps
                    error('场维 k=%d 上 sa≈0 且无法从正交补获得方向。', k);
                end
            else
                error('场维 k=%d 上 sa 与其投影抵消且无可用替代方向。', k);
            end
        end

        % 方向对齐：使与 sa 的夹角不超过 90°
        if sb.' * sa < 0
            sb = -sb;
        end

        % 归一化
        phiDelta(:, k) = sb / nb;
    end
end
