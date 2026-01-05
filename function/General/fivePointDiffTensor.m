function dA = fivePointDiffTensor(A, dt)
% fivePointDiffTensor  五点中心差分（沿第1维/时间维）对三维张量求导
%
% 用法：
%   dA = fivePointDiffTensor(A, dt)
%
% 输入：
%   A   : m×r2×r3 的张量（数值数组或 Tensor Toolbox 的 tensor 对象）
%   dt  : 标量时间步长
%
% 输出：
%   dA  : 与 A 同尺寸的张量导数（沿第1维差分）
%
% 说明：
%   - 使用五点中心差分（五点模板，四阶精度），默认“周期边界条件”。
%   - 若工作区已有列向量版的 fivePointDiff(X, dt)（对每列沿第1维做五点差分），
%     本函数将优先调用它；若不存在则使用向量化 circshift 作为后备实现。
%   - 要求 m ≥ 5。
%
% 示例：
%   dA = fivePointDiffTensor(A_ind, 0.01);

    % ---- 参数与类型检查 ----
    if isa(A, 'tensor')
        A = double(A);  % Tensor Toolbox 对象转为数值数组
    end
    validateattributes(A, {'double','single'}, {'nonempty','ndims',3}, mfilename, 'A', 1);
    validateattributes(dt, {'double','single'}, {'scalar','real','finite','nonzero'}, mfilename, 'dt', 2);

    [m, r2, r3] = size(A);
    if m < 5
        error('fivePointDiffTensor:TimeLengthTooShort', ...
              '时间维长度 m=%d < 5，无法使用五点中心差分。', m);
    end

    % ---- 将所有 (r2×r3) 条时间序列拼成列，统一差分 ----
    A_flat = reshape(A, m, r2*r3);   % m × (r2*r3)

    % ---- 优先调用用户已有的 fivePointDiff；失败则使用后备实现 ----
    try
        % 要求 fivePointDiff 对每一列沿第1维做五点中心差分
        dA_flat = fivePointDiff(A_flat, dt);   % m × (r2*r3)
    catch
        % 后备实现：周期边界 + 五点中心差分（向量化，无循环）
        % 公式：(-f_{i+2} + 8 f_{i+1} - 8 f_{i-1} + f_{i-2}) / (12*dt)
        dA_flat = ( -circshift(A_flat, -2, 1) ...
                    +8*circshift(A_flat, -1, 1) ...
                    -8*circshift(A_flat,  1, 1) ...
                    +  circshift(A_flat,  2, 1) ) / (12*dt);
    end

    % ---- 折回三维张量 ----
    dA = reshape(dA_flat, m, r2, r3);
end
