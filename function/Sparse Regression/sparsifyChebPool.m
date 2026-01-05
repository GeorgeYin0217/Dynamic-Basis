function Xi = sparsifyChebPool(phi, dX, lambda, maxIter)
% sparsifyChebPool  基于顺序阈值最小二乘（STLS）的稀疏回归
% -----------------------------------------------------------------------------
% 输入
%   phi     : (m x P)  设计矩阵（例如 chebpool.Phi）
%   dX      : (m x r)  目标矩阵（各状态分量的导数；例如 chebpool.targets）
%   lambda  : 标量阈值（稀疏强度），越大越稀疏
%   maxIter : （可选）迭代次数，默认 10
%
% 输出
%   Xi      : (P x r)  稀疏系数矩阵（与 phi 的列一一对应；每列对应一个状态分量）
%
% 说明
%   - 算法流程与 Brunton 等的 STLS 示例一致：先最小二乘初始化，再反复阈值与子集重拟合。
%   - 若 phi 来自“加权列标准化”库（如 chebpool.Phi），则 Xi 对应的是“标准化坐标”的系数。
%     原切比雪夫库的系数可由 c = diag(D) * Xi 映回（D 为列缩放因子，见 chebpool.D）。
% -----------------------------------------------------------------------------

    if nargin < 4 || isempty(maxIter)
        maxIter = 10;
    end

    % 尺寸
    [m, P] = size(phi);
    [m2, r] = size(dX);
    if m2 ~= m
        error('行数不一致：size(phi,1)=%d, size(dX,1)=%d', m, m2);
    end

    % 1) 初始解：最小二乘
    Xi = phi \ dX;   % (P x r)

    % 2) 迭代阈值 + 子集重拟合
    for k = 1:maxIter
        % （a）阈值：小系数置零
        smallinds = abs(Xi) < lambda;   % (P x r) 逻辑矩阵
        Xi(smallinds) = 0;

        % （b）针对每个输出分量，在已选子集上重拟合
        for j = 1:r
            keep = ~smallinds(:, j);    % 当前分量的“保留”字典列
            if any(keep)
                % 子问题：phi(:, keep) \ dX(:, j)
                Xi_sub = phi(:, keep) \ dX(:, j);
                Xi(keep, j) = Xi_sub;
            else
                % 若本轮阈值得过头，全部置零（保持稳定）
                Xi(:, j) = 0;
            end
        end
    end
end
