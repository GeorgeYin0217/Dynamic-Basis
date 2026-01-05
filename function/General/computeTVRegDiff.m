function [dXTV, XTV, tTV] = computeTVRegDiff(X, k, tspan, options)
% computeTVRegDiff  使用全变分正则化对多维时间序列求导并去噪
%
% 输入：
%   X       — m×n 数据矩阵，m 为时间点数，n 为空间/状态分量数
%   k       — 边界裁剪点数，去除前后各 k 个点
%   tspan   — 长度为 m 的时间向量
%   options — 长度 2–8 的 cell 数组，对应 TVRegDiff 的参数：
%             {iter, alph, u0, scale, ep, dx, plotflag, diagflag}
%             其中 iter 和 alph 必须给出，其余可省略或置 [] 使用默认
%   options = { ...
%   iter,      ... % 1. 迭代次数：主循环的最大迭代步数，无默认值，需手动指定  
%   alph,      ... % 2. 正则化参数 α：控制全变分正则化强度，通常取 10^k 级数  
%   u0,        ... % 3. 迭代初始值：迭代求解的初始猜测，默认是朴素导数，可传入 []  
%   scale,     ... % 4. 缩放模式：'small' 或 'large'，'small' 边界表现更好，'large' 适合大规模数据  
%   ep,        ... % 5. 避免除零参数 ε：避免除零的小常数，默认 1e-6  
%   dx,        ... % 6. 网格步长 dx：差分算子使用的采样间距，默认取 1/数据长度，可传入时间步长 dt  
%   plotflag,  ... % 7. 绘图标志：是否每次迭代都绘制结果，1 为绘图，0 不绘图  
%   diagflag       % 8. 诊断标志：是否输出每次迭代的诊断信息，1 为输出，0 不输出  
%   };
% 输出：
%   dXTV    — (m–2k)×n 的 TVRegDiff 导数
%   XTV     — (m–2k)×n 的 从 dXTV 积分重构并对齐均值后的去噪数据
%   tTV     — 1×(m–2k) 的新时间向量

    % 校验输入
    [m, n] = size(X);
    assert(isvector(tspan) && length(tspan)==m, 'tspan 长度必须等于 X 的行数');
    assert(k>=0 && 2*k<m, 'k 太大，裁剪后无数据');
    assert(iscell(options) && numel(options)>=2, 'options 至少应包含 iter 和 alph');

    % 时间步长
    dt = tspan(2) - tspan(1);

    % 准备 TVRegDiff 参数列表（2~8 共 7 个位置）
    opts = options(:).';                     % 转为行 cell
    if numel(opts) < 8
        opts(end+1:8) = {[]};               % 不足处补 []
    end
    % 如果用户未指定 dx，则用 dt 代替 TVRegDiff 默认
    if isempty(opts{6})
        opts{6} = dt;
    end

    % 逐列调用 TVRegDiff
    % dX = zeros(m, n);
    for j = 1:n
        % 调用格式：TVRegDiff(data, iter, alph, u0, scale, ep, dx, plotflag, diagflag)
        dX(:, j) = TVRegDiff( X(:, j), ...
                              opts{1}, opts{2}, opts{3}, ...
                              opts{4}, opts{5}, opts{6}, ...
                              opts{7}, opts{8} );
    end

    % 从导数积分得到重构数据
    Xint = cumsum(dX, 1) * dt;

    % 对齐均值：在未裁剪区间内校正偏移
    idx = (k+1) : (m-k);
    for j = 1:n
        delta = mean(Xint(idx, j)) - mean(X(idx, j));
        Xint(:, j) = Xint(:, j) - delta;
    end

    % 裁剪并输出
    dXTV = dX(idx, :);
    XTV  = Xint(idx, :);
    tTV  = tspan(idx);
end
