function w_win = computeWindowWeights_POD(m, winType, varargin)
%COMPUTEWINDOWWEIGHTS 生成长度为 m 的窗权重向量
%   w_win = computeWindowWeights(m, winType)
%   w_win = computeWindowWeights(m, winType, param)
%
%   输入:
%     m       - 窗口长度
%     winType - 窗口类型: 'rect', 'hamming', 'hann', 'blackman',
%               'bartlett', 'kaiser', 'gaussian'
%     param   - 对于 'kaiser' 和 'gaussian' 的参数(beta 或 alpha)
%   输出:
%     w_win   - m×1 窗权重向量

switch lower(winType)
    case 'rect'
        w_win = ones(m,1);
    case 'hamming'
        w_win = hamming(m);
    case 'hann'
        w_win = hann(m);
    case 'blackman'
        w_win = blackman(m);
    case 'bartlett'
        w_win = bartlett(m);
    case 'kaiser'
        if nargin < 3
            beta = 3;
        else
            beta = varargin{1};
        end
        w_win = kaiser(m, beta);
    case 'gaussian'
        if nargin < 3
            alpha = 0.4;
        else
            alpha = varargin{1};
        end
        w_win = gausswin(m, alpha);
    otherwise
        error('不支持的窗类型: %s', winType);
end
end