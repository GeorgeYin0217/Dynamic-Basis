function [X_normalized,X_win, X_mean, X_std] = perform_normalization_win(X_tensor,w_win)
    % 输入：
    % X_tensor - 原始数据张量 (m × n × k)
    
    % 输出：
    % X_normalized - 标准化后的数据张量 (m × n × k)
    % X_mean       - 原始数据的均值 (1 × n × k)
    % X_std        - 原始数据的标准差 (1 × n × k)

    % 初始化
    [m, n, k] = size(X_tensor);

    %% 1) 计算均值（沿时间维度求均值）
    X_mean = mean(X_tensor, 1);  % 1×n×k

    %% 2) 计算标准差（沿时间维度求标准差）
    X_std = std(X_tensor, 0, 1);  % 1×n×k

    %% 3) 标准化
    % 对每个维度进行标准化：减去均值，除以标准差
    X_normalized = (X_tensor - X_mean) ./ X_std;

    %% 4) 窗加权
    X_win = X_normalized.* reshape(w_win, [m,1,1]);
end