function verification_data = verify_covariance_structure(X_t_samples, Mu_cell, Cov, coordinates)
% VERIFY_COVARIANCE_STRUCTURE Verify KLE simulated data against precomputed theoretical covariance
%
% Inputs:
%   X_t_samples: 2*m*n array of simulated samples (2 variables, m samples, n points)
%   Mu_cell: m*1 cell array, each cell contains n*1 theoretical mean vector
%   Cov: m*m cell array (LOWER triangular, i.e., only (i,j) with i>=j are stored)
%        Each stored cell holds an n*n theoretical covariance block:
%        - For i==j: auto-covariance of variable i
%        - For i>j : cross-cov block Cov_{i,j} where rows=var i points, cols=var j points
%          Then Cov_{j,i} = (Cov_{i,j})' if needed
%   coordinates: n*2 array of spatial coordinates [x1, x2] for each point (optional)
%
% Outputs:
%   verification_data: struct containing all verification results

[num_vars, num_samples, num_points] = size(X_t_samples);
num_cells = length(Mu_cell);

fprintf('验证协方差结构：%d 变量, %d 样本, %d 点, %d 单元\n', ...
        num_vars, num_samples, num_points, num_cells);

% 初始化输出结构
verification_data = struct();
verification_data.metadata = struct();
verification_data.metadata.num_vars = num_vars;
verification_data.metadata.num_samples = num_samples;
verification_data.metadata.num_points = num_points;
verification_data.metadata.num_cells = num_cells;
verification_data.metadata.has_coordinates = exist('coordinates', 'var') && ~isempty(coordinates);

%% Method 1: 随机点对采样验证
fprintf('执行随机点对采样验证...\n');

verification_data.random_sampling = struct();

for var_i = 1:num_vars
    for var_j = var_i:num_vars
        % 取协方差块（Cov 为下三角存储）
        if var_i <= num_cells && var_j <= num_cells
            theoretical_cov_matrix = fetch_cov_block(Cov, var_i, var_j);
            mu_i = Mu_cell{var_i};
            mu_j = Mu_cell{var_j};
        else
            fprintf('警告：变量 %d 或 %d 的协方差矩阵不存在\n', var_i, var_j);
            continue;
        end

        % 随机采样点对进行验证
        num_test_pairs = min(5000, num_points^2/100);
        point_pairs = [randi(num_points, num_test_pairs, 1), randi(num_points, num_test_pairs, 1)];

        theoretical_cov_values = zeros(num_test_pairs, 1);
        empirical_cov_values = zeros(num_test_pairs, 1);

        for k = 1:num_test_pairs
            pt1 = point_pairs(k, 1);
            pt2 = point_pairs(k, 2);

            % 理论协方差（从预计算的矩阵中取值）
            theoretical_cov_values(k) = theoretical_cov_matrix(pt1, pt2);

            % 经验协方差
            samples_i = squeeze(X_t_samples(var_i, :, pt1)) - mu_i(pt1);
            samples_j = squeeze(X_t_samples(var_j, :, pt2)) - mu_j(pt2);
            empirical_cov_values(k) = mean(samples_i .* samples_j);
        end

        % 统计比较
        correlation_coeff = corr(theoretical_cov_values, empirical_cov_values);
        rmse = sqrt(mean((theoretical_cov_values - empirical_cov_values).^2));
        relative_rmse = rmse / (std(theoretical_cov_values) + eps);

        % 存储结果
        field_name = sprintf('var_%d_%d', var_i, var_j);
        verification_data.random_sampling.(field_name) = struct();
        verification_data.random_sampling.(field_name).correlation = correlation_coeff;
        verification_data.random_sampling.(field_name).rmse = rmse;
        verification_data.random_sampling.(field_name).relative_rmse = relative_rmse;
        verification_data.random_sampling.(field_name).num_test_pairs = num_test_pairs;
        verification_data.random_sampling.(field_name).theoretical_values = theoretical_cov_values;
        verification_data.random_sampling.(field_name).empirical_values = empirical_cov_values;
        verification_data.random_sampling.(field_name).point_pairs = point_pairs;

        fprintf('  变量 %d-%d: 相关系数=%.4f, RMSE=%.6f, 相对RMSE=%.4f\n', ...
                var_i, var_j, correlation_coeff, rmse, relative_rmse);
    end
end

%% Method 2: 距离分组验证（如果提供了坐标）
if exist('coordinates', 'var') && ~isempty(coordinates)
    fprintf('执行基于距离的分组验证...\n');

    verification_data.distance_analysis = struct();

    % 计算所有点对的距离
    distances = pdist2(coordinates, coordinates);

    % 创建距离分组
    num_bins = 15;
    max_dist = prctile(distances(:), 95); % 使用95百分位数避免极端值
    bin_edges = linspace(0, max_dist, num_bins+1);
    bin_centers = (bin_edges(1:end-1) + bin_edges(2:end)) / 2;

    verification_data.distance_analysis.bin_edges = bin_edges;
    verification_data.distance_analysis.bin_centers = bin_centers;
    verification_data.distance_analysis.max_distance = max_dist;

    for var_i = 1:num_vars
        for var_j = var_i:num_vars
            field_name = sprintf('var_%d_%d', var_i, var_j);

            % 获取理论协方差矩阵（下三角取块）
            if var_i <= num_cells && var_j <= num_cells
                theoretical_cov_matrix = fetch_cov_block(Cov, var_i, var_j);
                mu_i = Mu_cell{var_i};
                mu_j = Mu_cell{var_j};
            else
                continue;
            end

            bin_theoretical = zeros(num_bins, 1);
            bin_empirical = zeros(num_bins, 1);
            bin_counts = zeros(num_bins, 1);

            for bin_idx = 1:num_bins
                % 找到这个距离范围内的点对
                in_bin = distances >= bin_edges(bin_idx) & distances < bin_edges(bin_idx+1);
                [row_idx, col_idx] = find(triu(in_bin, 1)); % 只考虑上三角部分

                if isempty(row_idx)
                    continue;
                end

                % 随机采样以避免计算量过大
                max_pairs_per_bin = 1000;
                if length(row_idx) > max_pairs_per_bin
                    sample_idx = randperm(length(row_idx), max_pairs_per_bin);
                    row_idx = row_idx(sample_idx);
                    col_idx = col_idx(sample_idx);
                end

                bin_theoretical_vals = zeros(length(row_idx), 1);
                bin_empirical_vals = zeros(length(row_idx), 1);

                for pair_idx = 1:length(row_idx)
                    pt1 = row_idx(pair_idx);
                    pt2 = col_idx(pair_idx);

                    % 理论协方差
                    bin_theoretical_vals(pair_idx) = theoretical_cov_matrix(pt1, pt2);

                    % 经验协方差
                    samples_i = squeeze(X_t_samples(var_i, :, pt1)) - mu_i(pt1);
                    samples_j = squeeze(X_t_samples(var_j, :, pt2)) - mu_j(pt2);
                    bin_empirical_vals(pair_idx) = mean(samples_i .* samples_j);
                end

                bin_theoretical(bin_idx) = mean(bin_theoretical_vals);
                bin_empirical(bin_idx) = mean(bin_empirical_vals);
                bin_counts(bin_idx) = length(row_idx);
            end

            % 存储距离分组结果
            valid_bins = bin_counts > 0;
            verification_data.distance_analysis.(field_name) = struct();
            verification_data.distance_analysis.(field_name).bin_centers = bin_centers(valid_bins);
            verification_data.distance_analysis.(field_name).bin_theoretical = bin_theoretical(valid_bins);
            verification_data.distance_analysis.(field_name).bin_empirical = bin_empirical(valid_bins);
            verification_data.distance_analysis.(field_name).bin_counts = bin_counts(valid_bins);
        end
    end
end

%% Method 3: 分块验证（避免内存问题）
fprintf('执行分块验证...\n');

verification_data.block_analysis = struct();

block_size = min(500, floor(sqrt(num_points))); % 每个块的大小
num_blocks = ceil(num_points / block_size);

verification_data.block_analysis.block_size = block_size;
verification_data.block_analysis.num_blocks = num_blocks;

for var_i = 1:num_vars
    for var_j = var_i:num_vars
        field_name = sprintf('var_%d_%d', var_i, var_j);

        % 获取理论协方差矩阵和均值（下三角取块）
        if var_i <= num_cells && var_j <= num_cells
            theoretical_cov_matrix = fetch_cov_block(Cov, var_i, var_j);
            mu_i = Mu_cell{var_i};
            mu_j = Mu_cell{var_j};
        else
            continue;
        end

        block_correlations = [];
        block_rmse = [];
        test_blocks = randperm(num_blocks, min(5, num_blocks));

        for block_idx = test_blocks
            start_idx = (block_idx-1) * block_size + 1;
            end_idx = min(block_idx * block_size, num_points);
            block_indices = start_idx:end_idx;

            if length(block_indices) < 10
                continue; % 块太小，跳过
            end

            % 提取这个块的理论协方差
            block_theoretical_cov = theoretical_cov_matrix(block_indices, block_indices);

            % 计算经验协方差
            block_samples_i = squeeze(X_t_samples(var_i, :, block_indices));
            block_samples_j = squeeze(X_t_samples(var_j, :, block_indices));

            % 去中心化
            block_samples_i = block_samples_i - mu_i(block_indices)';
            block_samples_j = block_samples_j - mu_j(block_indices)';

            % 计算经验协方差矩阵
            block_empirical_cov = (block_samples_i' * block_samples_j) / (num_samples - 1);

            % 只比较上三角部分（避免重复）
            upper_tri_mask = triu(true(size(block_theoretical_cov)), 1);
            block_theo_vec = block_theoretical_cov(upper_tri_mask);
            block_emp_vec = block_empirical_cov(upper_tri_mask);

            if length(block_theo_vec) > 1 && std(block_theo_vec) > eps
                block_corr = corr(block_theo_vec, block_emp_vec);
                block_correlations = [block_correlations, block_corr];

                block_rmse_val = sqrt(mean((block_theo_vec - block_emp_vec).^2));
                block_rmse = [block_rmse, block_rmse_val];
            end
        end

        verification_data.block_analysis.(field_name) = struct();
        verification_data.block_analysis.(field_name).test_blocks = test_blocks;
        verification_data.block_analysis.(field_name).block_correlations = block_correlations;
        verification_data.block_analysis.(field_name).block_rmse = block_rmse;

        if ~isempty(block_correlations)
            verification_data.block_analysis.(field_name).correlation_mean = mean(block_correlations);
            verification_data.block_analysis.(field_name).correlation_std = std(block_correlations);
            verification_data.block_analysis.(field_name).rmse_mean = mean(block_rmse);
            verification_data.block_analysis.(field_name).rmse_std = std(block_rmse);

            fprintf('  变量 %d-%d 分块相关系数: %.4f ± %.4f\n', var_i, var_j, ...
                    mean(block_correlations), std(block_correlations));
        end
    end
end

%% Method 4: 收敛性分析
fprintf('执行收敛性分析...\n');
verification_data.convergence = analyze_convergence(X_t_samples, Mu_cell, Cov);

%% 总结报告
fprintf('生成验证总结...\n');
verification_data.summary = generate_summary(verification_data);

fprintf('验证完成，所有数据已存储在输出结构中\n');

end

function convergence_results = analyze_convergence(X_t_samples, Mu_cell, Cov)
% 分析收敛性 - 研究相关系数随不同参数的变化

[num_vars, num_samples, num_points] = size(X_t_samples);
num_cells = length(Mu_cell);

convergence_results = struct();

%% 收敛分析1: 样本数量对相关系数和相对RMSE的影响
sample_sizes = unique(round(logspace(1, log10(num_samples), 10)));
sample_sizes = sample_sizes(sample_sizes <= num_samples);

convergence_results.sample_convergence = struct();
convergence_results.sample_convergence.sample_sizes = sample_sizes;

for var_i = 1:num_vars
    for var_j = var_i:num_vars
        field_name = sprintf('var_%d_%d', var_i, var_j);

        % 获取理论数据（下三角取块）
        if var_i <= num_cells && var_j <= num_cells
            theoretical_cov_matrix = fetch_cov_block(Cov, var_i, var_j);
            mu_i = Mu_cell{var_i};
            mu_j = Mu_cell{var_j};
        else
            continue;
        end

        correlations_vs_samples = zeros(size(sample_sizes));
        rmse_vs_samples = zeros(size(sample_sizes));
        relative_rmse_vs_samples = zeros(size(sample_sizes));

        % 固定点对进行测试
        test_pairs = 1000;
        point_pairs = [randi(num_points, test_pairs, 1), randi(num_points, test_pairs, 1)];

        for s_idx = 1:length(sample_sizes)
            n_samples = sample_sizes(s_idx);

            theoretical_vals = zeros(test_pairs, 1);
            empirical_vals = zeros(test_pairs, 1);

            for k = 1:test_pairs
                pt1 = point_pairs(k, 1);
                pt2 = point_pairs(k, 2);
                theoretical_vals(k) = theoretical_cov_matrix(pt1, pt2);
                samples_i = squeeze(X_t_samples(var_i, 1:n_samples, pt1)) - mu_i(pt1);
                samples_j = squeeze(X_t_samples(var_j, 1:n_samples, pt2)) - mu_j(pt2);
                empirical_vals(k) = mean(samples_i .* samples_j);
            end

            correlations_vs_samples(s_idx) = corr(theoretical_vals, empirical_vals);
            rmse_vs_samples(s_idx) = sqrt(mean((theoretical_vals - empirical_vals).^2));
            relative_rmse_vs_samples(s_idx) = rmse_vs_samples(s_idx) / (std(theoretical_vals) + eps);
        end

        % 存储结果
        convergence_results.sample_convergence.(field_name).correlations = correlations_vs_samples;
        convergence_results.sample_convergence.(field_name).rmse = rmse_vs_samples;
        convergence_results.sample_convergence.(field_name).relative_rmse = relative_rmse_vs_samples;
        convergence_results.sample_convergence.(field_name).test_pairs = test_pairs;
        convergence_results.sample_convergence.(field_name).point_pairs = point_pairs;
    end
end

%% 收敛分析2: 点对数量对相关系数的影响
max_pairs = min(10000, num_points^2/50);
pair_counts = unique(round(logspace(2, log10(max_pairs), 12)));

convergence_results.pair_convergence = struct();
convergence_results.pair_convergence.pair_counts = pair_counts;

for var_i = 1:num_vars
    for var_j = var_i:num_vars
        field_name = sprintf('var_%d_%d', var_i, var_j);

        % 获取理论数据（下三角取块）
        if var_i <= num_cells && var_j <= num_cells
            theoretical_cov_matrix = fetch_cov_block(Cov, var_i, var_j);
            mu_i = Mu_cell{var_i};
            mu_j = Mu_cell{var_j};
        else
            continue;
        end

        correlations_vs_pairs = zeros(size(pair_counts));

        % 生成最大的点对集合
        all_point_pairs = [randi(num_points, max_pairs, 1), randi(num_points, max_pairs, 1)];

        for p_idx = 1:length(pair_counts)
            n_pairs = pair_counts(p_idx);

            % 使用前n_pairs个点对
            current_pairs = all_point_pairs(1:n_pairs, :);

            theoretical_vals = zeros(n_pairs, 1);
            empirical_vals = zeros(n_pairs, 1);

            for k = 1:n_pairs
                pt1 = current_pairs(k, 1);
                pt2 = current_pairs(k, 2);

                theoretical_vals(k) = theoretical_cov_matrix(pt1, pt2);

                samples_i = squeeze(X_t_samples(var_i, :, pt1)) - mu_i(pt1);
                samples_j = squeeze(X_t_samples(var_j, :, pt2)) - mu_j(pt2);
                empirical_vals(k) = mean(samples_i .* samples_j);
            end

            correlations_vs_pairs(p_idx) = corr(theoretical_vals, empirical_vals);
        end

        convergence_results.pair_convergence.(field_name) = struct();
        convergence_results.pair_convergence.(field_name).correlations = correlations_vs_pairs;
        convergence_results.pair_convergence.(field_name).all_point_pairs = all_point_pairs;
    end
end

%% 收敛分析3: 协方差值大小分组的收敛性
convergence_results.magnitude_analysis = struct();

for var_i = 1:num_vars
    for var_j = var_i:num_vars
        field_name = sprintf('var_%d_%d', var_i, var_j);

        % 获取理论数据（下三角取块）
        if var_i <= num_cells && var_j <= num_cells
            theoretical_cov_matrix = fetch_cov_block(Cov, var_i, var_j);
            mu_i = Mu_cell{var_i};
            mu_j = Mu_cell{var_j};
        else
            continue;
        end

        % 采样点对并按理论协方差值分组
        test_pairs = 5000;
        point_pairs = [randi(num_points, test_pairs, 1), randi(num_points, test_pairs, 1)];

        theoretical_vals = zeros(test_pairs, 1);
        empirical_vals = zeros(test_pairs, 1);

        for k = 1:test_pairs
            pt1 = point_pairs(k, 1);
            pt2 = point_pairs(k, 2);

            theoretical_vals(k) = theoretical_cov_matrix(pt1, pt2);

            samples_i = squeeze(X_t_samples(var_i, :, pt1)) - mu_i(pt1);
            samples_j = squeeze(X_t_samples(var_j, :, pt2)) - mu_j(pt2);
            empirical_vals(k) = mean(samples_i .* samples_j);
        end

        % 按理论协方差值的绝对值分组
        abs_theo_vals = abs(theoretical_vals);

        % 创建分位数分组
        num_groups = 8;
        quantiles = linspace(0, 1, num_groups+1);
        group_thresholds = quantile(abs_theo_vals, quantiles);

        group_correlations = zeros(num_groups, 1);
        group_centers = zeros(num_groups, 1);
        group_sizes = zeros(num_groups, 1);
        group_rmse = zeros(num_groups, 1);

        for g = 1:num_groups
            if g == 1
                in_group = abs_theo_vals >= group_thresholds(g) & abs_theo_vals <= group_thresholds(g+1);
            else
                in_group = abs_theo_vals > group_thresholds(g) & abs_theo_vals <= group_thresholds(g+1);
            end

            if sum(in_group) > 5  % 至少5个点才计算相关系数
                group_theo = theoretical_vals(in_group);
                group_emp = empirical_vals(in_group);
                group_correlations(g) = corr(group_theo, group_emp);
                group_centers(g) = mean(abs_theo_vals(in_group));
                group_sizes(g) = sum(in_group);
                group_rmse(g) = sqrt(mean((group_theo - group_emp).^2));
            else
                group_correlations(g) = NaN;
                group_centers(g) = mean([group_thresholds(g), group_thresholds(g+1)]);
                group_sizes(g) = sum(in_group);
                group_rmse(g) = NaN;
            end
        end

        convergence_results.magnitude_analysis.(field_name) = struct();
        convergence_results.magnitude_analysis.(field_name).group_thresholds = group_thresholds;
        convergence_results.magnitude_analysis.(field_name).group_centers = group_centers;
        convergence_results.magnitude_analysis.(field_name).group_correlations = group_correlations;
        convergence_results.magnitude_analysis.(field_name).group_sizes = group_sizes;
        convergence_results.magnitude_analysis.(field_name).group_rmse = group_rmse;
        convergence_results.magnitude_analysis.(field_name).theoretical_values = theoretical_vals;
        convergence_results.magnitude_analysis.(field_name).empirical_values = empirical_vals;
        convergence_results.magnitude_analysis.(field_name).point_pairs = point_pairs;
    end
end

end

function summary = generate_summary(verification_data)
% 生成总结报告数据

summary = struct();

% 从随机采样结果生成基础统计
if isfield(verification_data, 'random_sampling')
    field_names = fieldnames(verification_data.random_sampling);

    correlations = [];
    rmse_values = [];
    relative_rmse_values = [];

    summary.variables = {};
    summary.correlations = [];
    summary.rmse = [];
    summary.relative_rmse = [];
    summary.block_correlations = [];

    for i = 1:length(field_names)
        field_name = field_names{i};
        data = verification_data.random_sampling.(field_name);

        summary.variables{i} = field_name;
        summary.correlations(i) = data.correlation;
        summary.rmse(i) = data.rmse;
        summary.relative_rmse(i) = data.relative_rmse;

        correlations = [correlations, data.correlation];
        rmse_values = [rmse_values, data.rmse];
        relative_rmse_values = [relative_rmse_values, data.relative_rmse];

        % 添加分块相关系数（如果存在）
        if isfield(verification_data, 'block_analysis') && ...
           isfield(verification_data.block_analysis, field_name) && ...
           isfield(verification_data.block_analysis.(field_name), 'correlation_mean')
            summary.block_correlations(i) = verification_data.block_analysis.(field_name).correlation_mean;
        else
            summary.block_correlations(i) = NaN;
        end
    end

    % 总体统计
    summary.overall = struct();
    summary.overall.mean_correlation = mean(correlations);
    summary.overall.min_correlation = min(correlations);
    summary.overall.max_correlation = max(correlations);
    summary.overall.std_correlation = std(correlations);
    summary.overall.mean_rmse = mean(rmse_values);
    summary.overall.mean_relative_rmse = mean(relative_rmse_values);

    % 添加分块分析总体统计
    valid_block_corrs = summary.block_correlations(~isnan(summary.block_correlations));
    if ~isempty(valid_block_corrs)
        summary.overall.mean_block_correlation = mean(valid_block_corrs);
        summary.overall.min_block_correlation = min(valid_block_corrs);
        summary.overall.max_block_correlation = max(valid_block_corrs);
    end

    % 质量评估
    overall_corr = summary.overall.mean_correlation;
    if ~isempty(valid_block_corrs)
        overall_corr = max(overall_corr, summary.overall.mean_block_correlation);
    end

    if overall_corr > 0.95
        summary.overall.assessment = '优秀';
        summary.overall.assessment_en = 'Excellent';
    elseif overall_corr > 0.90
        summary.overall.assessment = '良好';
        summary.overall.assessment_en = 'Good';
    elseif overall_corr > 0.80
        summary.overall.assessment = '可接受';
        summary.overall.assessment_en = 'Acceptable';
    else
        summary.overall.assessment = '需要检查';
        summary.overall.assessment_en = 'Needs_Review';
    end

    % 打印总结
    fprintf('\n=== 验证总结 ===\n');
    fprintf('变量对数量: %d\n', length(field_names));
    fprintf('平均相关系数: %.4f\n', summary.overall.mean_correlation);
    fprintf('最小相关系数: %.4f\n', summary.overall.min_correlation);
    fprintf('平均RMSE: %.6f\n', summary.overall.mean_rmse);

    if ~isempty(valid_block_corrs)
        fprintf('平均分块相关系数: %.4f\n', summary.overall.mean_block_correlation);
    end

    fprintf('总体评估: %s\n', summary.overall.assessment);
end

end

%% —— 本地工具函数：统一从下三角 Cov 取互协方差块 —— 
function Cij = fetch_cov_block(Cov, i, j)
% 返回 n*n 的协方差块：
% - 若 i==j：直接返回 Cov{i,i}
% - 若 i>j ：直接返回 Cov{i,j}（行=i 变量点，列=j 变量点）
% - 若 i<j ：返回 (Cov{j,i})' 以保证维度 Cov_{i,j} 的行/列顺序一致
    if i == j
        Cij = Cov{i,i};
    elseif i > j
        Cij = Cov{i,j};
    else
        Cij = (Cov{j,i})';
    end
end
