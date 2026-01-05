function feature_names = generate_feature_names(r, prefix)
% 自动生成特征变量名称
%
% 输入参数:
%   r: 变量数量
%   prefix: (可选) 变量前缀，默认为 'x'
%
% 输出参数:
%   feature_names: 1*r cell数组，包含变量名称

    if nargin < 2
        prefix = 'x';
    end
    
    feature_names = cell(1, r);
    
    for i = 1:r
        feature_names{i} = [prefix num2str(i)];
    end
    
    % fprintf('生成了 %d 个变量名称: ', r);
    % if r <= 10
    %     fprintf('%s', strjoin(feature_names, ', '));
    % else
    %     fprintf('%s, %s, ..., %s', feature_names{1}, feature_names{2}, feature_names{end});
    % end
    % fprintf('\n');
end