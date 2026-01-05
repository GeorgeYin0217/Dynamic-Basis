function [polynomial_handles, symbolic_expressions] = build_polynomial_from_Xi(Xi, feature_names, max_degree)
% 根据SINDy回归系数矩阵Xi构建多项式函数的符号表达式和句柄函数
% Modified: 移除常数项，与修改后的poolData函数保持一致
%
% 输入参数:
% Xi: p*r 回归系数矩阵，p是多项式项数，r是特征变量数
% feature_names: 1*r cell数组，包含特征变量名称，如{'x1','x2','x3'}
% max_degree: 多项式最大次数
%
% 输出参数:
% polynomial_handles: 1*r cell数组，包含每个特征变量的函数句柄
% symbolic_expressions: 1*r cell数组，包含每个特征变量的符号表达式

[p, r] = size(Xi);

% 创建符号变量
if nargin < 2 || isempty(feature_names)
    feature_names = cell(1, r);
    for i = 1:r
        feature_names{i} = ['x' num2str(i)];
    end
end

if nargin < 3
    max_degree = 3; % 默认最大3次
end

% 创建符号变量
syms_vars = sym(feature_names);

% 生成多项式函数库（与SINDy中使用的顺序一致，不包含常数项）
poly_library = generate_polynomial_library(syms_vars, max_degree);

% 检查维度匹配
if length(poly_library) ~= p
    warning('多项式项数(%d)与系数矩阵行数(%d)不匹配，请检查max_degree设置', ...
        length(poly_library), p);
    % 调整到匹配的维度
    min_terms = min(length(poly_library), p);
    poly_library = poly_library(1:min_terms);
    Xi = Xi(1:min_terms, :);
end

% 初始化输出
polynomial_handles = cell(1, r);
symbolic_expressions = cell(1, r);

% 为每个特征变量构建多项式
for j = 1:r
    % 获取第j个特征变量的系数
    coeffs = Xi(:, j);
    
    % 构建符号表达式
    symbolic_expr = sym(0);
    for i = 1:length(poly_library)
        if abs(coeffs(i)) > 1e-12 % 忽略很小的系数
            symbolic_expr = symbolic_expr + coeffs(i) * poly_library(i);
        end
    end
    
    % 简化表达式
    symbolic_expr = simplify(symbolic_expr);
    symbolic_expressions{j} = symbolic_expr;
    
    % 创建函数句柄
    polynomial_handles{j} = matlabFunction(symbolic_expr, 'Vars', syms_vars);
    
    % 显示结果
    % fprintf('特征变量 %s 的多项式表达式:\n', feature_names{j});
    % fprintf('f_%s = %s\n\n', feature_names{j}, char(symbolic_expr));
end

% % 显示完整的动力学系统
% fprintf('完整的动力学系统:\n');
% for j = 1:r
%     fprintf('d%s/dt = %s\n', feature_names{j}, char(symbolic_expressions{j}));
% end
end

function poly_library = generate_polynomial_library(vars, max_degree)
% 生成多项式函数库
% 按照常见的SINDy顺序：一次项、二次项、三次项...（移除常数项）
n_vars = length(vars);
poly_library = [];

% 生成所有可能的多项式项（从1次项开始，不包含常数项）
for degree = 1:max_degree  % 修改：从1开始，不再生成degree=0的常数项
    % 生成degree次的所有组合
    combinations = generate_combinations(n_vars, degree);
    for i = 1:size(combinations, 1)
        term = sym(1);
        for j = 1:n_vars
            if combinations(i, j) > 0
                term = term * vars(j)^combinations(i, j);
            end
        end
        poly_library = [poly_library; term];
    end
end
end

function combinations = generate_combinations(n_vars, degree)
% 生成n个变量degree次幂的所有组合
% 返回矩阵，每行表示一个组合，每列对应一个变量的幂次
if degree == 0
    combinations = zeros(1, n_vars);
    return;
end

combinations = [];

% 递归生成组合
    function generate_recursive(current_combo, remaining_degree, start_var)
        if remaining_degree == 0
            combinations = [combinations; current_combo];
            return;
        end
        
        for var_idx = start_var:n_vars
            for power = 1:remaining_degree
                new_combo = current_combo;
                new_combo(var_idx) = new_combo(var_idx) + power;
                generate_recursive(new_combo, remaining_degree - power, var_idx + 1);
            end
        end
    end

generate_recursive(zeros(1, n_vars), degree, 1);
end