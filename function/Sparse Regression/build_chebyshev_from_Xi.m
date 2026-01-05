function [cheb_handles, cheb_symbols] = build_chebyshev_from_Xi(chebpool, Xi, varargin)
% build_chebyshev_from_Xi
% -------------------------------------------------------------------------
% 【功能】
%   根据 chebpool 中的多指数列表 Lambda 与缩放参数（x_min, x_max），
%   将稀疏回归系数矩阵 Xi 组装为每个状态变量对应的
%   ① 切比雪夫张量积基形式的符号表达式（整洁显示：系数四舍五入到4位小数，避免巨大分数）；
%   ② 可用于数值积分（ODE 求解器）的函数句柄（以原始变量 x 为自变量，保持高精度系数）。
%
% 【输入】
%   chebpool : 由 build_chebpool 构造的结构体，需包含：
%              .Lambda (P x r)  多指数列表（列序“最后一维最快”）
%              .x_min, .x_max   缩放参数（将 x 映射到 z∈[-1,1]）
%              .D (P x 1)       若做过加权列标准化，列缩放因子
%   Xi       : (P x r) 回归系数矩阵。若 Xi 来自对 chebpool.Phi 的回归，
%              则它是“标准化坐标下”的系数（beta），本函数会自动映回原库系数。
%
% 【可选参数（Name-Value）】
%   'FeatureNames' : 1 x r 的 cell，符号变量名（默认 {'x1','x2',...}）
%   'XiCoord'      : 'auto' | 'standardized' | 'raw'
%                    - 'auto'（默认）：若存在 chebpool.D，则按 c = D.*Xi 映回；
%                    - 'standardized'：总是映回 c = D.*Xi；
%                    - 'raw'：认为 Xi 已是原切比雪夫库系数，直接使用。
%
% 【输出】
%   cheb_handles : 1 x r cell，每个元素是 f_k 的函数句柄，形如
%                  f_k = @(x1,x2,...,xr) ...  （自变量为原始坐标 x）
%   cheb_symbols : 1 x r cell，对应的“整洁显示版”符号表达式（系数保留4位小数）
%
% 【说明】
%   - 句柄基于“精确表达”构建，保持原始系数，不受四舍五入影响。
%   - 符号仅用于人工检查与展示：不展开 Chebyshev 多项式，抑制巨大分式。
% -------------------------------------------------------------------------

% -------- 解析可选参数 --------
p = inputParser;
p.addParameter('FeatureNames', [], @(c) isempty(c) || (iscell(c) && isrow(c)));
p.addParameter('XiCoord','auto', @(s)ischar(s) || isstring(s));
p.parse(varargin{:});
feature_names = p.Results.FeatureNames;
xicoord = lower(string(p.Results.XiCoord));

% -------- 基本尺寸与检查 --------
Lambda = chebpool.Lambda;        % (P x r)
[P, r]  = size(Lambda);
if size(Xi,1) ~= P
    error('Xi 的行数 (%d) 与 Lambda 的行数 (%d) 不一致。', size(Xi,1), P);
end
if size(Xi,2) ~= r
    error('Xi 的列数 (%d) 应等于状态维数 r = %d。', size(Xi,2), r);
end

% -------- 将 Xi 映回原切比雪夫库系数 c --------
useD = isfield(chebpool,'D') && ~isempty(chebpool.D) && all(size(chebpool.D)==[P,1]);
switch xicoord
    case "raw"
        C = Xi;                       % 认为已是原库系数
    case "standardized"
        if ~useD, error('XiCoord="standardized" 但 chebpool.D 不可用。'); end
        C = chebpool.D(:) .* Xi;      % c = D .* beta
    otherwise  % 'auto'
        if useD
            C = chebpool.D(:) .* Xi;  % 默认从标准化坐标映回
        else
            C = Xi;
        end
end

% -------- 符号变量与缩放（x -> z） --------
if isempty(feature_names)
    feature_names = arrayfun(@(j)sprintf('x%d',j), 1:r, 'UniformOutput', false);
end
syms_vars = sym(feature_names);        % 1 x r 符号行向量

x_min = chebpool.x_min(:)';            % 1 x r
x_max = chebpool.x_max(:)';            % 1 x r
range = x_max - x_min;
range(range==0) = 1;                   % 与构造设计矩阵时保持一致

% 定义 z_j(x_j) = (2*x_j - (x_max+x_min)) / (x_max - x_min)
z_syms = sym(zeros(1,r));
for j = 1:r
    z_syms(j) = ( 2*syms_vars(j) - (x_max(j)+x_min(j)) ) / range(j);
end

% -------- 逐分量构造符号表达式与函数句柄（符号仅做“整洁显示”） --------
cheb_symbols = cell(1,r);
cheb_handles = cell(1,r);

% 仅影响显示：以小数形式输出，避免巨大有理数
oldFPO = sympref('FloatingPointOutput');
sympref('FloatingPointOutput', true);

for k = 1:r
    % exact：用于数值句柄（保持原系数，避免精度丢失）
    expr_k_exact  = sym(0);
    % pretty：用于展示（系数四舍五入到4位小数，不展开 T_n）
    expr_k_pretty = sym(0);

    for ell = 1:P
        c_ellk = C(ell,k);
        if c_ellk == 0
            continue
        end
        nu = Lambda(ell,:);   % 1 x r
        term = sym(1);
        for j = 1:r
            % 保持 Chebyshev 形式，不展开为 x 的多项式
            term = term * chebyshevT(nu(j), z_syms(j));
        end

        % —— 精确表达（句柄使用）——
        expr_k_exact = expr_k_exact + c_ellk * term;

        % —— 展示用表达（四舍五入到4位小数）——
        c4 = round(double(c_ellk), 4);  % double→四舍五入
        if c4 ~= 0
            c4sym = vpa(c4, 8);         % 以浮点符号存放，避免再次转为庞大有理数
            expr_k_pretty = expr_k_pretty + c4sym * term;
        end
    end

    % 轻度整理：分式约分与合并，不展开 T_n
    expr_k_pretty = simplify(expr_k_pretty, 'Steps', 5, 'IgnoreAnalyticConstraints', true);

    % 输出：符号用于检查（整洁、四舍五入）；句柄用于积分（高精度）
    cheb_symbols{k} = expr_k_pretty;
    cheb_handles{k} = matlabFunction(expr_k_exact, 'Vars', num2cell(syms_vars));
end

% 恢复原有显示首选项
sympref('FloatingPointOutput', oldFPO);

end
