function solCell = odes_simulation(handleCell, y0, tspan,options)
% SIMULATECOUPLEDOE 通用耦合 ODE 参数扫描求解器
%
%   solCell = simulateCoupledODEs(handleCell, tspan, y0)
%   solCell = simulateCoupledODEs(handleCell, tspan, y0, options)
%
%   输入：
%     handleCell : 1×n 或 n×1 cell，每个元素是 @(x1,x2,…,xn) -> … 的函数句柄
%     tspan      : 积分时间区间，如 [0 10] 或 linspace(0,10,100)
%     y0         : k×n 矩阵，每行是一个初始条件 (1×n)
%     options    : （可选）ODE 求解器参数结构体，由 odeset 创建
%
%   输出：
%     solCell    : k×1 cell，每个 cell 是一个 struct，包含字段
%                  .T (时间向量) 和 .Y (解矩阵 length(T)×n)

    %% 1. 输入检查
    [k, n_init] = size(y0);
    n = numel(handleCell);
    assert(n_init==n, 'y0 的列数必须与 handleCell 数量一致 (n=%d)。', n);

    %% 2. 符号化构造向量场
    syms x [n 1] real
    args = num2cell(x);
    Fsym = sym.zeros(n,1);
    for i = 1:n
        Fsym(i) = handleCell{i}(args{:});
    end
    vecField = matlabFunction(Fsym, 'Vars', {x});  % 得到 @(x) -> n×1

    %% 3. 构造 ODE 函数
    odefun = @(t, y) vecField(y);

    %% 4. 逐个初始条件积分
    hasOpts = (nargin>=4 && ~isempty(options));
    solCell = cell(k,1);
    for j = 1:k
        y0_col = y0(j, :).';  % 转为列向量
        if hasOpts
            [T, Y] = ode45(odefun, tspan, y0_col, options);
        else
            [T, Y] = ode45(odefun, tspan, y0_col);
        end
        solCell{j} = struct('T', T, 'Y', Y);
    end
end