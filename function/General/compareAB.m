function out = compareAB(varargin)
% compareAB 比较两个或多个变量是否相同
% 用法：
%   d = compareAB(A, B);            % 两参：返回差异（完全相同则 []）
%   R = compareAB(A, B, C, ...);    % 多参：返回成对比较结果的结构体数组
%   compareAB(A, B, C);             % 不接收输出时逐段打印各对结果
%
% 注：当输入≥3个变量时，比较所有唯一成对组合 (i<j)。

    narginchk(2, inf);

    % === 两参：保持原有行为 ===
    if nargin == 2
        a = varargin{1}; b = varargin{2};
        diff = compareElementsInternal(a, b);
        if nargout == 0
            if isempty(diff)
                fprintf('Elements are identical.\n');
            else
                fprintf('Elements differ. Difference details:\n');
                disp(diff);
            end
            clear diff
        else
            out = diff;
        end
        return;
    end

    % === 多参：两两比较 ===
    n = nargin;
    % 预分配结果
    npairs = n*(n-1)/2;
    pairs(npairs,1) = struct('i',[], 'j',[], 'nameA','', 'nameB','', ...
                             'isEqual',false, 'diff',[]);
    k = 1;
    for i = 1:n-1
        for j = i+1:n
            Ai = varargin{i};
            Bj = varargin{j};
            di = compareElementsInternal(Ai, Bj);

            nameA = inputname(i); if isempty(nameA), nameA = sprintf('arg%d', i); end
            nameB = inputname(j); if isempty(nameB), nameB = sprintf('arg%d', j); end

            pairs(k).i = i;
            pairs(k).j = j;
            pairs(k).nameA = nameA;
            pairs(k).nameB = nameB;
            pairs(k).isEqual = isempty(di);
            pairs(k).diff = di;
            k = k + 1;
        end
    end

    if nargout == 0
        for t = 1:npairs
            fprintf('---- Compare %s (arg%d) vs %s (arg%d) ----\n', ...
                pairs(t).nameA, pairs(t).i, pairs(t).nameB, pairs(t).j);
            if pairs(t).isEqual
                fprintf('Elements are identical.\n');
            else
                fprintf('Elements differ. Difference details:\n');
                disp(pairs(t).diff);
            end
        end
        clear pairs
    else
        out = pairs;
    end
end

function diff = compareElementsInternal(a, b)
    % 类型不一致
    if ~strcmp(class(a), class(b))
        diff = struct('typeA', class(a), 'typeB', class(b));
        return;
    end

    % ===== 数值/逻辑 =====
    if isnumeric(a) || islogical(a)
        diff = numericCompare(a, b);
        return;
    end

    % ===== cell =====
    if iscell(a)
        if ~isequal(size(a), size(b))
            diff = struct('sizeA', size(a), 'sizeB', size(b));
            return;
        end
        elementResults = cell(size(a));
        for i = 1:numel(a)
            ai = a{i}; bi = b{i};
            if (isnumeric(ai) || islogical(ai)) && (isnumeric(bi) || islogical(bi))
                di = numericCompare(ai, bi);
            else
                di = ternary(isequal(ai, bi), [], false); % 非数值仅判等
            end
            elementResults{i} = di;
        end
        if all(cellfun(@isempty, elementResults))
            diff = [];
        else
            diff = elementResults;
        end
        return;
    end

    % ===== struct =====
    if isstruct(a)
        fA = fieldnames(a); fB = fieldnames(b);
        if ~isequal(sort(fA), sort(fB)) || ~isequal(size(a), size(b))
            diff = struct('note','Struct size or fields mismatch');
            return;
        end
        tmpl = cell2struct(repmat({[]}, numel(fA), 1), fA, 1);
        diffStruct = repmat(tmpl, size(a));
        for i = 1:numel(a)
            for k = 1:numel(fA)
                fld = fA{k};
                ai = a(i).(fld); bi = b(i).(fld);
                if (isnumeric(ai) || islogical(ai)) && (isnumeric(bi) || islogical(bi))
                    di = numericCompare(ai, bi);
                else
                    di = ternary(isequal(ai, bi), [], false);
                end
                diffStruct(i).(fld) = di;
            end
        end
        % 标量struct用 structfun，数组struct逐元素判断
        isEmptyAll = all(arrayfun(@(s) all(structfun(@isempty, s)), diffStruct(:)));
        if isEmptyAll
            diff = [];
        else
            diff = diffStruct;
        end
        return;
    end

    % ===== 其他非数值类型 =====
    if isequal(a, b)
        diff = [];
    else
        diff = struct('note','Non-numeric elements differ (not quantified)');
    end
end

function diff = numericCompare(a, b)
    if ~isequal(size(a), size(b))
        diff = struct('sizeA', size(a), 'sizeB', size(b));
        return;
    end
    if isequaln(a, b)
        diff = [];
        return;
    end

    errVec = a(:) - b(:);
    absErr = abs(errVec);
    normA  = norm(a(:));

    maxAbsErr  = max(absErr);
    meanAbsErr = mean(absErr);

    mseVal   = mean(errVec .^ 2);
    meanASq  = mean(a(:) .^ 2);
    relMse   = mseVal / (meanASq + (meanASq == 0));

    normDiff = norm(errVec);
    relNorm  = normDiff / (normA + (normA == 0));

    denom = abs(a(:)); denom(denom == 0) = 1;
    relErrElem = absErr ./ denom;
    maxRelErr  = max(relErrElem);
    meanRelErr = mean(relErrElem);

    diff = struct( ...
        'maxRelError',  maxRelErr, ...
        'meanRelError', meanRelErr, ...
        'maxAbsError',  maxAbsErr, ...
        'meanAbsError', meanAbsErr, ...
        'mse',          mseVal, ...
        'relMse',       relMse, ...
        'normDiff',     normDiff, ...
        'relNorm',      relNorm ...
    );
end

function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end
