function L = matrix_decomposition_tensorPOD(C, epsilon)
    % 尝试 Cholesky 分解
    try
        % 尝试直接进行 Cholesky 分解
        L = chol(C, 'lower');
        disp('矩阵直接 Cholesky 分解成功');
    catch ME
        % 如果 Cholesky 分解失败，尝试添加扰动
        disp(['Cholesky 分解失败: ' ME.message]);
        disp('尝试添加扰动后 Cholesky 分解...');
        try
            % 添加扰动，强制正定
            C_perturbed = C + epsilon * eye(size(C));
            L = chol(C_perturbed, 'lower');
            % 验证分解误差
            err = norm(L * L' - C, 'fro');
            fprintf('矩阵使用扰动 Cholesky 分解，重构误差 (Fro): %.3e\n', err);
        catch ME2
            % 如果扰动后仍失败，使用 SVD
            disp(['扰动后 Cholesky 分解失败: ' ME2.message]);
            disp('切换到 SVD 分解计算 L...');
            % 为保证对称性，先强制对称化
            C_sym = (C + C') / 2;
            % SVD 分解
            [U, S, ~] = svd(C_sym);
            % 将非正奇异值置零（数值误差保护）
            S(S < 0) = 0;
            % 计算矩阵平方根 L，使得 L * L' ≈ C_sym
            L = U * sqrt(S);
            % 验证分解误差
            err = norm(L * L' - C_sym, 'fro');
            fprintf('矩阵使用 SVD 得到的 L，重构误差 (Fro): %.3e\n', err);
        end
    end
end