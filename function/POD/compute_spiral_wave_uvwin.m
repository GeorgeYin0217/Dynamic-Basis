function [X_all, grid_coords] = compute_spiral_wave_uvwin( ...
        d1, d2, beta, m_spiral, L, n, tspan)
% COMPUTE_SPIRAL_WAVE_UV  使用谱方法计算螺旋波，并将所有时间快照
%                      存储为 M×(n^2)×2 的张量 X_all
%
% 输入：
%   d1, d2       - 扩散系数  
%   beta         - 反应参数  
%   m_spiral     - 螺旋波数目  
%   L            - 空间域长度  
%   n            - 空间网格每维点数  
%   tspan        - 时间向量，如 0:dt:T  
%
% 输出：
%   X_all        - M×(n^2)×2 张量：第 i 时间点的 u,v 场展平后并排存储
%   t            - 时间向量（同 tspan）
%   grid_coords  - (n^2)×2 网格节点的 x,y 坐标

    % —— 空间网格及谱算子预处理 ——
    N = n * n;
    x2 = linspace(-L/2,L/2, n+1);
    x  = x2(1:n);
    y  = x;
    [Xg, Yg] = meshgrid(x, y);
    grid_coords = [Xg(:), Yg(:)];

    kx = (2*pi/L)*[0:(n/2-1) -n/2:-1];
    ky = kx;
    [KX, KY] = meshgrid(kx, ky);
    K2 = KX.^2 + KY.^2;
    K22 = reshape(K2, N, 1);

    % —— 初始条件在频域 ——
    u0 = tanh(sqrt(Xg.^2 + Yg.^2)) .* ...
         cos(m_spiral*angle(Xg+1i*Yg) - sqrt(Xg.^2 + Yg.^2));
    v0 = tanh(sqrt(Xg.^2 + Yg.^2)) .* ...
         sin(m_spiral*angle(Xg+1i*Yg) - sqrt(Xg.^2 + Yg.^2));
    uv0 = [reshape(fft2(u0),1,N), reshape(fft2(v0),1,N)]';

    % —— 求解 PDE —— 
    [t, uvsol] = ode45(@(tt,uvt) rdpde(tt, uvt, K22, d1, d2, beta, n, N), ...
                       tspan, uv0);

    M = numel(t);
    X_all = zeros(M, N, 2);

    % —— 逐时刻恢复物理场并存储 —— 
    for i = 1 : M
        % 频域解拆分并逆傅里叶
        ut = reshape(uvsol(i,       1:N),   n, n);
        vt = reshape(uvsol(i, N+1:2*N),   n, n);
        u_phys = real(ifft2(ut));
        v_phys = real(ifft2(vt));
        % 展平并存
        X_all(i, :, 1) = u_phys(:)';
        X_all(i, :, 2) = v_phys(:)';
    end

end

function rhs = rdpde(~, uvt, K22, d1, d2, beta, n, N)
    ut = reshape(uvt(1:N),   n, n);
    vt = reshape(uvt(N+1:end), n, n);
    u  = real(ifft2(ut));
    v  = real(ifft2(vt));

    % 反应项
    u3   = u.^3;
    v3   = v.^3;
    u2v  = u.^2 .* v;
    uv2  = u .* v.^2;

    utrhs = reshape(fft2(u - u3 - uv2 + beta*(u2v + v3)), N, 1);
    vtrhs = reshape(fft2(v - u2v - v3 - beta*(u3 + uv2)), N, 1);

    % 扩散 + 反应
    rhs = [ -d1 * K22 .* uvt(1:N) + utrhs;
            -d2 * K22 .* uvt(N+1:end) + vtrhs ];
end
