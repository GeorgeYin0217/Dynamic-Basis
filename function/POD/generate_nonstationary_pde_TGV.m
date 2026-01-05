function [X, coords] = generate_nonstationary_pde_TGV(m, Nx, Ny, nu,L, Ttot)
%GENERATE_NONSTATIONARY_PDE_TGV Generate non-stationary Taylor-Green vortex data
%   [X, coords] = generate_nonstationary_pde_TGV(m, Nx, Ny, nu, Ttot)
%
% Inputs:
%   m    - number of time steps
%   Nx   - number of grid points in x-direction
%   Ny   - number of grid points in y-direction
%   nu   - kinematic viscosity
%   Ttot - total evolution time
%
% Outputs:
%   X      - m × (Nx*Ny) × 3 data tensor [u, v, p]
%   coords - (Nx*Ny) × 2 spatial coordinate matrix [x, y]

% Domain and wave number
k = 1;

% Time vector
t = linspace(0, Ttot, m)';

% Generate spatial grid and coordinates
[xg, yg] = meshgrid(linspace(-pi, L+pi, Nx), linspace(-pi, L+pi, Ny));
coords = [xg(:), yg(:)];
n = Nx * Ny;

% Preallocate output tensor
X = zeros(m, n, 3);

% Loop over time to build non-stationary fields
for it = 1:m
    tt = t(it);
    % Time-varying amplitude for non-stationarity
    U0 = 100 + 0.5 * sin(2*pi * tt / Ttot);
    
    % Exponential decay factors
    decay_u = exp(-2 * nu * tt);
    decay_p = exp(-4 * nu * tt);
    
    % Velocity components and pressure
    u = U0 * sin(k*xg) .* cos(k*yg) * decay_u;
    v = -U0 * cos(k*xg) .* sin(k*yg) * decay_u;
    p = - (U0^2)/4 * (cos(2*k*xg) + cos(2*k*yg)) * decay_p;
    
    % Store into tensor
    X(it, :, 1) = u(:);
    X(it, :, 2) = v(:);
    X(it, :, 3) = p(:);
end
end
