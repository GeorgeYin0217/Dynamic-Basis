function [X, coords] = generate_nonstationary_test_data_heat(m, n, k)
%GENERATE_NONSTATIONARY_TEST_DATA Generate physically meaningful non-stationary PDE data
%   Solves a 2D heat equation with time-varying diffusion coefficient
%   for k independent fields on an m x n grid (flattened), returns
%   X (m x n x k) and coords (n x 2) spatial coordinates.

% Spatial grid: square grid of sqrt(n) x sqrt(n)
nx = ceil(sqrt(n)); ny = ceil(n/nx);
[xg, yg] = meshgrid(linspace(0,1,nx), linspace(0,1,ny));
coords_full = [xg(:), yg(:)];
coords = coords_full(1:n, :);    % n x 2

% Time discretization
T = 1;             % total time
dt = T/(m-1);      % time step

% Preallocate tensor
X = zeros(m, n, k);

% Finite difference parameters for 2D heat equation on unit square
dx = 1/(nx-1); dy = 1/(ny-1);

% Laplace operator stencil coefficients

for j = 1:k
    % Initial condition: Gaussian hill at random center
    center = rand(1,2);
    width = 0.1 + 0.2*rand;
    dist2 = (xg-center(1)).^2 + (yg-center(2)).^2;
    U = exp(-dist2/(2*width^2));  % ny x nx

    % Time-varying diffusion coefficient: increases linearly
    D0 = 0.01 + 0.02*j;
    D = @(t) D0*(1 + 0.5*t/T);

    % Flatten initial field
    X(1,:,j) = U(:)';
    % Time stepping
    for ti = 2:m
        t = (ti-1)*dt;
        % Compute Laplacian
        Uxx = zeros(size(U)); Uyy = zeros(size(U));
        Uxx(:,2:end-1) = (U(:,3:end) - 2*U(:,2:end-1) + U(:,1:end-2))/dx^2;
        Uyy(2:end-1,:) = (U(3:end,:) - 2*U(2:end-1,:) + U(1:end-2,:))/dy^2;
        lap = Uxx + Uyy;
        % Explicit Euler step
        U = U + dt*D(t)*lap;
        % Zero Dirichlet boundary
        U(1,:)=0; U(end,:)=0; U(:,1)=0; U(:,end)=0;
        X(ti,:,j) = U(:)';
    end
end
end
