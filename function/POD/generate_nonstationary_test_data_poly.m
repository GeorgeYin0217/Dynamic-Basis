function [X, coords] = generate_nonstationary_test_data_poly(m, n, k,L)
%GENERATE_NONSTATIONARY_TEST_DATA Generate a non-stationary tensor dataset without sine functions
%   [X, coords] = generate_nonstationary_test_data(m, n, k)
%   generates a 3D tensor X of size m x n x k, and coords an n x 2 grid.

% Time vector
 t = linspace(0, 1, m)';  % m-by-1

% Spatial coordinates: uniform grid in 2D domain
 nx = ceil(sqrt(n)); ny = ceil(n / nx);
 [xg, yg] = meshgrid(linspace(-0.1,L+0.01,nx), linspace(-0.1,L+0.01,ny));
 coords_full = [xg(:), yg(:)];
 coords = coords_full(1:n, :);  % n-by-2

% Preallocate tensor
 X = zeros(m, n, k);

% Noise level
 noise_level = 0.05;

% Generate non-stationary fields without trigonometric functions
 for j = 1:k
     % Spatial mode: Gaussian blob with random center and width
     center = rand(1,2);
     width = 0.1 + 0.2*rand;
     diff = coords - center;
     spatial_mode = exp(-sum(diff.^2,2)/(2*width^2));  % n-by-1

     % Time-varying amplitude: polynomial trend with exponential decay
     alpha = 1 + j*0.5;      % polynomial coefficient
     beta  = 0.3 + 0.4*rand;  % decay rate
     amp_poly = 1 + alpha*t + 0.8*(t.^2);
     amp_decay = exp(-beta * t);
     amplitude = amp_poly .* amp_decay;  % m-by-1

     % Fill tensor for this field dimension
     X(:,:,j) = amplitude * spatial_mode';  % m-by-n
 end

% Add small Gaussian noise for realism
 X = X + noise_level * randn(size(X));
end
