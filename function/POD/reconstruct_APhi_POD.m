function X_rebuilt_APhi = reconstruct_APhi_POD(data, w_sem)
% RECONSTRUCT_APHI  Reconstruct snapshots using A and Phi factors
%   X_rebuilt_APhi = reconstruct_APhi(data, w_sem)
%   Inputs:
%     data   - struct array of length p, with fields:
%              A (m×r_total), Phi (n*k×r_total), X_mean (1×n×k), X_std (1×n×k)
%     w_sem  - weight vector of length n
%   Output:
%     X_rebuilt_APhi - p×m×n×k array of reconstructed snapshots

p = numel(data);
% infer dimensions
A1 = data(1).A;  [m, ~] = size(A1);
% infer n,k from mean field
mean1 = data(1).X_mean;  % 1×n×k
[~, n, k] = size(mean1);

W_half = sqrt(w_sem(:));  % n×1
X_rebuilt_APhi = zeros(p, m, n, k);

for i = 1:p
    A_i     = data(i).A;      % m×r_total
    Phi_i   = data(i).Phi;    % (n*k)×r_total
    % reconstruct flattened
    X_flat = A_i * Phi_i';    % m×(n*k)
    % reshape and remove weight
    X_i = reshape(X_flat, m, n, k) ./ reshape(W_half, [1, n, 1]);
    % restore scale and mean
    X_i = X_i .* data(i).X_std + data(i).X_mean;
    X_rebuilt_APhi(i, :, :, :) = X_i;
end
end