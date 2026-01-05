function X_rebuilt_HOSVD = reconstruct_HOSVD_POD(data, w_sem)
% RECONSTRUCT_HOSVD  Reconstruct snapshots using HOSVD factors
%   X_rebuilt_HOSVD = reconstruct_HOSVD(data, w_sem)
%   Inputs:
%     data   - struct array of length p, with fields:
%              S (r×r×r), U (m×r), V (n×r), Q (k×r), X_mean (1×n×k), X_std (1×n×k)
%     w_sem  - weight vector of length n
%   Output:
%     X_rebuilt_HOSVD - p×m×n×k array of reconstructed snapshots

p = numel(data);
% infer dimensions
U1 = data(1).U;  [m, r] = size(U1);
mean1 = data(1).X_mean;  [~, n, k] = size(mean1);

W_half = sqrt(w_sem(:));  % n×1
X_rebuilt_HOSVD = zeros(p, m, n, k);

for i = 1:p
    % core and factors
    S_i = data(i).S;  % r×r×r
    U_i = data(i).U;  % m×r
    V_i = data(i).V;  % n×r
    Q_i = data(i).Q;  % k×r
    % reconstruct tensor core
    Tcore = ttensor(tensor(S_i), {U_i, V_i, Q_i});  % m×n×k
    X_i = double(full(Tcore)) ./ reshape(W_half, [1, n, 1]);
    % restore scale and mean
    X_i = X_i .* data(i).X_std + data(i).X_mean;
    X_rebuilt_HOSVD(i, :, :, :) = X_i;
end
end
