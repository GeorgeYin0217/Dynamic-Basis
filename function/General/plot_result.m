function plot_result(T, A, feature_names, idx)
% Plot simulation results
%
% Inputs:
%   T: time vector
%   A: result matrix m*r
%   feature_names: variable names
%   idx: (optional) index vector specifying variables to plot, default all
%        e.g., idx = [1,3,5] plots the 1st, 3rd, 5th variables

    [~, r] = size(A);
    
    % Handle index argument
    if nargin < 4 || isempty(idx)
        idx = 1:r;  % default: all variables
    else
        % Validate index
        if any(idx < 1) || any(idx > r)
            error('Index out of range. Valid variable indices are in 1..%d', r);
        end
        if any(idx ~= round(idx))
            error('Indices must be integers.');
        end
    end
    
    % Data to plot
    A_plot = A(:, idx);
    names_plot = feature_names(idx);
    r_plot = length(idx);
    
    figure('Position', [100, 100, 1200, 800]);
    
    if r_plot <= 6
        % Few variables: time series + (optional) phase portraits
        subplot(2, 1, 1);
        plot(T, A_plot, 'LineWidth', 2);
        xlabel('Time t');
        ylabel('Value');
        % title(['ODE system simulation (' num2str(r_plot) ' selected variables)']);
        legend(names_plot, 'Location', 'best');
        grid on;
        
        % Phase portrait (2D or 3D)
        if r_plot == 2
            subplot(2, 1, 2);
            plot(A_plot(:,1), A_plot(:,2), 'b-', 'LineWidth', 2);
            xlabel(names_plot{1});
            ylabel(names_plot{2});
            title('Phase Portrait');
            grid on;
        elseif r_plot == 3
            subplot(2, 1, 2);
            plot3(A_plot(:,1), A_plot(:,2), A_plot(:,3), 'b-', 'LineWidth', 2);
            xlabel(names_plot{1});
            ylabel(names_plot{2});
            zlabel(names_plot{3});
            title('3D Phase Portrait');
            grid on;
        end
    else
        % Many variables: plot all in one axes with colors
        % (no per-variable subplots)
        plot(T, A_plot, 'LineWidth', 1.5);
        xlabel('Time t');
        ylabel('Value');
        % Keep a legend; place it outside to reduce clutter
        try
            legend(names_plot, 'Location', 'eastoutside');
        catch
            legend(names_plot, 'Location', 'best');
        end
        grid on;
        % title(['ODE system simulation (' num2str(r_plot) ' variables)']);
    end
    
    % % If needed, show selection summary (kept commented to preserve behavior)
    % if length(idx) < r
    %     idx_str = ['[' num2str(idx) ']'];
    %     sgtitle(['ODE system simulation - selected variables ' idx_str ...
    %         ' (total ' num2str(r) ' variables)'], 'FontSize', 16);
    % else
    %     sgtitle(['ODE system simulation (' num2str(r_plot) ' variables)'], 'FontSize', 16);
    % end
end
