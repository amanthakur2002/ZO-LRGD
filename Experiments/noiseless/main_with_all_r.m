%This is working fine choose any value of r to make a low rank G matrix and
%then plots the function value w.r.t oracle calls for different assumed low
%rank values that shows the convergence easily and plots an table that
%shows the oracle calls required for corresponding rank r
% clear all; close all; clc; rng(0);

%% Least squares cost
f = @(X,Y,theta) norm(X*theta - Y, 2).^2;

%% Synthetic data (fixed, planted rank r_data = 40)
n = 10;                    % NOTE: rank(X) <= min(n,p,r_data) = 10 here
p = 50;
r_data = 10;               % planted factor size (kept fixed)
U = randn(n, r_data);
V = randn(p, r_data);
X = U * V';
theta_true = ones(p,1);
Y_clean = X * theta_true;
Y_noise = Y_clean + sqrt(0.1) * randn(n,1);   % Gaussian noise (column)

theta_initial = randn(p,1);
epsilon = 0.1;

%% Smoothness & step size
L = 2 * norm(X'*X, 2);
step_size = 1 / (1 * L);
maxiter = 100000;

%% Baseline: Zeroth-order GD (uses your gd_fine)
[final_oracle_call_zgd, oracle_call_zgd, f_values_gd_fine, theta_gd_fine, C_gd] = ...
    gd_fine(n, p, step_size, X, Y_noise, epsilon, theta_initial, f, maxiter);

%% Run ZO-LRGD on the SAME data for multiple r
r_values = unique([2,4,6,8,10,20,p]);     % include planted 40 and full p
r_values = r_values(r_values <= p);       % guard r <= p
num_r = numel(r_values);

Fvals_LRGD    = cell(num_r,1);
CumCallsLRGD  = cell(num_r,1);
LabelsLRGD    = strings(num_r,1);
FinalCallsLRGD = zeros(num_r,1);          % <--- store final oracle calls

for idx = 1:num_r
    r = r_values(idx);
    theta_pick = randn(p, r);  % seeds for building G/H (uncounted)
    [final_oracle_call_zlrgd, oracle_call_zlrgd, ~, ~, ~, ~, ~, ~, ...
        f_values_zolrgd, ~, C_lrgd] = ...
        zolrgd(step_size, p, r, X, Y_noise, L, epsilon, theta_initial, theta_pick, f, maxiter);

    Fvals_LRGD{idx}    = f_values_zolrgd;
    CumCallsLRGD{idx}  = [0; cumsum(C_lrgd)];   % start at 0 so (0,f(theta0)) is plotted
    LabelsLRGD(idx)    = "ZO-LRGD (r=" + string(r) + ")";
    FinalCallsLRGD(idx)= final_oracle_call_zlrgd;  % <--- record final calls
end

%% Cumulative calls for ZO-GD
cum_calls_gd = [0; cumsum(C_gd)];

%% Plot: f vs iterations (staggered markers repeated)
figure; hold on; grid on;

% Define markers (cycled if more curves than markers)
markers = {'o','s','d','^','v','>','<','p','h','x','+'};

numPoints = numel(f_values_gd_fine);

% ZO-GD baseline (treat as first curve)
semilogy(0:numPoints-1, f_values_gd_fine, '-', ...
    'LineWidth', 2.0, 'Marker', markers{1}, ...
    'MarkerIndices', 1:8:numPoints, ...  % every 8th point starting at 1
    'DisplayName', 'ZO-GD');

% ZO-LRGD variants
for idx = 1:num_r
    m = markers{mod(idx, numel(markers)) + 1};
    offset = idx + 1;   % shift each curve's starting index
    semilogy(0:numel(Fvals_LRGD{idx})-1, Fvals_LRGD{idx}, '-', ...
        'LineWidth', 1.2, 'Marker', m, ...
        'MarkerIndices', offset:8:numel(Fvals_LRGD{idx}), ...
        'DisplayName', LabelsLRGD(idx));
end

set(gca, 'YScale', 'log');
xlabel('Iterations');
ylabel('Function Value');
title(sprintf('f vs Iterations (synthetic data fixed at r_{data}=%d)', r_data));
legend('Location','best'); hold off;
%% Plot: f vs ORACLE CALLS
figure; hold on; grid on;
semilogy(cum_calls_gd, f_values_gd_fine, '-', ...
    'LineWidth', 2.0, 'DisplayName', 'ZO-GD');
for idx = 1:num_r
    semilogy(CumCallsLRGD{idx}, Fvals_LRGD{idx}, '-', ...
        'LineWidth', 1.2, 'DisplayName', LabelsLRGD(idx));
end
set(gca, 'YScale', 'log');
xlabel('Oracle Calls');
ylabel('Function Value');
title(sprintf('f vs Oracle Calls (synthetic data fixed at r_{data}=%d)', r_data));
legend('Location','best'); hold off;

%% === Table: Oracle calls required for each r (plus ZO-GD baseline) ===
Methods = ["ZO-GD"; repmat("ZO-LRGD", num_r, 1)];
Rcol    = [p; r_values(:)];                       % treat ZO-GD as r=p for display
FinalCalls = [final_oracle_call_zgd; FinalCallsLRGD(:)];

T_results = table(Methods, Rcol, FinalCalls, ...
    'VariableNames', {'Method','r_value','FinalOracleCalls'});

disp('=== Oracle calls required to reach the stopping criterion ===');
disp(T_results);

