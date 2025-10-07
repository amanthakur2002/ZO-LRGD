clear all; close all; clc; rng(0);

%% === USER PARAMETERS ===
num_runs = 200;  % Number of times to run with same initial conditions (CHANGE THIS)

%% Least squares cost (CLEAN)
f = @(X,Y,theta) norm(X*theta - Y, 2).^2;

%% === NOISY ORACLE WRAPPER (do this in main) ===
sigma2_bound = 1e-1;                           % Var(n) <= sigma2_bound
% We'll create noise function inside each run to ensure independence
%% Synthetic data (fixed, planted rank r_data = 5)
n = 10;                    % NOTE: rank(X) <= min(n,p,r_data) = 10 here
p = 50;
r_data = 10;                % planted factor size (kept fixed)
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
maxiter = 1000;

%% Initialize storage for multiple runs
r_values = unique([2,4,6,8,10,20,p]);     % include full p
r_values = r_values(r_values <= p);       % guard r <= p
num_r = numel(r_values);

% Storage for all runs
all_runs_ZGD = cell(num_runs, 1);
all_runs_LRGD = cell(num_runs, num_r);
all_oracle_calls_ZGD = zeros(num_runs, 1);
all_oracle_calls_LRGD = zeros(num_runs, num_r);

fprintf('Running %d iterations with same initial conditions...\n', num_runs);

%% Run multiple times with same initial conditions
for run = 1:num_runs
    fprintf('Run %d/%d\n', run, num_runs);
    
    %% Baseline: Zeroth-order GD  --- create fresh noisy function for each run
    rng(100000 + run);  % Unique base seed for this run for ZGD
    noise_zgd = @() sqrt(sigma2_bound) * randn(1);     % Fresh noise function for ZGD
    F_noisy_zgd = @(X,Y,theta) f(X,Y,theta) + noise_zgd(); % F(θ;ξ) = f(θ) + n
    
    [final_oracle_call_zgd, oracle_call_zgd, f_values_gd_fine, theta_gd_fine, C_gd] = ...
        noisy_gd_fine(n, p, step_size, X, Y_noise, epsilon, theta_initial, F_noisy_zgd, maxiter);
    
    % Store results
    all_runs_ZGD{run} = f_values_gd_fine;
    all_oracle_calls_ZGD(run) = final_oracle_call_zgd;
    
    %% Run ZO-LRGD on the SAME data for multiple r  --- separate noise for each r
    for idx = 1:num_r
        r = r_values(idx);
        
        % Create completely independent random state for this (run, r) combination
        base_seed = 500000 + run * 1000 + idx * 100;
        rng(base_seed);
        
        % Fresh noise function for this specific (run, r) combination
        noise_lrgd = @() sqrt(sigma2_bound) * randn(1);
        F_noisy_lrgd = @(X,Y,theta) f(X,Y,theta) + noise_lrgd();
        
        % Generate theta_pick with this specific seed
        theta_pick = randn(p, r);  % seeds for building G/H (uncounted)
        
        [final_oracle_call_zlrgd, oracle_call_zlrgd, ~, ~, ~, ~, ~, ~, ...
            f_values_zolrgd, ~, C_lrgd] = ...
            noisy_zolrgd(step_size, p, r, X, Y_noise, L, epsilon, theta_initial, theta_pick, F_noisy_lrgd, maxiter);
        
        % Store results
        all_runs_LRGD{run, idx} = f_values_zolrgd;
        all_oracle_calls_LRGD(run, idx) = final_oracle_call_zlrgd;
        
        % Debug output to verify we're getting different oracle calls
        if run <= 3
            fprintf('  Run %d, r=%d: %d oracle calls\n', run, r, final_oracle_call_zlrgd);
        end
    end
end

%% Average the results across all runs
fprintf('Computing averages across %d runs...\n', num_runs);

% Find maximum length for ZGD across all runs
max_len_ZGD = max(cellfun(@length, all_runs_ZGD));
% Pad shorter sequences with their last value and average
f_values_gd_averaged = zeros(max_len_ZGD, 1);
valid_runs_ZGD = zeros(max_len_ZGD, 1);

for i = 1:max_len_ZGD
    sum_val = 0;
    count_val = 0;
    for run = 1:num_runs
        if i <= length(all_runs_ZGD{run})
            sum_val = sum_val + all_runs_ZGD{run}(i);
            count_val = count_val + 1;
        else
            % Pad with last available value
            sum_val = sum_val + all_runs_ZGD{run}(end);
            count_val = count_val + 1;
        end
    end
    f_values_gd_averaged(i) = sum_val / count_val;
    valid_runs_ZGD(i) = count_val;
end

% Average oracle calls for ZGD
avg_oracle_calls_ZGD = mean(all_oracle_calls_ZGD);

% Average LRGD results
Fvals_LRGD_averaged = cell(num_r, 1);
avg_oracle_calls_LRGD = zeros(num_r, 1);
LabelsLRGD = strings(num_r, 1);

for idx = 1:num_r
    r = r_values(idx);
    LabelsLRGD(idx) = "ZO-LRGD (r=" + string(r) + ")";
    
    % Find maximum length for this r across all runs
    current_runs = all_runs_LRGD(:, idx);
    max_len_r = max(cellfun(@length, current_runs));
    
    % Average function values
    f_values_r_averaged = zeros(max_len_r, 1);
    for i = 1:max_len_r
        sum_val = 0;
        count_val = 0;
        for run = 1:num_runs
            if i <= length(current_runs{run})
                sum_val = sum_val + current_runs{run}(i);
                count_val = count_val + 1;
            else
                % Pad with last available value
                sum_val = sum_val + current_runs{run}(end);
                count_val = count_val + 1;
            end
        end
        f_values_r_averaged(i) = sum_val / count_val;
    end
    
    Fvals_LRGD_averaged{idx} = f_values_r_averaged;
    avg_oracle_calls_LRGD(idx) = mean(all_oracle_calls_LRGD(:, idx));
end

%% Compute cumulative calls for plotting (using averages)
% For ZGD: 2p calls per iteration
cum_calls_gd_avg = [0; cumsum(2*p * ones(length(f_values_gd_averaged)-1, 1))];

% For LRGD: 2r calls per iteration
CumCallsLRGD_avg = cell(num_r, 1);
for idx = 1:num_r
    r = r_values(idx);
    calls_per_iter = 2*r * ones(length(Fvals_LRGD_averaged{idx})-1, 1);
    CumCallsLRGD_avg{idx} = [0; cumsum(calls_per_iter)];
end

%% Plot: f vs iterations (log-y) - AVERAGED
figure; hold on; grid on;
semilogy(0:numel(f_values_gd_averaged)-1, f_values_gd_averaged, '-', ...
    'LineWidth', 2.0, 'DisplayName', sprintf('ZO-GD (avg over %d runs)', num_runs));
for idx = 1:num_r
    semilogy(0:numel(Fvals_LRGD_averaged{idx})-1, Fvals_LRGD_averaged{idx}, '-', ...
        'LineWidth', 1.2, 'DisplayName', sprintf('%s (avg over %d runs)', LabelsLRGD(idx), num_runs));
end
set(gca, 'YScale', 'log');
xlabel('Iterations (including initial point at 0)');
ylabel('Average Noisy Function Value');
title(sprintf('f vs Iterations - Averaged over %d runs (synthetic data fixed at r_{data}=%d)', num_runs, r_data));
legend('Location','best'); hold off;

%% Plot: f vs ORACLE CALLS (log-y) - AVERAGED
figure; hold on; grid on;
semilogy(cum_calls_gd_avg, f_values_gd_averaged, '-', ...
    'LineWidth', 2.0, 'DisplayName', sprintf('ZO-GD (avg over %d runs)', num_runs));
for idx = 1:num_r
    semilogy(CumCallsLRGD_avg{idx}, Fvals_LRGD_averaged{idx}, '-', ...
        'LineWidth', 1.2, 'DisplayName', sprintf('%s (avg over %d runs)', LabelsLRGD(idx), num_runs));
end
set(gca, 'YScale', 'log');
xlabel('Oracle Calls');
ylabel('Average Noisy Function Value');
title(sprintf('f vs Oracle Calls - Averaged over %d runs (synthetic data fixed at r_{data}=%d)', num_runs, r_data));
legend('Location','best'); hold off;

%% Table: Average oracle calls required for each r (plus ZO-GD baseline)
Methods = ["ZO-GD"; repmat("ZO-LRGD", num_r, 1)];
Rcol = [p; r_values(:)];                       % treat ZO-GD as r=p for display
AvgFinalCalls = [avg_oracle_calls_ZGD; avg_oracle_calls_LRGD(:)];

T_results = table(Methods, Rcol, AvgFinalCalls, ...
    'VariableNames', {'Method','r_value','AvgOracleCalls'});
disp('=== Average oracle calls required to reach the stopping criterion ===');
disp(T_results);


function [final_oracle_call, oracle_call_zgd, f_values_gd, theta, C_gd] = ...
    noisy_gd_fine(n, p, step_size, X, Y, epsilon, theta_initial, f, maxiter)
% Zeroth-Order GD with noisy oracle F(theta;xi)=f(theta)+noise
% Counts each function evaluation in central differences (2 per coord per iter).
% Note: f is already the noisy function F_noisy passed from main

    theta = theta_initial;
    h = 0.05;              % finite-diff radius
    oracle_call_zgd = 0;

    % Log f at 0 oracle calls
    f_values_gd = f(X, Y, theta);  % f is already noisy
    C_gd = [];                     % per-iteration oracle calls

    it = 0;
    while it < maxiter
        % central-diff gradient (coordinate-wise)
        grad = zeros(p,1);
        I = eye(p);
        for k = 1:p
            tp = theta + h * I(:,k);
            tm = theta - h * I(:,k);
            fp = f(X, Y, tp);                 % noisy eval
            fm = f(X, Y, tm);                 % noisy eval
            grad(k) = (fp - fm) / (2*h);
        end
        oracle_call_zgd = oracle_call_zgd + 2*p;

        if norm(grad) <= 0.5*epsilon
            final_oracle_call = oracle_call_zgd;
            break;
        end

        theta = theta - step_size * grad;

        it = it + 1;
        f_values_gd(end+1,1) = f(X, Y, theta); %#ok<AGROW>
        C_gd(end+1,1) = 2*p;                   %#ok<AGROW>
    end

    if it == maxiter
        final_oracle_call = oracle_call_zgd;   % exact count
    end
end


function [final_oracle_call, oracle_call_zlrgd, count_true, G, kappa, H, mu, step_size_lrgd, ...
          f_values_zolrgd_true, theta_true_zolrgd, C_lrgd] = ...
    noisy_zolrgd(step_size_lrgd, p, r, X, Y, L, epsilon, theta_initial, theta_pick, f, maxiter)
% Zeroth-Order Low-Rank GD (projected) with noisy oracle F(theta;xi)=f(theta)+noise
% Uses ALL r subspace directions per iter (2r calls/iter). Subspace discovery uncounted.
% Note: f is already the noisy function F_noisy passed from main

    % ---------- Build G (UNCOUNTED) ----------
    delta_t = 1e-3;
    basis   = eye(p);
    G = zeros(p, r);
    for j = 1:r
        theta_samp = theta_pick(:, j);
        g = zeros(p,1);
        for k = 1:p
            tp = theta_samp + delta_t * basis(:, k);
            tm = theta_samp - delta_t * basis(:, k);
            % use clean f here for subspace stability
            fp = norm(X*tp - Y, 2).^2;  % clean function
            fm = norm(X*tm - Y, 2).^2;  % clean function
            g(k) = (fp - fm) / (2*delta_t);
        end
        ng = norm(g);
        if ng > 1e-12, g = g / ng; end
        G(:, j) = g;
    end
    G = G / max(1, max(abs(G(:))));

    % ---------- Subspace H ----------
    [U_svd, S_svd, ~] = svd(G, 'econ');
    svals = diag(S_svd);
    if r > numel(svals), error('r exceeds rank(G).'); end
    kappa = svals(1) / max(svals(r), eps);
    H = U_svd(:,1:r);

    % ---------- Constant probe step (no decay) ----------
    L_f = 2 * (norm(X)^2);
    mu = 0.05;             % was ~1e-2 from L_f; 0.03–0.1 works well typically
    %mu  = min(1e-2, 0.1 / max(1, L_f));

    % ---------- Init ----------
    theta_true_zolrgd      = theta_initial;
    f_values_zolrgd_true   = f(X, Y, theta_true_zolrgd);  % noisy value at 0 calls
    C_lrgd                 = [];
    count_true             = 0;
    oracle_call_zlrgd      = 0;
    final_oracle_call      = 0;

    it = 0;
    while it < maxiter
        % projected gradient via central differences along H (cost = 2r)
        proj_grad = zeros(p,1);
        for j = 1:r
            hj = H(:, j);
            tp = theta_true_zolrgd + mu * hj;
            tm = theta_true_zolrgd - mu * hj;
            fp = f(X, Y, tp);                % noisy eval
            fm = f(X, Y, tm);                % noisy eval
            dj = (fp - fm) / (2*mu);
            proj_grad = proj_grad + dj * hj;
        end
        oracle_call_zlrgd = oracle_call_zlrgd + 2*r;

        if norm(proj_grad) <= 0.5 * epsilon
            final_oracle_call = oracle_call_zlrgd;
            break;
        end

        theta_true_zolrgd = theta_true_zolrgd - step_size_lrgd * proj_grad;

        it = it + 1;
        f_values_zolrgd_true(end+1,1) = f(X, Y, theta_true_zolrgd); 
        C_lrgd(end+1,1)               = 2*r;                        
    end

    if final_oracle_call == 0
        final_oracle_call = oracle_call_zlrgd;   % exact count
    end

    step_size_lrgd = step_size_lrgd;
end