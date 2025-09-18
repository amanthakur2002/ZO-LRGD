function [final_oracle_call, oracle_call_zgd, f_values_gd_fine, theta_gd_fine, C_gd] = ...
    gd_fine(n, p, step_size_gd, X, Y_true, epsilon, theta_gd_fine, f, maxiter)
% Zeroth-Order GD with exact oracle counting:
% - Counts ONLY gradient-estimation calls (central diffs) => 2p per iteration.
% - Adds an initial (0, f(theta0)) point for plotting.
%
% Outputs:
%   final_oracle_call : total #calls when stopping criterion first satisfied
%   oracle_call_zgd   : total #calls consumed (same as above if loop stops)
%   f_values_gd_fine  : [f(theta0); f(theta1); ...] (first entry is at 0 calls)
%   theta_gd_fine     : last iterate
%   C_gd              : per-iteration call counts (= 2p for each finished iter)

    delta_t = 1e-1;
    H = eye(p);

    % ---- initial values/logs (plot starts at 0 calls) ----
    f0 = f(X, Y_true, theta_gd_fine);
    f_values_gd_fine = f0;   % first row = f(theta0) at 0 calls
    C_gd = [];               % will fill per finished iteration

    oracle_call_zgd   = 0;   % counts ONLY gradient-estimation calls
    final_oracle_call = 0;

    it = 0;
    while it < maxiter
        % ---- gradient at current theta (this iteration cost = 2p) ----
        grad_gd = zeros(p,1);
        for j = 1:p
            tp = theta_gd_fine + delta_t * H(:,j);
            tm = theta_gd_fine - delta_t * H(:,j);
            fp = f(X, Y_true, tp);    % oracle call, counted by iteration tally
            fm = f(X, Y_true, tm);    % oracle call, counted by iteration tally
            grad_gd(j) = (fp - fm) / (2*delta_t);
        end
        oracle_call_zgd = oracle_call_zgd + 2*p; % EXACTLY 2p this iteration

        % ---- stopping test on THIS gradient ----
        if norm(grad_gd) <= 0.5 * epsilon
            final_oracle_call = oracle_call_zgd;
            break;
        end

        % ---- GD update ----
        theta_gd_fine = theta_gd_fine - step_size_gd * grad_gd;

        % ---- log f at new iterate (for plotting only; NOT counted) ----
        it = it + 1;
        f_values_gd_fine(end+1,1) = f(X, Y_true, theta_gd_fine);
        C_gd(end+1,1) = 2*p;                                     
    end

    % If we exited due to maxiter, still expose total calls
    if final_oracle_call == 0
        final_oracle_call = oracle_call_zgd;
    end
end



