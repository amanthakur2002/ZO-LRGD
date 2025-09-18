% ZO-GD vs ZO-LRGD (r=1) on f(theta) = theta' * H * theta, H = diag(10,1)
% Stopping criterion: stop counting as soon as ||gradient|| <= 0.2*epsilon
clear; close all; clc;

% ---------- problem ----------
H = [10 0; 0 1];
f = @(th) th.'*H*th;   % black-box oracle

% central finite-difference gradient estimator (2D)
cd_grad = @(th,h) [ ...
    ( f(th + h*[1;0]) - f(th - h*[1;0]) )/(2*h) ; ...
    ( f(th + h*[0;1]) - f(th - h*[0;1]) )/(2*h) ...
];

% ---------- hyperparameters ----------
alpha   = 0.02;      % step size (stable since alpha < 1/(2*lambda_max)=1/20=0.05)
Tmax    = 1000;       % maximum number of steps
h       = 1e-3;       % FD step
epsilon = 0.1;        % accuracy parameter
thr     = sqrt(0.2 * epsilon);

theta0  = [1.50; 1.50];

% ---------- ZO-GD trajectory (baseline) ----------
p = 2;
TH = zeros(2, Tmax+1);
TH(:,1) = theta0;

calls_gd_total = 0;         % counts ONLY oracle f(·) evaluations
final_oracle_call_gd = 0;   % snapshot when ||g|| <= 0.2*epsilon
k_gd = 0;                   % #updates actually performed

for k = 1:Tmax
    % zeroth-order gradient at current point (exactly 2p=4 calls)
    gk = cd_grad(TH(:,k), h);
    calls_gd_total = calls_gd_total + 2*p;

    % stopping test on THIS gradient
    if norm(gk) <= thr
        final_oracle_call_gd = calls_gd_total;
        % Do not perform the update; terminate counting & the run.
        break;
    end

    % update and continue
    TH(:,k+1) = TH(:,k) - alpha * gk;
    k_gd = k;
end
TH = TH(:, 1:(k_gd+1));  % trim to actual length

% ---------- ZO-LRGD (rank-1) trajectory ----------
r = 1;

% learn a 1-D subspace direction u once (one-time cost = 2p calls)
u = cd_grad(theta0, h);
calls_lr_total = 2*p;     % count the pre-processing calls
u = u / max(norm(u), eps);  % unit vector

TH_lr = zeros(2, Tmax+1);
TH_lr(:,1) = theta0;

final_oracle_call_lr = 0;  % snapshot when ||proj_grad|| <= 0.2*epsilon
k_lr = 0;                  % #updates actually performed

for k = 1:Tmax
    % directional derivative along u (exactly 2 calls per iter)
    d = ( f(TH_lr(:,k) + h*u) - f(TH_lr(:,k) - h*u) )/(2*h);
    calls_lr_total = calls_lr_total + 2;

    proj_grad = d * u;  % rank-1 projected gradient (norm = |d| since ||u||=1)

    % stopping test on THIS projected gradient
    if norm(proj_grad) <= thr
        final_oracle_call_lr = calls_lr_total;
        % Do not perform the update; terminate counting & the run.
        break;
    end

    % update and continue
    TH_lr(:,k+1) = TH_lr(:,k) - alpha * proj_grad;
    k_lr = k;
end
TH_lr = TH_lr(:, 1:(k_lr+1));  % trim to actual length

% ---------- report counts ----------
fprintf('Stopping threshold: ||grad|| <= sqrt(0.2*epsilon) = %.4g\n', thr);
fprintf('ZO-GD:           updates = %d, function evaluations counted = %d\n', k_gd, calls_gd_total);
if final_oracle_call_gd > 0
    fprintf('                  final_oracle_call (at stop) = %d\n', final_oracle_call_gd);
else
    fprintf('                  (max iter reached without meeting threshold)\n');
end
fprintf('ZO-LRGD (r=%d):  updates = %d, function evaluations counted = %d (includes 4-init)\n', r, k_lr, calls_lr_total);
if final_oracle_call_lr > 0
    fprintf('                  final_oracle_call (at stop) = %d\n', final_oracle_call_lr);
else
    fprintf('                  (max iter reached without meeting threshold)\n');
end

% ---------- contour grid (for visualization) ----------
all_pts = [TH, TH_lr];
m = 1.2 * max(1, max(abs(all_pts), [], 'all'));
x = linspace(-m, m, 400); y = x;
[X,Y] = meshgrid(x,y);
F = H(1,1)*X.^2 + (H(1,2)+H(2,1))*X.*Y + H(2,2)*Y.^2;  % general quadratic

% ---------- plot ----------
figure; hold on; grid on; axis equal;
contour(X, Y, F, 30, 'LineWidth', 1.0);                        % level sets
plot(0, 0, 'kp', 'MarkerSize', 12, 'MarkerFaceColor', 'k');    % minimizer
plot(TH(1,:),    TH(2,:),    '-o', 'LineWidth', 2.0, 'MarkerSize', 3, ...
     'DisplayName', sprintf('ZO-GD (updates=%d, evals=%d)', k_gd, calls_gd_total));
plot(TH_lr(1,:), TH_lr(2,:), '-s', 'LineWidth', 1.5, 'MarkerSize', 3, ...
     'DisplayName', sprintf('ZO-LRGD r=1 (updates=%d, evals=%d)', k_lr, calls_lr_total));
xlabel('\theta_1'); ylabel('\theta_2');
title('ZO-GD vs ZO-LRGD (r=1) on f(\theta)=\theta^T diag(10,1)\theta (with stopping)');
legend('Location','best');

% annotate final counts
txt = sprintf(['Stop thr: ||g|| \\le %.3g\\n' ...
               'ZO-GD:    %d evals (stopped=%s)\\n' ...
               'ZO-LRGD:  %d evals incl. 4-init (stopped=%s)'], ...
               thr, calls_gd_total, tern(final_oracle_call_gd>0,'yes','no'), ...
               calls_lr_total, tern(final_oracle_call_lr>0,'yes','no'));
annotation('textbox',[0.15 0.75 0.36 0.14], 'String', txt, ...
           'FitBoxToText','on', 'BackgroundColor','w');

% ---------- helper ----------
function s = tern(cond, a, b)
    if cond, s = a; else, s = b; end
end
