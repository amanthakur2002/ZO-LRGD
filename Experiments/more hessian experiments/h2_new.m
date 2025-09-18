% ZO-GD vs ZO-LRGD (rank r) on f(theta) = theta' * H * theta, H ∈ R^{2x2} (SPD)
% Noisy oracle with E[ξ]=0 and Var(ξ) ≤ sigma2_bound.
% ZO-GD: continue updates but STOP counting oracle calls after first-hit (using true gradient for check).
% ZO-LRGD: continue updates AND continue counting after first-hit (true projected gradient only for first-hit check).

clear; close all; clc;

% ---------- problem (2D) ----------
p = 2;
H = diag([100, 10]);               % SPD
f_true = @(th) th.'*H*th;          % true (noise-free) objective

% ---------- noise model: E[ξ]=0, Var(ξ) ≤ sigma2_bound ----------
sigma2_bound = 1.1;                % variance upper bound
sigma2_req   = 0.5;                % requested variance (clipped by bound)
noise_kind   = 'rademacher';          % 'gaussian' | 'uniform' | 'rademacher'
noise = @() local_zero_mean_bounded_noise(sigma2_bound, sigma2_req, noise_kind);

% Noisy oracle used ONLY for finite-difference estimates (not for plots/checks)
f_noisy = @(th) f_true(th) + noise();

% central finite-difference gradient estimators
cd_grad_noisy = @(th,h) local_cd_grad(f_noisy, th, h);   % counted
cd_grad_true  = @(th,h) local_cd_grad(f_true,  th, h);   % NOT counted (check only)

% directional derivative helpers (for LRGD)
dir_noisy = @(th,h,u) local_dir_deriv(f_noisy, th, h, u); % counted
dir_true  = @(th,h,u) local_dir_deriv(f_true,  th, h, u); % NOT counted (check only)

% ---------- hyperparameters ----------
alpha   = 1e-3;                    % stable for this quadratic
Tmax    = 10000;                    % max steps
h       = 1e-1;                    % FD step
epsilon = 0.1;                     
thr     = sqrt(0.2 * epsilon);     % <= your earlier convention

theta0  = [0.50; 0.50];

% ---------- ZO-GD trajectory; counting stops after first-hit ----------
TH = zeros(p, Tmax+1); TH(:,1) = theta0;

calls_gd_total        = 0;         % total counted calls
final_oracle_call_gd  = 0;         % first-hit snapshot
count_on_gd           = true;      % count only until first-hit
per_iter_calls_gd     = zeros(Tmax,1);
k_gd = 0;

for k = 1:Tmax
    % noisy FD gradient (uses 2p oracle calls; we may or may not count it)
    gk = cd_grad_noisy(TH(:,k), h);

    if count_on_gd
        calls_gd_total       = calls_gd_total + 2*p;
        per_iter_calls_gd(k) = 2*p;
    else
        per_iter_calls_gd(k) = 0;  % keep updating but don't count
    end

    % ---- stopping check with TRUE (noise-free) gradient; not counted ----
    g_true = cd_grad_true(TH(:,k), h);
    if count_on_gd && (norm(g_true) <= thr)
        final_oracle_call_gd = calls_gd_total;  % snapshot first-hit
        count_on_gd = false;                    % freeze the counter
        % keep updating to Tmax for apples-to-apples trajectories
    end

    % update
    TH(:,k+1) = TH(:,k) - alpha * gk;
    k_gd = k;
end
TH = TH(:, 1:(k_gd+1));

% ---------- ZO-LRGD (rank-r); keep counting after first-hit ----------
r = 1;                         % r=1 low-rank; r=2 ≡ ZO-GD in 2D
U = eye(p, r);                 % orthonormal basis

TH_lr = zeros(p, Tmax+1); TH_lr(:,1) = theta0;
calls_lr_total       = 0;      % total calls across whole run
final_oracle_call_lr = 0;      % first-hit snapshot
per_iter_calls_lr    = zeros(Tmax,1);
k_lr = 0;

for k = 1:Tmax
    % directional derivatives (noisy, counted)
    d = zeros(r,1);
    for j = 1:r
        uj = U(:,j);
        d(j) = dir_noisy(TH_lr(:,k), h, uj);
    end
    calls_lr_total       = calls_lr_total + 2*r;
    per_iter_calls_lr(k) = 2*r;

    proj_grad = U * d;

    % ---- first-hit check using TRUE projected gradient; not counted ----
    if final_oracle_call_lr == 0
        d_true = zeros(r,1);
        for j = 1:r
            uj = U(:,j);
            d_true(j) = dir_true(TH_lr(:,k), h, uj);
        end
        proj_grad_true = U * d_true;
        if norm(proj_grad_true) <= thr
            final_oracle_call_lr = calls_lr_total;   % snapshot only
            % keep updating & counting
        end
    end

    TH_lr(:,k+1) = TH_lr(:,k) - alpha * proj_grad;
    k_lr = k;
end
TH_lr = TH_lr(:, 1:(k_lr+1));

% ---------- function values & oracle-call axes ----------
fvals_gd = arrayfun(@(i) f_true(TH(:,i)),    1:size(TH,   2))';
fvals_lr = arrayfun(@(i) f_true(TH_lr(:,i)), 1:size(TH_lr,2))';

cum_calls_gd = [0; cumsum(per_iter_calls_gd(1:k_gd))];
cum_calls_lr = [0; cumsum(per_iter_calls_lr(1:k_lr))];

% ---------- reports ----------
fprintf('Zero-mean noise with Var(ξ) ≤ %.3g, kind=%s (requested %.3g)\n', sigma2_bound, noise_kind, sigma2_req);
fprintf('Threshold (true-grad check): ||g|| <= %.4g\n', thr);
fprintf('ZO-GD (p=%d): updates=%d, counted evals(total)=%d, first-hit calls=%d\n', ...
        p, k_gd, calls_gd_total, max(final_oracle_call_gd,0));
fprintf('ZO-LRGD (r=%d): updates=%d, counted evals(total)=%d, first-hit calls=%d\n', ...
        r, k_lr, calls_lr_total, max(final_oracle_call_lr,0));

% ================== 2D CONTOUR PLOT WITH TRAJECTORIES ==================
all_pts = [TH, TH_lr];
m = 1.15 * max(1, max(abs(all_pts), [], 'all'));
x = linspace(-m, m, 500); y = x; [X, Y] = meshgrid(x, y);
F = H(1,1)*X.^2 + (H(1,2)+H(2,1))*X.*Y + H(2,2)*Y.^2;

figure('Name','Contour with Trajectories'); hold on; grid on; axis equal;
contour(X, Y, F, 30, 'LineWidth', 1.0);
plot(0, 0, 'kp', 'MarkerSize', 12, 'MarkerFaceColor', 'k');
plot(TH(1,:),    TH(2,:),    '-o', 'LineWidth', 2.0, 'MarkerSize', 3, 'DisplayName', 'ZO-GD');
plot(TH_lr(1,:), TH_lr(2,:), '-s', 'LineWidth', 1.5, 'MarkerSize', 3, 'DisplayName', sprintf('ZO-LRGD (r=%d)', r));
scatter(TH(1,1),    TH(2,1),    50, 'filled', 'MarkerFaceColor', [0.2 0.6 1], 'DisplayName', 'start GD');
scatter(TH_lr(1,1), TH_lr(2,1), 50, 'filled', 'MarkerFaceColor', [1.0 0.6 0.2], 'DisplayName', 'start LRGD');
scatter(TH(1,end),  TH(2,end),  60, 'd', 'filled', 'MarkerFaceColor', [0.1 0.2 0.8], 'DisplayName', 'end GD');
scatter(TH_lr(1,end),TH_lr(2,end),60, 'd', 'filled', 'MarkerFaceColor', [0.8 0.2 0.1], 'DisplayName', 'end LRGD');
xlabel('\theta_1'); ylabel('\theta_2');
title('Contour of true f(\theta)=\theta^T H \theta (GD counter stops after first-hit)');
legend('Location','best');

% ================== f(θ_k) vs iterations ==================
figure('Name','f vs Iterations'); hold on; grid on;
semilogy(0:k_gd, fvals_gd, '-', 'LineWidth', 2.0, 'DisplayName','ZO-GD');
semilogy(0:k_lr, fvals_lr, '-', 'LineWidth', 1.5, 'DisplayName',sprintf('ZO-LRGD r=%d',r));
xlabel('iteration'); ylabel('f(\theta_k)'); title('Function Value vs Iterations'); legend('Location','northeast');

% ================== f(θ_k) vs counted oracle calls ==================
figure('Name','f vs Oracle Calls'); hold on; grid on;
semilogy(cum_calls_gd, fvals_gd(1:numel(cum_calls_gd)), '-', 'LineWidth', 2.0, 'DisplayName','ZO-GD (count stopped)');
semilogy(cum_calls_lr, fvals_lr(1:numel(cum_calls_lr)), '-', 'LineWidth', 1.5, 'DisplayName',sprintf('ZO-LRGD r=%d',r));
xlabel('oracle calls (counted)'); ylabel('f(\theta_k)'); title('Function Value vs Counted Oracle Calls'); legend('Location','northeast');

% ================== 3D surface f(theta1,theta2) with trajectories ==================
figure('Name','Surface f(\theta) with Trajectories'); hold on; grid on;
surf(X, Y, F, 'EdgeColor','none', 'FaceAlpha', 0.95);  % TRUE surface
colormap(turbo(256)); shading interp; 
cb = colorbar; ylabel(cb,'f(\theta)');

% Overlay trajectories in 3D using TRUE f-values along z
plot3(TH(1,:),    TH(2,:),    fvals_gd, '-o', 'LineWidth', 2.0, 'MarkerSize', 3, ...
      'DisplayName','ZO-GD');
plot3(TH_lr(1,:), TH_lr(2,:), fvals_lr, '-s', 'LineWidth', 1.5, 'MarkerSize', 3, ...
      'DisplayName', sprintf('ZO-LRGD (r=%d)', r));

% Start/end markers lifted to true z
scatter3(TH(1,1),    TH(2,1),    fvals_gd(1),    50, 'filled', 'MarkerFaceColor',[0.2 0.6 1], 'DisplayName','start GD');
scatter3(TH_lr(1,1), TH_lr(2,1), fvals_lr(1),    50, 'filled', 'MarkerFaceColor',[1.0 0.6 0.2], 'DisplayName','start LRGD');
scatter3(TH(1,end),  TH(2,end),  fvals_gd(end),  60, 'd', 'filled', 'MarkerFaceColor',[0.1 0.2 0.8], 'DisplayName','end GD');
scatter3(TH_lr(1,end),TH_lr(2,end),fvals_lr(end),60, 'd', 'filled', 'MarkerFaceColor',[0.8 0.2 0.1], 'DisplayName','end LRGD');

xlabel('\theta_1'); ylabel('\theta_2'); zlabel('f(\theta)');
title('3D: true f(\theta)=\theta^T H \theta with ZO trajectories (zero-mean, variance-bounded noise in FD)');
legend('Location','best'); view([-35 25]); axis tight;



% ---------- local helpers ----------
function g = local_cd_grad(fhandle, th, h)
    p = numel(th);
    g = zeros(p,1);
    for i = 1:p
        ei = zeros(p,1); ei(i) = 1;
        fp = fhandle(th + h*ei);
        fm = fhandle(th - h*ei);
        g(i) = (fp - fm)/(2*h);
    end
end

function d = local_dir_deriv(fhandle, th, h, u)
    d = ( fhandle(th + h*u) - fhandle(th - h*u) )/(2*h);
end

function xi = local_zero_mean_bounded_noise(sigma2_bound, sigma2_req, kind)
    s2 = min(sigma2_req, sigma2_bound);
    switch lower(kind)
        case 'gaussian'
            xi = sqrt(s2) * randn();
        case 'uniform'
            a  = sqrt(3*s2);                 % Var = a^2/3 = s2
            xi = (2*rand()-1) * a;
        case 'rademacher'
            xi = sqrt(s2) * (2*(rand()>=0.5)-1);
        otherwise
            error('unknown noise kind: %s', kind);
    end
end
