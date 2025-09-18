% ZO-GD vs ZO-LRGD (rank r) on f(theta) = theta' * H * theta, H ∈ R^{3x3} (SPD)
% Adds: 3D TRAJECTORY PLOT + f vs iterations + f vs oracle calls
% Stopping criterion: stop counting as soon as ||gradient|| <= sqrt(0.2*epsilon)
clear; close all; clc;

% ---------- problem (3D) ----------
p = 3;
H = diag([10, 2, 1]);              % SPD, λ_max = 10
f = @(th) th.'*H*th;               % black-box oracle

% central finite-difference gradient estimator (generic p-D)
cd_grad = @(th,h) local_cd_grad(f, th, h);

% ---------- hyperparameters ----------
alpha   = 2e-4;                    % step size (alpha < 1/(2*λ_max)=1/20=0.05)
Tmax    = 20000;                   % max steps
h       = 1e-1;                    % FD step
epsilon = 0.1;                     % accuracy parameter
thr     = sqrt(0.2 * epsilon);     % stopping threshold

theta0  = [1.50; 1.50; 1.50];

% ---------- ZO-GD trajectory (baseline; 2p calls/iter) ----------
TH = zeros(p, Tmax+1);
TH(:,1) = theta0;

calls_gd_total       = 0;  % counts ONLY oracle f(·) evaluations used for FD
final_oracle_call_gd = 0;  % snapshot when ||g|| <= thr
k_gd = 0;                  % #updates actually performed

for k = 1:Tmax
    % zeroth-order gradient at current point (exactly 2p calls)
    gk = cd_grad(TH(:,k), h);
    calls_gd_total = calls_gd_total + 2*p;

    % stopping test on THIS gradient
    if norm(gk) <= thr
        final_oracle_call_gd = calls_gd_total;
        break; % do not update; terminate
    end

    % update and continue
    TH(:,k+1) = TH(:,k) - alpha * gk;
    k_gd = k;
end
TH = TH(:, 1:(k_gd+1));  % trim

% ---------- ZO-LRGD (rank-r) trajectory; 2r calls/iter ----------
r = 2;                               % try r=1..p; when r=p(=3), it matches ZO-GD exactly
U = eye(p, r);                       % orthonormal basis of dimension r
% [U,~] = qr(randn(p,r),0);            % random r-dim orthonormal subspace

TH_lr = zeros(p, Tmax+1);
TH_lr(:,1) = theta0;

calls_lr_total       = 0;            % per-iteration oracle calls only
final_oracle_call_lr = 0;
k_lr = 0;

for k = 1:Tmax
    % directional derivatives along each subspace vector (2r calls)
    d = zeros(r,1);
    for j = 1:r
        uj = U(:,j);
        d(j) = ( f(TH_lr(:,k) + h*uj) - f(TH_lr(:,k) - h*uj) )/(2*h);
    end
    calls_lr_total = calls_lr_total + 2*r;

    % projected gradient in R^p
    proj_grad = U * d;               % = P_U * grad; if r=p, equals full grad

    % stopping test on THIS projected gradient
    if norm(proj_grad) <= thr
        final_oracle_call_lr = calls_lr_total;
        break; % do not update; terminate
    end

    % update and continue
    TH_lr(:,k+1) = TH_lr(:,k) - alpha * proj_grad;
    k_lr = k;
end
TH_lr = TH_lr(:, 1:(k_lr+1));  % trim

% ---------- report counts ----------
fprintf('Stopping threshold: ||grad|| <= sqrt(0.2*epsilon) = %.4g\n', thr);
fprintf('ZO-GD (p=%d):     updates = %d, function evaluations counted = %d\n', p, k_gd, calls_gd_total);
if final_oracle_call_gd > 0
    fprintf('                    final_oracle_call (at stop) = %d\n', final_oracle_call_gd);
else
    fprintf('                    (max iter reached without meeting threshold)\n');
end
fprintf('ZO-LRGD (r=%d):   updates = %d, function evaluations counted = %d\n', r, k_lr, calls_lr_total);
if final_oracle_call_lr > 0
    fprintf('                    final_oracle_call (at stop) = %d\n', final_oracle_call_lr);
else
    fprintf('                    (max iter reached without meeting threshold)\n');
end

% ================== 3D TRAJECTORY PLOT WITH ELLIPSOIDAL LEVEL SETS ==================
figure('Name','3D Trajectories'); hold on; grid on; axis vis3d; axis equal;
xlabel('\theta_1'); ylabel('\theta_2'); zlabel('\theta_3');
title(sprintf('ZO-GD vs ZO-LRGD (r=%d) on f(\\theta)=\\theta^T H \\theta,  H=diag(10,2,1)', r));

% Level-set ellipsoids: f(θ)=c  => semi-axes sqrt(c/H_ii)
c0 = f(theta0);
clevels = [c0, c0/5, c0/20];     % choose 3 levels relative to the start
nmesh = 40;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
cm = lines(numel(clevels));  % or parula(numel(clevels))
for i = 1:numel(clevels)
    c = clevels(i);
    axes_len = sqrt(c ./ diag(H));
    [Xe,Ye,Ze] = ellipsoid(0,0,0, axes_len(1), axes_len(2), axes_len(3), nmesh);
    surf(Xe,Ye,Ze, 'EdgeColor','none', 'FaceAlpha',0.35, 'FaceColor', cm(i,:));
end
colorbar('off');  % turn off colorbar in this discrete-color variant

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% for c = clevels
%     axes_len = sqrt(c ./ diag(H));  % [a b c] semi-axes
%     [Xe,Ye,Ze] = ellipsoid(0,0,0, axes_len(1), axes_len(2), axes_len(3), nmesh);
%     surf(Xe,Ye,Ze, 'FaceAlpha', 0.06, 'EdgeColor', [0.6 0.6 0.6], 'FaceColor', [0.7 0.7 0.9]);
% end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Trajectories
plot3(TH(1,:),    TH(2,:),    TH(3,:),    '-o', 'LineWidth', 2.0, 'MarkerSize', 3, ...
      'DisplayName', 'ZO-GD');
plot3(TH_lr(1,:), TH_lr(2,:), TH_lr(3,:), '-s', 'LineWidth', 1.5, 'MarkerSize', 3, ...
      'DisplayName', sprintf('ZO-LRGD (r=%d)', r));

% Start/end markers
scatter3(TH(1,1),    TH(2,1),    TH(3,1),    50, 'filled', 'MarkerFaceColor', [0.2 0.6 1], 'DisplayName','start GD');
scatter3(TH_lr(1,1), TH_lr(2,1), TH_lr(3,1), 50, 'filled', 'MarkerFaceColor', [1.0 0.6 0.2], 'DisplayName','start LRGD');
scatter3(TH(1,end),  TH(2,end),  TH(3,end),  60, 'd', 'filled', 'MarkerFaceColor', [0.1 0.2 0.8], 'DisplayName','end GD');
scatter3(TH_lr(1,end),TH_lr(2,end),TH_lr(3,end),60, 'd', 'filled', 'MarkerFaceColor', [0.8 0.2 0.1], 'DisplayName','end LRGD');

legend('Location','best');

% ================== NEW: f(θ_k) vs iterations and vs oracle calls ==================
% Function values at each iterate (initial point included)
fvals_gd = arrayfun(@(i) f(TH(:,i)),    1:size(TH,   2))';   % length k_gd+1
fvals_lr = arrayfun(@(i) f(TH_lr(:,i)), 1:size(TH_lr,2))';   % length k_lr+1

% Iteration axes
iters_gd = (0:k_gd).';
iters_lr = (0:k_lr).';

% Oracle-call axes (start at 0; exclude the final check since no new iterate is added)
C_gd = repmat(2*p, k_gd, 1);                 % 2p per completed update
C_lr = repmat(2*r, k_lr, 1);                 % 2r per completed update
cum_calls_gd = [0; cumsum(C_gd)];
cum_calls_lr = [0; cumsum(C_lr)];

% Plot: f vs iterations
figure('Name','f vs Iterations'); hold on; grid on;
semilogy(iters_gd, fvals_gd, '-', 'LineWidth', 2.0, 'DisplayName','ZO-GD');
semilogy(iters_lr, fvals_lr, '-', 'LineWidth', 1.5, 'DisplayName', sprintf('ZO-LRGD r=%d', r));
xlabel('iterations'); ylabel('f(\theta_k)'); title('Function Value vs Iterations');
legend('Location','northeast');

% Plot: f vs oracle calls
figure('Name','f vs Oracle Calls'); hold on; grid on;
semilogy(cum_calls_gd, fvals_gd, '-', 'LineWidth', 2.0, 'DisplayName','ZO-GD');
semilogy(cum_calls_lr, fvals_lr, '-', 'LineWidth', 1.5, 'DisplayName', sprintf('ZO-LRGD r=%d', r));
xlabel('oracle calls'); ylabel('f(\theta_k)'); title('Function Value vs Oracle Calls (start at 0)');
legend('Location','northeast');

% ---------- local helper ----------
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

