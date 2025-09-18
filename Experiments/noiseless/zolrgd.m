function [final_oracle_call, oracle_call_zlrgd, count_true, G, kappa, H, mu, step_size_lrgd, ...
          f_values_zolrgd_true, theta_true_zolrgd, C_lrgd] = ...
    zolrgd(step_size_lrgd, p, r, X, Y_true, L, epsilon, theta_initial, theta_pick, f, maxiter)
% Zeroth-Order Low-Rank GD (projected, deterministic)
% - Uses ALL r directions each iteration (2r oracle calls/iter).
% - Subspace discovery (building G/H) is UNCOUNTED.
% - Probe step mu is CONSTANT (no decay).

    % ---------- Subspace discovery: build G (UNCOUNTED) ----------
    delta_t = 1e-3;                     % small central-diff step for building G
    basis   = eye(p);
    G = zeros(p, r);
    for j = 1:r
        theta_samp = theta_pick(:, j);
        g = zeros(p,1);
        for k = 1:p
            tp = theta_samp + delta_t * basis(:, k);
            tm = theta_samp - delta_t * basis(:, k);
            fp = norm(X*tp - Y_true, 2)^2;
            fm = norm(X*tm - Y_true, 2)^2;
            g(k) = (fp - fm) / (2*delta_t);
        end
        ng = norm(g);
        if ng > 1e-12, g = g / ng; end
        G(:, j) = g;
    end
    % simple scale guard
    G = G / max(1, max(abs(G(:))));

    % ---------- Orthonormal low-rank subspace H (UNCOUNTED) ----------
    [U_svd, S_svd, ~] = svd(G, 'econ');
    svals = diag(S_svd);
    if r > numel(svals)
        error('r exceeds rank(G): r=%d, rank(G)=%d', r, numel(svals));
    end
    kappa = svals(1) / max(svals(r), eps);
    H = U_svd(:,1:r);                  % r-dim orthonormal basis

    % ---------- CONSTANT probe step mu ----------
    % For f(θ)=||Xθ - Y||^2, a scale-aware constant choice:
    % L_f ≈ 2 * ||X||_2^2; pick mu small relative to 1/L_f.
    L_f = 2 * (norm(X)^2);             % spectral norm (2-norm)
    mu  = min(1e-2, 0.1 / max(1, L_f));% constant probe step (no decay)

    % ---------- Initialization ----------
    theta_true_zolrgd      = theta_initial;
    f0                     = f(X, Y_true, theta_true_zolrgd);
    f_values_zolrgd_true   = f0;       % log f(θ0) at 0 counted calls
    C_lrgd                 = [];       % per-iteration cost (each = 2r)
    count_true             = 0;        % preserved for your signature
    oracle_call_zlrgd      = 0;        % counts ONLY projected queries
    final_oracle_call      = 0;

    % ---------- Main loop ----------
    it = 0;
    while it < maxiter
        % ---- projected gradient via central differences along H (cost = 2r) ----
        proj_grad = zeros(p,1);
        for j = 1:r
            hj = H(:, j);
            tp = theta_true_zolrgd + mu * hj;
            tm = theta_true_zolrgd - mu * hj;
            fp = norm(X*tp - Y_true, 2)^2;   % oracle call
            fm = norm(X*tm - Y_true, 2)^2;   % oracle call
            dj = (fp - fm) / (2*mu);
            proj_grad = proj_grad + dj * hj;
        end
        oracle_call_zlrgd = oracle_call_zlrgd + 2*r;  % EXACTLY 2r this iter

        % ---- stopping test (kept as you prefer) ----
        if norm(proj_grad) <= 0.5 * epsilon
            final_oracle_call = oracle_call_zlrgd;    % exact count up to this check
            break;
        end

        % ---- update ----
        theta_true_zolrgd = theta_true_zolrgd - step_size_lrgd * proj_grad;

        % ---- logging (not counted) ----
        it = it + 1;
        f_values_zolrgd_true(end+1,1) = f(X, Y_true, theta_true_zolrgd); %#ok<AGROW>
        C_lrgd(end+1,1)               = 2*r;                             %#ok<AGROW>
    end

    % If we exited by hitting maxiter (no early break), report exact calls so far
    if final_oracle_call == 0
        final_oracle_call = oracle_call_zlrgd;   % no arbitrary add-ons
    end

    % Return step size as passed (for completeness)
    step_size_lrgd = step_size_lrgd;
end


