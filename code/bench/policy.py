"""The paper's policy as one reproducible function with ablation switches.

Pipeline (Sec. 2-3 of the paper):
  1. optimal_prior        : data-based Gauss-inverse-Wishart prior (V0, delta0) from the first t_bar days (Sec. 2.1)
  2. structure_estimation : genetic algorithm on the marginal likelihood, days t_bar..T (Sec. 2.2)
  3. run_policy           : online loop for t = T..T_end
        predict (point estimate of ARX) -> omega* and quadratic loss (Sec. 3.1) -> constrained LQR action (Sec. 3.2)
        -> observe y_t -> data-based optimal forgetting update of the square-root statistic (Sec. 2.3)

Ablation switches in `cfg` (see run_benchmarks.VARIANTS):
  forgetting : 'optimal' (paper) | 'none' (plain Bayesian update) | 'fixed' (exponential forgetting, lam)
  risk       : 'averse' (FPD loss with omega*) | 'neutral' (greedy quadratic loss, no risk term)
  omega_rule : 'bound' (paper) | 'ideal' | 'ideal_simplex' (revised ideal of Nov 2026, new loss)
               | 'unit_kld' | 'match_pred' | 'fixed'
  ideal_weight: 'prec' (W = Sigma^{-1}, exact KLD, ideal mean omega*a) | 'sigma' (W = Sigma, as the
               note writes it) | 'tilt' (ideal mean omega*Sigma*a: the paper's loss, elicited omega)
  solver     : 'slsqp' (constrained QP) | 'smalbe' (fixed Sec. 3.2 algorithm) | 'softmax' (legacy behaviour)
  h, iit     : receding horizon length and the one-step loss-to-go propagation (optimize_H)
  thompson   : Thompson sampling of the ARX parameters in the design
"""
import io
import contextlib
import time
import numpy as np
from scipy.linalg import cholesky, rq

import act
import func


# ---------------------------------------------------------------- square-root helpers
def upper_factor(V):
    """Upper triangular G with G G^T = V (V symmetric positive definite)."""
    V = 0.5 * (V + V.T)
    L = cholesky(V, lower=True)          # V = L L^T
    R, _ = rq(L, mode='economic')        # L = R Q  ->  V = R R^T, R upper triangular
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return R * s[None, :]                # column scaling: (R S)(R S)^T = R R^T, diagonal made positive


def update_G_general(G_prev, d, G0, a, b, c):
    """Square-root update of V = a V_prev + b d d^T + c V0 for arbitrary non-negative (a, b, c)."""
    parts = [np.sqrt(a) * G_prev, np.sqrt(b) * np.asarray(d, dtype=float).reshape(-1, 1)]
    if c > 0:
        parts.append(np.sqrt(c) * G0)
    Hm = np.hstack(parts)
    R, _ = rq(Hm, mode='economic')
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return R * s[None, :]                # column scaling keeps R R^T exactly


# ---------------------------------------------------------------- priors
def optimal_prior(y, X, t_bar, mu, eps=1e-6):
    """Optimal hierarchical prior of Sec. 2.1 from the first t_bar records. Mirrors the legacy
    func.opt_prior(y, x, ...) but builds the square-root factor of V_bar exactly (RQ of the Cholesky factor)."""
    N, rho = y.shape[1], X.shape[1]
    V_bar = eps * np.eye(N + rho)
    for t in range(t_bar):
        d = np.concatenate((y[t], X[t]))
        V_bar += np.outer(d, d)
    delta0 = int(func.find_delta0_integer(t_bar, mu, rho)[0])
    G_bar = upper_factor(V_bar)
    Gyy, Gyx, Gxx = G_bar[:N, :N], G_bar[:N, N:], G_bar[N:, N:]
    c_y = mu * delta0 / (t_bar + (1 - mu) * delta0)
    c_x = mu / (1 - mu)
    G0 = np.block([[np.sqrt(c_y) * Gyy, np.sqrt(c_x) * Gyx],
                   [np.zeros_like(Gyx.T), np.sqrt(c_x) * Gxx]])
    V0 = G0 @ G0.T
    return V0, G0, delta0


def flat_prior(N, rho, scale=1e-6):
    """'Textbook' vague prior for the ablation: V0 = scale*I, delta0 = rho + 2 (just proper)."""
    V0 = scale * np.eye(N + rho)
    G0 = np.sqrt(scale) * np.eye(N + rho)
    return V0, G0, rho + 2


# ---------------------------------------------------------------- structure estimation
def structure_estimation(y, X, V0, delta0, t_bar, T, mu, batch=8, p_mut=0.5, max_iter=500, decay=0.992, seed=None):
    """Genetic algorithm of Sec. 2.2 on the statistic collected over days t_bar..T-1. Returns boolean mask."""
    N = y.shape[1]
    V = V0.copy()
    for t in range(t_bar, T):
        d = np.concatenate((y[t], X[t]))
        V += np.outer(d, d)
    if seed is not None:
        np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        mask, ll = func.genetic_algorithm(V[:N, :N], V0[:N, :N], V[:N, N:], V0[:N, N:], V[N:, N:], V0[N:, N:],
                                          T - t_bar, delta0, mu, batch, p_mut, max_iter, decay)
    mask = np.asarray(mask).astype(bool)
    if mask.sum() == 0:
        mask[:] = True
    return mask, float(ll)


def reduce_prior(V0, N, mask):
    keep = np.concatenate([np.ones(N, dtype=bool), np.asarray(mask, dtype=bool)])
    V0r = V0[np.ix_(keep, keep)]
    return V0r, upper_factor(V0r)


# ---------------------------------------------------------------- forgetting arguments
def forget_args(alpha0, beta0, gamma0, delta_prev, delta0, G, G0, y_t, y_hat, x_t):
    """Argument tuple of func.func_F_phi (log-determinant version)."""
    N = len(y_t)
    Gyy, Gxx = G[:N, :N], G[N:, N:]
    Gyy0, Gxx0 = G0[:N, :N], G0[N:, N:]
    e = y_hat - y_t
    Vxx = Gxx @ Gxx.T
    Lyy = Gyy @ Gyy.T
    zeta = float(x_t @ np.linalg.solve(Vxx, x_t))
    kappa = float(e @ np.linalg.solve(Lyy, e))
    return (alpha0, beta0, gamma0, delta_prev, delta0,
            Gxx, func.logdet_tri(Gxx), Gxx0, func.logdet_tri(Gxx0),
            Gyy, func.logdet_tri(Gyy), Gyy0, func.logdet_tri(Gyy0),
            Vxx, Vxx + np.outer(x_t, x_t), Gxx0 @ Gxx0.T,
            Lyy, Lyy + np.outer(e, e) / (1.0 + zeta), Gyy0 @ Gyy0.T,
            zeta, kappa)


DEFAULT_CFG = dict(alpha0=0.09, beta0=0.5, phi0=0.1, cost=0.002,
                   forgetting='optimal', lam=0.99, forget_delta='tracked',
                   risk='averse', solver='slsqp', h=1, iit=True, thompson=False, omega_max=1e3,
                   omega_rule='bound', ideal_weight='prec', omega_cap_ideal=1e6, n_simplex=1024,
                   ideal_cost_scale=1.0,
                   ideal_vol='target', ideal_vol_annual=0.15, ideal_barrier=True, scalar_exact=True,
                   ideal_exact=False, sigma_mode='legacy', forecast_shrink='none',
                   cost_rule='fixed', cost_kappa=1e-2, l1_floor=1e-3)


# ---------------------------------------------------------------- online loop
def run_policy(y, X, t0, t_end, G0, delta0, cfg=None, seed=None):
    """Runs the adaptive policy on days t0..t_end-1. Returns target weights (chosen before y_t is seen)
    and diagnostics. Wealth is computed by the harness (bench.baselines.simulate) so that every strategy
    is charged identically."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    if seed is not None:
        np.random.seed(seed)
    N, rho = y.shape[1], X.shape[1]
    D = cfg['cost'] * np.eye(N)
    alpha0, beta0 = cfg['alpha0'], cfg['beta0']
    gamma0 = 1.0 - alpha0 - beta0
    phi0 = cfg['phi0']

    G = G0.copy()
    delta = float(delta0)
    A, B, X_mat = act.initialize_evolution_matrices(N, rho)
    H = 1e-5 * np.eye(3 * N + rho)
    a_prev = np.ones(N) / N

    rule0 = cfg.get('omega_rule', 'bound')
    simplex_pts = (func.simplex_sample(N, int(cfg.get('n_simplex', 1024)), seed=(0 if seed is None else seed) + 7919)
                   if rule0 in ('ideal_simplex', 'scalar_simplex') else None)

    W, preds, forget, omegas, deltas, phis, step_time = [], [], [], [], [], [], []
    levs, kappas = [], []
    shr_xy, shr_xx = 0.0, 0.0
    last_trade = np.full(N, 1.0 / N)
    n_fallback = 0
    risk_neutral = cfg['risk'] == 'neutral'
    Q_sqrt_neutral = act.get_loss_matrix_greedy(N, rho, D, 0, 0) if risk_neutral else None

    for t in range(t0, t_end):
        tic = time.perf_counter()
        x_t = X[t]
        Gyy, Gyx, Gxx = G[:N, :N], G[:N, N:], G[N:, N:]
        P = Gyx @ np.linalg.inv(Gxx)
        y_hat = P @ x_t
        y_hat_raw = y_hat.copy()
        # Gyy Gyy' is the Schur complement Vyy - Vyx Vxx^-1 Vxy, so (Gyy Gyy')/delta is the
        # in-sample residual covariance. Against the realised forecast errors it is well calibrated
        # (1.46x, mildly conservative), so 'legacy' is the default; 'predictive' adds the
        # degrees-of-freedom and leverage corrections and over-corrects to 3.03x.
        # Causal shrinkage of the forecast. The ARX prediction is not over-scaled but unskilled:
        # the optimal kappa = cov(y,yhat)/var(yhat) is -0.012, and the error at that kappa equals
        # the error of predicting zero. 'adaptive' estimates kappa from pairs up to t-1 only.
        if cfg.get('forecast_shrink', 'none') == 'adaptive':
            kappa = float(np.clip(shr_xy / (shr_xx + 1e-12), 0.0, 1.0)) if shr_xx > 0 else 0.0
            y_hat = kappa * y_hat
            kappas.append(kappa)
        lev = float(np.sum(np.linalg.solve(Gxx, x_t) ** 2))
        if cfg.get('sigma_mode', 'legacy') == 'predictive':
            df = max(float(delta) - rho - 2.0, 3.0)
            sigma = (Gyy @ Gyy.T) / max(float(delta) - rho, 1.0) * (1.0 + lev) * df / (df - 2.0)
        else:
            sigma = (Gyy @ Gyy.T) / delta
        levs.append(lev)

        # --- decision (Sec. 3) ---
        if risk_neutral:
            omega, Q_sqrt = 0.0, Q_sqrt_neutral
        else:
            rule = cfg.get('omega_rule', 'bound')
            if rule in ('scalar', 'scalar_simplex'):
                # Aggregate ideal: m^I = N(omega, sig2) on the portfolio return a'y against the
                # induced N(a'mu, a'Sigma a). See func.loss_scalar and func.ideal_variance.
                vol_mode = cfg.get('ideal_vol', 'target')
                if vol_mode == 'target':
                    sig2 = float(cfg.get('ideal_vol_annual', 0.15)) ** 2 / 252.0
                else:
                    sig2 = func.ideal_variance(vol_mode, sigma, a_prev)
                # Precision of the cost ideal r^I = N(a_{t-1}, D^{-1}). The real cost is
                # proportional, c|a-a_prev|_1; majorising c|x| by a quadratic needs D_ii = c/(2 d_i)
                # at step size d_i, so the paper's D = c I under-penalises trading by ~1/(2|da|).
                #   'fixed' D = ideal_cost_scale * c I    'risk' D = (cost_kappa/sig2) I
                #   'l1'    D_ii = c/(2 max(|da_i| last step, floor))  -- no free parameter
                cost_rule = cfg.get('cost_rule', 'fixed')
                if cost_rule == 'risk':
                    D_eff = (float(cfg.get('cost_kappa', 1e-2)) / sig2) * np.eye(N)
                elif cost_rule == 'l1':
                    fl = float(cfg.get('l1_floor', 1e-3))
                    D_eff = np.diag(cfg['cost'] / (2.0 * np.maximum(last_trade, fl)))
                else:
                    D_eff = float(cfg.get('ideal_cost_scale', 1.0)) * D
                if rule == 'scalar':     # closed-form maximiser of the elicitation integral on R^N
                    omega = func.get_omega_scalar(D_eff, sigma, y_hat, a_prev, sig2)
                else:                    # same integral restricted to the action set Omega
                    omega = func.get_omega_scalar_simplex(D_eff, sigma, y_hat, a_prev, sig2,
                                                          simplex_pts)
                omega = float(omega) if np.isfinite(omega) else 0.0
                sig2_eff, D_scalar = sig2, D_eff
                Q_sqrt = act.get_loss_matrix_scalar(N, rho, D_eff, sigma, y_hat, omega, sig2)
            elif rule in ('ideal', 'ideal_simplex'):
                # revised ideal (MK, Nov 2026): m^I has the model covariance and the mean omega*a_t,
                # so KLD(m||m^I) = 0.5 (omega a - y_hat)' W (omega a - y_hat); 'prec' is the exact
                # KLD weight W = Sigma^{-1}, 'sigma' is the weight written in MK's note.
                weight = cfg.get('ideal_weight', 'prec')
                if weight == 'prec':         # exact KLD: W = Sigma^{-1}, ideal mean omega*a_t
                    W_ideal, tilt = np.linalg.inv(sigma), None
                elif weight == 'sigma':      # W = Sigma, as MK's note writes the middle matrix
                    W_ideal, tilt = sigma, None
                elif weight == 'tilt':       # ideal mean omega*Sigma*a_t: reproduces the paper's loss
                    W_ideal, tilt = np.linalg.inv(sigma), sigma
                else:
                    raise ValueError(weight)
                # under the revised ideal the two KLD terms carry no free multiplier, so the cost
                # ideal r^I = N(a_prev, D^{-1}) is what restrains trading; 'ideal_cost_scale' scales
                # its precision to test how strong it would have to be (diagnostic, default 1)
                D_eff = float(cfg.get('ideal_cost_scale', 1.0)) * D
                if rule == 'ideal':      # stationary point of the unrestricted elicitation integral
                    omega = func.get_omega_ideal(D_eff, W_ideal, y_hat, a_prev, tilt_mat=tilt)
                else:                    # same integral restricted to the action set Omega
                    omega = func.get_omega_ideal_simplex(D_eff, W_ideal, y_hat, a_prev, simplex_pts, tilt_mat=tilt)
                omega = float(min(max(omega, 0.0), cfg.get('omega_cap_ideal', 1e6)))
                ideal_sv = (D_eff, W_ideal, tilt)
                Q_sqrt = act.get_loss_matrix_ideal(N, rho, D_eff, W_ideal, omega, tilt_mat=tilt)
            elif rule == 'bound':        # paper's code: minimise the FOC residual on [1e-8, omega_max] -> omega_max
                omega = func.get_omega(D, sigma, a_prev, omega_max=cfg['omega_max'])
            elif rule == 'unit_kld':     # KLD(m||m^I) = 0.5 omega^2 a'Sigma a = 1/2  ->  ideal shifts the mean by one sigma_p
                omega = 1.0 / np.sqrt(max(float(a_prev @ sigma @ a_prev), 1e-18))
            elif rule == 'match_pred':   # ideal's mean shift omega*Sigma*a has the size of the predicted return
                omega = float(np.linalg.norm(y_hat) / max(np.linalg.norm(sigma @ a_prev), 1e-18))
            elif rule == 'fixed':
                omega = float(cfg['omega_fixed'])
            else:
                raise ValueError(rule)
            if rule not in ('ideal', 'ideal_simplex', 'scalar', 'scalar_simplex'):
                omega = float(np.clip(omega, 1e-8, cfg['omega_max']))
                Q_sqrt = act.get_loss_matrix(N, rho, D, sigma, omega)
        A = act.update_evolution_matrix(N, rho, P, X_mat, A)
        s_t = np.hstack((a_prev, np.zeros(N), y_hat, x_t))
        rule_now = 'neutral' if risk_neutral else cfg.get('omega_rule', 'bound')
        scalar_exact = rule_now in ('scalar', 'scalar_simplex') and cfg.get('scalar_exact', True)
        # the asset-by-asset ideal can be solved by the same exact one-step route, which is what
        # makes the two ideals comparable: the LQR path's accumulated loss-to-go changes turnover on
        # its own (see tests/probe_scalar.py), so it would otherwise confound the comparison
        ideal_exact = rule_now in ('ideal', 'ideal_simplex') and cfg.get('ideal_exact', False)
        try:
            if ideal_exact:
                a_opt = act.solve_ideal_simplex(ideal_sv[0], ideal_sv[1], y_hat, omega, a_prev,
                                                tilt_mat=ideal_sv[2])
                H_new = H
            elif scalar_exact:
                # with h = 1 the loss-to-go is the one-step loss, so minimising it exactly over
                # Omega keeps the log-variance barrier instead of dropping it; get_loss_matrix_scalar
                # (used when scalar_exact is off) carries only the quadratic part
                a_opt = act.solve_scalar_simplex(D_scalar, sigma, y_hat, omega, sig2_eff, a_prev,
                                                 barrier=bool(cfg.get('ideal_barrier', True)))
                H_new = H
            else:
                a_opt, H_new = act.action_generation(N, rho, s_t, B, Q_sqrt, A, cfg['h'], H, P,
                                                     Gxx,
                                                     np.linalg.inv(sigma), sampling=cfg['thompson'],
                                                     solver=cfg['solver'])
        except (np.linalg.LinAlgError, ValueError):
            a_opt, H_new = a_prev.copy(), H
            n_fallback += 1
        if (not np.all(np.isfinite(a_opt))) or a_opt.sum() <= 0:
            a_opt = a_prev.copy()
            n_fallback += 1
        a_opt = np.maximum(a_opt, 0.0)
        a_opt = a_opt / a_opt.sum()

        W.append(a_opt)
        preds.append(y_hat)
        omegas.append(float(omega))

        # --- learning (Sec. 2.3) ---
        shr_xy += float(np.dot(y[t], y_hat_raw))
        shr_xx += float(np.dot(y_hat_raw, y_hat_raw))
        d = np.concatenate((y[t], x_t))
        mode = cfg['forgetting']
        if mode == 'optimal':
            delta_ref = delta if cfg['forget_delta'] == 'tracked' else delta0 + t
            args = forget_args(alpha0, beta0, gamma0, delta_ref, delta0, G, G0, y[t], y_hat, x_t)
            al, be, ga = func.opt_forget_factors(args)
            G = func.update_G(G, d, G0, al, be)
            delta = (al + be) * delta + be + ga * delta0
        elif mode == 'none':
            al, be, ga = 0.0, 1.0, 0.0
            G = update_G_general(G, d, G0, 1.0, 1.0, 0.0)
            delta = delta + 1.0
        elif mode == 'fixed':
            lam = cfg['lam']
            al, be, ga = lam, 1.0, 0.0
            G = update_G_general(G, d, G0, lam, 1.0, 0.0)
            delta = lam * delta + 1.0
        else:
            raise ValueError(mode)
        forget.append((float(al), float(be), float(ga)))
        deltas.append(float(delta))

        if cfg['iit']:
            H, phi = func.optimize_H(phi0, H, H_new)
            phis.append(float(phi))
        else:
            H = H_new
        last_trade = np.abs(a_opt - a_prev)
        a_prev = a_opt
        step_time.append(time.perf_counter() - tic)

    return {
        'weights': np.array(W), 'predictions': np.array(preds), 'forget': np.array(forget),
        'omega': np.array(omegas), 'delta': np.array(deltas), 'phi': np.array(phis),
        'leverage': np.array(levs), 'kappa': np.array(kappas),
        'step_time': np.array(step_time), 'n_fallback': n_fallback, 'cfg': cfg,
    }
