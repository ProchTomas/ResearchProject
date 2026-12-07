import numpy as np
import math
from scipy.optimize import minimize
from scipy.linalg import eigh, cholesky
import func


def initialize_evolution_matrices(n, rho):
    """Constructs evolution matrices
    :arg
        n: number of assets
        rho: dimension of regressor
    :return
        initial evolution matrices A, B, X
    """
    a = np.zeros((3*n+rho, 3*n+rho))
    b = np.zeros((3*n+rho, n))
    # TODO: properly initialize X (depends on the estimated regressor subset)
    x = np.eye(rho)

    a[n:2*n, :n] = np.eye(n)
    a[3*n:, 3*n:] = x
    b[:n, :n] = np.eye(n)

    return a, b, x

def get_loss_matrix(n, rho, d, sigma, omega):
    """Constructs the square root of the loss matrix Q

    :arg
        n: number of assets
        rho: dimension of the regressor
        d: cost matrix
        sigma: covariance matrix
        omega: multiplicative factor
    :returns
        Q^1/2: square root of the loss matrix (upper triangular matrix)
    """
    Q = np.zeros((3*n + rho, 3*n + rho), dtype=float)
    e_tilde = d + 0.5*omega**2*sigma
    e_tilde_inv = np.linalg.inv(e_tilde)
    f = e_tilde_inv @ d
    # WORKING VERSION q
    # q = np.block([
    #     [e_tilde, -d, -0.5 * omega * np.eye(n)],
    #     [-d, d, 0.5* omega * np.eye(n)],
    #     [-0.5 * omega * np.eye(n), 0.5 * omega * np.eye(n), 0.5 * (omega ** 2) * np.linalg.inv(d)]
    # ])
    epsilon = 1e-7*np.eye(n)
    q = np.block([
        [e_tilde + epsilon, -d, -0.5 * omega * np.eye(n)],
        [-d, epsilon + d @ f, 0.5 * omega * f.T],
        [-0.5 * omega * np.eye(n), 0.5 * omega * f, epsilon + 0.25 * (omega ** 2) * e_tilde_inv]
    ])
    l = cholesky(q, lower=True)  # ll^T = q, l^T is upper triangular
    r = l.T  # r^Tr = q
    R = np.zeros_like(Q)
    R[:3 * n, :3 * n] = r  # R^TR = Q, R is upper triangular
    return R

    # GREEDY STRATEGY
    # q = np.block([
    #     [np.sqrt(d) , -np.sqrt(d), -0.5 * np.linalg.inv(np.sqrt(d))],
    #     [np.zeros_like(d), np.zeros_like(d), np.zeros_like(d)],
    #     [np.zeros_like(d), np.zeros_like(d), np.zeros_like(d)]
    # ])
    #
    # Q[:3*n, :3*n] = q
    # return Q

def get_loss_matrix_greedy(n, rho, d, sigma, omega):
    """Constructs the square root of the greedy loss matrix Q

    :arg
        n: number of assets
        rho: dimension of the regressor
        d: cost matrix
        sigma: covariance matrix
        omega: multiplicative factor
    :returns
        Q^1/2: square root of the greedy loss matrix (upper triangular matrix)
    """
    Q = np.zeros((3 * n + rho, 3 * n + rho), dtype=float)
    q = np.block([
        [np.sqrt(d) , -np.sqrt(d), -0.5 * np.linalg.inv(np.sqrt(d))],
        [np.zeros_like(d), np.zeros_like(d), np.zeros_like(d)],
        [np.zeros_like(d), np.zeros_like(d), np.zeros_like(d)]
    ])

    Q[:3*n, :3*n] = q
    return Q

    
def update_evolution_matrix(n, rho, p, x, a):
    """
    :arg
        n: number of assets
        rho: dimension of the regressor
        p: point estimate of the regression coefficients matrix
        x: point estimates of the regressors evolution matrix
        a: current evolution matrix
    :returns
        updated evolution matrix
    """
    a_new = a.copy()
    a_new[2*n:3*n, 3*n:3*n+rho] = p
    if x is not np.empty:
        a_new[3*n:, 3*n:] = x

    return a_new


def _softmax(v):
    v = np.asarray(v, dtype=float)
    v = v - np.max(v)
    e = np.exp(v)
    return e / np.sum(e)


def qp_matrices(H_a, H_x, s):
    """The final-stage loss 0.5*||H_a a + H_x s||^2 = 0.5 a^T M a + q^T a + const."""
    M = H_a.T @ H_a
    M = 0.5 * (M + M.T)
    q = H_a.T @ (H_x @ np.asarray(s).reshape(-1))
    return M, q


def solve_simplex_qp_slsqp(H_a, H_x, s, a0=None, tol=1e-14, maxiter=500):
    """Reference solver: min 0.5 a^T M a + q^T a  s.t. 1^T a = 1, a >= 0 (SLSQP, analytic gradient)."""
    M, q = qp_matrices(H_a, H_x, s)
    N = M.shape[0]
    scale = max(np.max(np.abs(M)), np.max(np.abs(q)), 1e-300)
    Ms, qs = M / scale, q / scale
    if a0 is None or not np.all(np.isfinite(a0)):
        a0 = np.ones(N) / N
    a0 = np.clip(np.asarray(a0, dtype=float), 0.0, None)
    a0 = a0 / a0.sum() if a0.sum() > 0 else np.ones(N) / N
    cons = ({'type': 'eq', 'fun': lambda a: np.sum(a) - 1.0, 'jac': lambda a: np.ones(N)},)
    res = minimize(lambda a: 0.5 * a @ Ms @ a + qs @ a, a0, jac=lambda a: Ms @ a + qs,
                   bounds=[(0.0, 1.0)] * N, constraints=cons, method='SLSQP',
                   options={'ftol': tol, 'maxiter': maxiter})
    a = np.clip(res.x, 0.0, None)
    if not np.all(np.isfinite(a)) or a.sum() <= 0:
        return a0
    return a / a.sum()


def smalbe_cqp_solver(H_a, H_x, x_state, N, lambda_init, a_initial_guess,
                      max_outer_iter=100, max_inner_iter=500, outer_tol=1e-9, inner_tol=1e-10):
    """
    Solves the constrained quadratic program using the SMALBE method (Dostal, 2009):
        min 0.5 a^T (H_a^T H_a) a + (x_state^T H_x^T H_a) a   s.t.  1^T a = 1, a >= 0.
    Outer loop: augmented Lagrangian in the equality constraint (square-root form, H_aug = [H_a; sqrt(xi) 1^T]).
    Inner loop: projected gradient on the bound-constrained sub-problem.

    NOTE (Sep 2026 fix): the previous implementation of the inner loop projected onto the *outer* iterate
    (`np.maximum(l_bound, a)` instead of `action`) and stepped along `g` instead of the chopped direction `d`.
    The inner solver therefore returned its starting point and the whole routine returned the initial guess,
    i.e. the softmax of the unconstrained LQR action. That legacy behaviour is available as solver='softmax'.
    """

    def solve_bound_qp_projected_gradient(H_aug, b_aug, l_bound, a_start):
        action = np.maximum(l_bound, a_start)
        for _ in range(max_inner_iter):
            g = H_aug.T @ (H_aug @ action) - b_aug
            at_bound = action <= l_bound + 1e-15
            # chopped (projected) gradient: components pushing into the bound are removed
            d = -g
            d[at_bound & (g >= 0)] = 0.0
            if np.linalg.norm(d) < inner_tol:
                break
            Hd = H_aug @ d
            dHd = Hd @ Hd
            step = (-(g @ d) / dHd) if dHd > 1e-300 else 1.0
            neg = d < -1e-15
            if np.any(neg):
                step = min(step, np.min((l_bound[neg] - action[neg]) / d[neg]))
            new_action = np.maximum(l_bound, action + step * d)
            if np.linalg.norm(new_action - action) < 1e-16:
                break
            action = new_action
        return action

    b = -(H_a.T @ (H_x @ np.asarray(x_state).reshape(-1)))
    B = np.ones((1, N))
    c = np.array([1.0])
    l_bound = np.zeros(N)

    scale = max(np.max(np.abs(H_a.T @ H_a)), 1e-300)
    xi = 1.0 * scale
    beta = 5.0
    lambda_ = np.zeros(1)
    if a_initial_guess is None or not np.all(np.isfinite(a_initial_guess)):
        a = np.ones(N) / N
    else:
        a = np.asarray(a_initial_guess, dtype=float).copy()
    a = np.maximum(l_bound, a)

    prev_violation = np.inf
    for k in range(max_outer_iter):
        H_aug = np.vstack([H_a, np.sqrt(xi) * B])
        b_aug = b - (B.T @ lambda_).flatten() + xi * (B.T @ c).flatten()
        a_new = solve_bound_qp_projected_gradient(H_aug, b_aug, l_bound, a_start=a)
        violation = B @ a_new - c
        violation_norm = np.linalg.norm(violation)
        converged = np.linalg.norm(a_new - a) < outer_tol and violation_norm < outer_tol
        a = a_new
        if converged:
            break
        lambda_ = lambda_ + xi * violation
        if k > 0 and violation_norm > 0.5 * prev_violation:
            xi *= beta
        prev_violation = violation_norm

    a = np.maximum(0.0, a)
    return a / np.sum(a)


def action_generation(N, rho, s, B, Q, A, h, H_init, p_hat, g_x, sigma_inv, sampling, solver='slsqp'):
    """
    Generate optimal action using a constrained LQR framework.
    :arg
        N: number of assets
        rho: dimension of the regressor
        s: state
        B: current evolution matrix for actions
        Q: loss matrix
        A: current evolution matrix
        h: terminal horizon
        H_init: loss-to-go square root carried from the previous step
        solver: 'slsqp' (reference constrained QP), 'smalbe' (square-root augmented Lagrangian, Sec. 3.2),
                or 'softmax' (legacy heuristic: softmax of the unconstrained LQR action; this is what the
                code actually did for the results published before Sep 2026)
    :returns
        optimal action, updated loss-to-go square root
    """
    H = H_init

    ones = np.ones((N, 1))
    e_N = np.zeros_like(s.T)
    e_N[-1] = 1

    M_denominator = np.ones((1, 1))
    for j in range(h):
        H_tilde = np.block([[Q], [H]])

        U, R = np.linalg.qr(H_tilde)
        if sampling:
            p = func.sample_matrix_normal(p_hat, sigma_inv, g_x)
            A = update_evolution_matrix(N, rho, p, np.empty, A)
        H_YX = R @ np.block([B, A])

        H_a_j = H_YX[:N, :N]
        H_x_j = H_YX[:N, N:]

        try:
            H_a_inv_j = np.linalg.inv(H_a_j)
        except np.linalg.LinAlgError:
            H_a_inv_j = np.linalg.pinv(H_a_j)  # Use pseudo-inverse if singular

        M_numerator = e_N.T + (ones.T @ H_a_inv_j @ H_x_j)
        M_denominator = ones.T @ H_a_inv_j @ ones

        if np.abs(M_denominator) < 1e-12:
            M = np.zeros((1, H_x_j.shape[1]))  # Avoid division by zero
        else:
            M = (1.0 / M_denominator.item()) * np.outer(ones, M_numerator)

        H_new = np.block([[H_YX[N:, N:]], [M]])
        _, R_2 = np.linalg.qr(H_new)
        H = R_2

    # After the backward recursion, set up the final QP problem for the current time
    H_tilde_final = np.block([[Q], [H]])
    _, R_final = np.linalg.qr(H_tilde_final)
    H_YX_final = R_final @ np.block([B, A])

    H_a = H_YX_final[:N, :N]
    H_x = H_YX_final[:N, N:]

    # unconstrained LQR action -> softmax = initial guess (and the legacy policy)
    try:
        l = -np.linalg.solve(H_a, H_x @ s)
        a_guess = _softmax(l)
    except np.linalg.LinAlgError:
        a_guess = None
    if a_guess is None or np.any(~np.isfinite(a_guess)):
        a_guess = np.asarray(s[:N], dtype=float)

    if solver == 'softmax':
        a_opt = a_guess
    elif solver == 'smalbe':
        a_opt = smalbe_cqp_solver(H_a, H_x, s.reshape(-1, 1), N, M_denominator, a_guess)
    elif solver == 'slsqp':
        a_opt = solve_simplex_qp_slsqp(H_a, H_x, s, a_guess)
    else:
        raise ValueError(f"unknown solver {solver}")

    return a_opt, R_final


def markowitz_allocation(mu, cov, risk_aversion=1.0):
    """
    Computes the optimal Markowitz portfolio weights.

    :arg mu: 1D array of expected returns
    :arg cov: 2D array of the covariance matrix
    :arg risk_aversion: Lambda scalar balancing return vs. risk
    :returns: 1D array of optimal weights
    """
    n_assets = len(mu)

    def objective(w):
        # We minimize the negative utility
        p_ret = w.T @ mu
        p_var = w.T @ cov @ w
        return - (p_ret - 0.5 * risk_aversion * p_var)

    # Constraints: Weights sum to 1
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})

    # Bounds: Long-only (0 to 1) for all assets
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))

    # Initial guess: Evenly distributed
    init_guess = np.ones(n_assets) / n_assets

    result = minimize(
        objective,
        init_guess,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'ftol': 1e-9, 'disp': False}
    )

    return result.x if result.success else init_guess



def get_loss_matrix_ideal(n, rho, d, w_mat, omega, jitter=0.0, tilt_mat=None):
    """Square-root factor of the loss matrix Q for the revised ideal (MK, Nov 2026).

    The loss is the sum of the two KLD contributions,
        L(a) = (a - a_prev)' D (a - a_prev) + (omega T a - mu)' W (omega T a - mu),
    with T = I for the ideal mean omega*a_t of the note and T = Sigma for the exponential-tilt ideal
    mean omega*Sigma*a_t (which with W = Sigma^{-1} is the loss printed in the paper). Completing the
    square in a,
        L(a) = (a - a*)' E (a - a*) + const,   E = D + omega^2 T'W T,
        a*   = E^{-1} (D a_prev + omega T'W mu),
    gives, on the state s = (a_t, a_{t-1}, y_t, x_t), the rank-n kernel
        Q = M' E M,   M = [I, -E^{-1}D, -omega E^{-1}T'W, 0],
    i.e. the same completed-square form as (21) of the paper, and the exact square-root factor
    R = L_E' M with L_E L_E' = E. Dropping the a-independent constant keeps the design unchanged and
    keeps Q on the scale of E, which matters numerically: the two-term Gram form carries the block W
    (of order Sigma^{-1} ~ 1e4) into the recursion and the constrained least squares then loses the
    cost term (of order 1e-3) to rounding.

    :arg
        n: number of assets
        rho: dimension of the regressor
        d: transaction cost matrix D
        w_mat: weight W of the ideal mismatch (Sigma^{-1} for the exact KLD)
        omega: elicited risk weight
        tilt_mat: T in the ideal mean omega*T*a_t (None means T = I)
    :returns
        R with R'R = Q, of shape (n, 3n+rho)
    """
    d = np.asarray(d, float)
    w_mat = np.asarray(w_mat, float)
    w_mat = 0.5 * (w_mat + w_mat.T)
    o = float(omega)
    t_w = w_mat if tilt_mat is None else np.asarray(tilt_mat, float).T @ w_mat   # T'W
    s_mat = t_w if tilt_mat is None else t_w @ np.asarray(tilt_mat, float)       # T'W T
    s_mat = 0.5 * (s_mat + s_mat.T)
    e = d + o ** 2 * s_mat
    e = 0.5 * (e + e.T)
    eps = float(jitter)
    for _ in range(12):
        try:
            l_e = cholesky(e + eps * np.eye(n), lower=True).T                    # l_e' l_e = E
            break
        except np.linalg.LinAlgError:
            eps = max(eps * 10.0, 1e-16 * max(np.trace(e) / n, 1.0))
    else:
        raise np.linalg.LinAlgError('loss matrix of the revised ideal is not factorisable')
    e_inv_d = np.linalg.solve(e, d)
    e_inv_tw = np.linalg.solve(e, t_w)
    zero_rho = np.zeros((n, rho))
    m = np.hstack([np.eye(n), -e_inv_d, -o * e_inv_tw, zero_rho])
    return l_e @ m


def get_loss_matrix_scalar(n, rho, d, sigma, mu, omega, sig2, barrier_v=0.0, jitter=0.0):
    """Square-root factor of the loss matrix Q for the aggregate ideal.

    Completing the square in the quadratic part of func.loss_scalar with E = D + M/sig2 and
    b = D a_prev + (omega/sig2) mu gives L_quad(a) = (a - E^-1 b)' E (a - E^-1 b) + const, hence on
    the state (a_t, a_{t-1}, y_t, x_t) the rank-n kernel Q = M_s' E M_s with
    M_s = [I, -E^-1 D, -(omega/sig2) E^-1, 0] and the exact square root R = L_E' M_s. E is positive
    definite whenever D is, so no jitter is needed.

    barrier_v > 0 linearises the log term at that variance; not recommended, it moves the action
    further from the exact optimum than dropping the term (test_scalar_ideal.py, check 11).

    :returns R with R'R = Q, of shape (n, 3n+rho)
    """
    d = np.asarray(d, float)
    sigma = np.asarray(sigma, float)
    sigma = 0.5 * (sigma + sigma.T)
    mu = np.asarray(mu, float).ravel()
    sig2 = float(sig2)
    m_mat = sigma + np.outer(mu, mu)
    e = d + 0.5 * (m_mat + m_mat.T) / sig2
    if barrier_v and barrier_v > 0.0:
        e_bar = e - sigma / float(barrier_v)
        w_eig = np.linalg.eigvalsh(0.5 * (e_bar + e_bar.T))
        if w_eig.min() > 1e-12 * max(w_eig.max(), 1.0):
            e = e_bar
    e = 0.5 * (e + e.T)
    eps = float(jitter)
    for _ in range(12):
        try:
            l_e = cholesky(e + eps * np.eye(n), lower=True).T                   # l_e' l_e = E
            break
        except np.linalg.LinAlgError:
            eps = max(eps * 10.0, 1e-16 * max(np.trace(e) / n, 1.0))
    else:
        raise np.linalg.LinAlgError('loss matrix of the aggregate ideal is not factorisable')
    m_s = np.hstack([np.eye(n), -np.linalg.solve(e, d),
                     -(float(omega) / sig2) * np.linalg.inv(e), np.zeros((n, rho))])
    return l_e @ m_s


def solve_scalar_simplex(d, sigma, mu, omega, sig2, a_prev, barrier=True, tol=1e-14, maxiter=500):
    """One-step action of the aggregate ideal, minimised exactly over {a >= 0, 1'a = 1}.

    Used when the log-variance term is kept: it is not quadratic, so the square-root recursion
    cannot carry it. With the horizon h = 1 the loss-to-go is the one-step loss, so nothing is lost;
    get_loss_matrix_scalar remains the route for h > 1, where the term has to be dropped.
    """
    d = np.asarray(d, float)
    sigma = np.asarray(sigma, float)
    sigma = 0.5 * (sigma + sigma.T)
    mu = np.asarray(mu, float).ravel()
    a_prev = np.asarray(a_prev, float).ravel()
    n = len(mu)
    sig2 = float(sig2)
    omega = float(omega)
    m_mat = sigma + np.outer(mu, mu)

    def fun(a):
        dev = a - a_prev
        out = float(dev @ d @ dev) + (float(a @ m_mat @ a) - 2.0 * omega * float(a @ mu)) / sig2
        if barrier:
            out -= np.log(max(float(a @ sigma @ a), 1e-300))
        return out

    def jac(a):
        g = 2.0 * (d @ (a - a_prev)) + 2.0 * (m_mat @ a - omega * mu) / sig2
        if barrier:
            g = g - 2.0 * (sigma @ a) / max(float(a @ sigma @ a), 1e-300)
        return g

    cons = ({'type': 'eq', 'fun': lambda a: a.sum() - 1.0, 'jac': lambda a: np.ones(n)},)
    bnds = [(0.0, 1.0)] * n
    best, best_f = None, np.inf
    for x0 in (a_prev, np.ones(n) / n):
        try:
            res = minimize(fun, x0, jac=jac, method='SLSQP', bounds=bnds, constraints=cons,
                           options={'maxiter': maxiter, 'ftol': tol})
        except (ValueError, np.linalg.LinAlgError):
            continue
        if res.x is not None and np.all(np.isfinite(res.x)):
            a = np.maximum(res.x, 0.0)
            tot = a.sum()
            if tot > 0:
                a = a / tot
                f = fun(a)
                if f < best_f:
                    best, best_f = a, f
    if best is None:
        return a_prev.copy()
    return best


def solve_ideal_simplex(d, w_mat, mu, omega, a_prev, tilt_mat=None, tol=1e-14, maxiter=500):
    """One-step action of the asset-by-asset ideal, minimised exactly over the action set.

    Exists so the two ideals can be compared through the same solver: the square-root path carries
    a loss-to-go accumulated across steps, which would otherwise confound the comparison.
    """
    d = np.asarray(d, float)
    w_mat = np.asarray(w_mat, float)
    w_mat = 0.5 * (w_mat + w_mat.T)
    mu = np.asarray(mu, float).ravel()
    a_prev = np.asarray(a_prev, float).ravel()
    n = len(mu)
    o = float(omega)
    t_w = w_mat if tilt_mat is None else np.asarray(tilt_mat, float).T @ w_mat
    s_mat = t_w if tilt_mat is None else t_w @ np.asarray(tilt_mat, float)
    s_mat = 0.5 * (s_mat + s_mat.T)
    e = d + o ** 2 * s_mat
    b = d @ a_prev + o * (t_w @ mu)

    cons = ({'type': 'eq', 'fun': lambda a: a.sum() - 1.0, 'jac': lambda a: np.ones(n)},)
    bnds = [(0.0, 1.0)] * n
    best, best_f = None, np.inf
    for x0 in (a_prev, np.ones(n) / n):
        try:
            res = minimize(lambda a: float(a @ e @ a) - 2.0 * float(a @ b), x0,
                           jac=lambda a: 2.0 * (e @ a - b), method='SLSQP', bounds=bnds,
                           constraints=cons, options={'maxiter': maxiter, 'ftol': tol})
        except (ValueError, np.linalg.LinAlgError):
            continue
        if res.x is not None and np.all(np.isfinite(res.x)):
            a = np.maximum(res.x, 0.0)
            if a.sum() > 0:
                a = a / a.sum()
                f = float(a @ e @ a) - 2.0 * float(a @ b)
                if f < best_f:
                    best, best_f = a, f
    return a_prev.copy() if best is None else best
