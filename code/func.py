import math
import numpy as np
from scipy.special import gammaln, digamma
from scipy.optimize import minimize
from numpy.linalg import det as det
from scipy.linalg import cholesky, qr, solve_triangular
from scipy.linalg import rq
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import root_scalar
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist
import indicators

# HELPER FUNCTIONS


def _logdet(M):
    """log det of a (near) positive definite matrix via slogdet; -inf if not positive definite.
    Avoids the under/overflow of det() for the 100+ dimensional statistics used here."""
    sign, ld = np.linalg.slogdet(M)
    return ld if sign > 0 else -np.inf


def logdet_tri(G):
    """log|det G| for a triangular square-root factor G."""
    return float(np.sum(np.log(np.abs(np.diag(G)))))


def update_G(G_prev, d, G0, alpha, beta):
    """
    Performs the update V = (alpha+beta)*V_prev + beta*d*d^T + (1-alpha-beta)*V0
    for the decomposition V = G G^T, where G is an upper-triangular matrix
    :arg
        G_prev: The n x n upper-triangular factor of V_prev
        d: The update vector of length n
        G0: The n x n upper-triangular factor of the prior V0
        alpha, beta: Scalar weighting factors

    :returns
        The new upper-triangular factor G
    """
    # 0. Case: no forgetting
    if (alpha and beta) == 0:
        u = d.reshape(-1, 1)
        H = np.hstack([u, G_prev])
        R, _ = rq(H, mode="economic")  # R will be an upper-triangular matrix

        diag = np.diag(R)
        signs = np.where(diag >= 0, 1.0, -1.0)
        G_new = R * signs.reshape(-1, 1)
        return G_new
    elif 1-alpha-beta < 1e-17:
        u = np.sqrt(beta) + d.reshape(-1, 1)
        H = np.hstack([u, np.sqrt(alpha+beta) * G_prev])
        R, _ = rq(H, mode="economic")  # R will be an upper-triangular matrix

        diag = np.diag(R)
        signs = np.where(diag >= 0, 1.0, -1.0)
        G_new = R * signs.reshape(-1, 1)
        return G_new
    else:
        # 1. Scale the components of the update
        g_prev_scaled = np.sqrt(alpha + beta) * G_prev
        u = np.sqrt(beta) * d.reshape(-1, 1)  # Ensure u is a column vector
        g0_scaled = np.sqrt(1 - alpha - beta) * G0

        # 2. Construct a wide matrix H such that V_new = H @ H.T
        H = np.hstack([g_prev_scaled, u, g0_scaled])

        # 3. Perform RQ decomposition: H = R @ Q

        R, _ = rq(H, mode="economic") # R will be an upper-triangular matrix

        # 4. Enforce positive diagonal convention for uniqueness
        signs = np.sign(np.diag(R))
        signs[signs == 0] = 1.0
        G_new = R * signs.reshape(-1, 1)  # Multiply rows of R by signs
    return G_new


def func_F_phi(alpha, beta, gamma, arguments):
    """
    Computes the function F(phi) of the data-based optimal forgetting, Eq. (17) of the paper.

    NOTE (Sep 2026): positions 7, 9, 11, 13 of `arguments` are now LOG-determinants of the triangular
    square-root factors (use logdet_tri), not raw determinants: det() of the 100+ dimensional factors
    under/overflows in double precision, which silently corrupted the optimisation.
    """
    (alpha_0, beta_0, gamma_0, delta_1, delta_0,
     gx, logdet_gx, gx_0, logdet_gx_0, gf, logdet_gf, gf_0, logdet_gf_0,
     V_t_1, V_t, V_0, L_t_1, L_t, L_0, zeta, kappa) = arguments

    N = len(gf[0])
    rho = len(gx[0])

    logdetV_tilde = _logdet(alpha*V_t_1 + beta*V_t + gamma*V_0)
    logdetL_tilde = _logdet(alpha*L_t_1 + beta*L_t + gamma*L_0)
    delta_tilde = alpha*delta_1 + beta*(delta_1+1) + gamma*delta_0

    f = alpha*(np.log(alpha)-np.log(alpha_0)) + beta*(np.log(beta)-np.log(beta_0)) + gamma*(np.log(gamma)-np.log(gamma_0))
    s = 0
    for j in range(1, N+1):
        s += - gammaln((delta_tilde-rho+N+2-j)/2) + alpha*gammaln((delta_1-rho+N+2-j)/2)              + beta*gammaln((delta_1+1-rho+N+2-j)/2) + gamma*gammaln((delta_0-rho+N+2-j)/2)
    f += s
    f += - (alpha+beta)*N*logdet_gx + beta*N/2*np.log(1+zeta) - gamma*N*logdet_gx_0 + N/2*logdetV_tilde    - ((alpha+beta)*(delta_1-rho+N+1)+beta)*logdet_gf - beta*((delta_1-rho+N+1)/2)*np.log(1+kappa/(1+zeta))    - gamma*(delta_0-rho+N+1)*logdet_gf_0 + (delta_tilde-rho+N+1)/2*logdetL_tilde
    return f

def map_to_simplex(y):
    # y is length-2 array
    p1 = np.exp(y[0])
    p2 = np.exp(y[1])
    z = 1.0
    denom = p1 + p2 + z
    alpha = p1 / denom
    beta  = p2 / denom
    gamma = z  / denom
    return alpha, beta, gamma

def objective_y(y, args):
    alpha, beta, gamma = map_to_simplex(y)
    return func_F_phi(alpha, beta, gamma, args)

def opt_forget_factors(args):
    y0 = np.array([0.0, 0.0])
    res = minimize(objective_y, y0, args=(args,), method='Nelder-Mead', options={'maxiter': 2000, 'disp': False})
    y_opt = res.x
    alpha, beta, gamma = map_to_simplex(y_opt)
    return alpha, beta, gamma

def func_for_delta0(t_bar, mu, delta0):
    # delta0 must be > 0
    if delta0 <= 0:
        return np.nan  # force solver to avoid non-positive domain
    term1 = 0.5 * np.log(mu)
    term2 = (0.5 * (1 - mu) * t_bar) / (t_bar + (1 - mu) * delta0)
    term3 = np.log(0.5 * delta0) - digamma(0.5 * delta0)
    term4 = -np.log(0.5 * (t_bar + delta0)) + digamma(0.5 * (t_bar + delta0))
    return term1 + term2 + term3 + term4

def find_delta0_integer(t_bar, mu, rho, max_int=1000):
    """
    Find integer delta0 >= 1 that minimizes func_for_delta0.
    """
    candidates = np.arange(rho+1, max_int+1)
    values = [func_for_delta0(t_bar, mu, d) for d in candidates]
    idx = np.nanargmin(np.abs(values))
    return candidates[idx], values[idx]

def opt_prior(y, t_bar, N, rho, mu, p):
    """
    Calculate the optimal prior (V_0, delta_0)
    :arg
        y: response variable
        t_bar: time to collect V_bar
        N: dim(y)
        rho: dim(x)
        mu: shrinkage parameter
        p: lag
    """
    # V_bar = np.zeros((N+rho, N+rho)) # Begin with zero prior
    # G_bar = V_bar.copy()
    V_0 = np.eye(N+rho)*1e-6 # start with very small V0 for numerical stability
    V_bar = V_0
    G_0 = cholesky(V_bar)
    G_bar = G_0
    a = 0
    b = 0
    max_lookback = 40

    for t in range(t_bar):
        start_idx = max(0, t - max_lookback)
        window = y[start_idx:t]
        x_t = indicators.build_step_regressor(window, p, t)
        d = np.concatenate((y[t], x_t))
        V_bar += np.outer(d, d)
        G_bar = update_G(G_bar, d, G_0, a, b)

    try:
        delta0_hat = find_delta0_integer(t_bar, mu, rho)
        delta0 = delta0_hat[0]
    except Exception as e:
        print("Solver failed:", e)


    Vyy_bar = V_bar[:N, :N]
    Vyx_bar = V_bar[:N, N:]
    Vxx_bar = V_bar[N:, N:]

    Gyy_bar = G_bar[:N, :N]
    Gyx_bar = G_bar[:N, N:]
    Gxx_bar = G_bar[N:, N:]

    Vyy0 = (mu*delta0/(t_bar+(1-mu)*delta0)*Vyy_bar +
            mu*t_bar/(t_bar*(1-mu)+(1-mu)**2*delta0)*Vyx_bar@np.linalg.inv(Vxx_bar)@Vyx_bar.T)
    Vyx0 = mu/(1-mu)*Vyx_bar
    Vxx0 = mu/(1-mu)*Vxx_bar


    Gyy0 = np.sqrt(mu*delta0/(t_bar+(1-mu)*delta0))*Gyy_bar
    Gyx0 = np.sqrt(mu/(1-mu))*Gyx_bar
    Gxx0 = np.sqrt(mu/(1-mu))*Gxx_bar

    V_0 = np.block([[Vyy0, Vyx0], [Vyx0.T, Vxx0]])
    G_0 = np.block([[Gyy0, Gyx0], [np.zeros_like(Gyx0.T), Gxx0]])

    return V_0, G_0, delta0

def get_likelihood(delta, t, rho_m, N, mu,
                   det_Lambda_log, det_Lambda0_log,
                   det_Vxx_log, det_Vxx0_log):
    """
    log-likelihood function for the GA
    """
    if rho_m == 0:
        return -np.inf
    gammaterm = 0.0
    for j in range(N):
        gammaterm += gammaln((delta + t - rho_m + N + 1 - j) / 2.0) - gammaln((delta - rho_m + N + 1 - j) / 2.0)

    ll = gammaterm - (N/2.0) * det_Vxx_log - (delta - rho_m + t + N)/2.0 * det_Lambda_log + (N/2.0) * det_Vxx0_log + (delta - rho_m + N)/2.0 * det_Lambda0_log

    return ll

def reduce_matrix(matrix, row_mask=None, col_mask=None):
    """
    Reduce matrix by keeping only rows/columns where mask == 1
    :arg
        matrix : Input matrix to be reduced
        row_mask : np.ndarray of 0s/1s (optional)
        col_mask : np.ndarray of 0s/1s (optional)
    :returns
        np.ndarray - reduced matrix
    """
    reduced_matrix = matrix

    if row_mask is not None:
        rows_to_keep = np.where(row_mask)[0]
        reduced_matrix = reduced_matrix[rows_to_keep, :]

    if col_mask is not None:
        cols_to_keep = np.where(col_mask)[0]
        reduced_matrix = reduced_matrix[:, cols_to_keep]

    return reduced_matrix

def mutate(regressor, p_mut):
    mutated = regressor.copy()
    for i in range(len(mutated)):
        if np.random.rand() < p_mut:
            mutated[i] = 1 - int(mutated[i])
    # ensure at least one included
    if not np.any(mutated):
        idx = np.random.randint(len(mutated))
        mutated[idx] = 1
    return mutated

def crossover(parent1, parent2):
    if len(parent1) < 2:
        return parent1.copy()
    cp = np.random.randint(1, len(parent1))
    return np.concatenate((parent1[:cp], parent2[cp:]))

def genetic_algorithm(Vyy, Vyy0, Vyx, Vyx0, Vxx, Vxx0, time_idx, d0, mu,
                      batch_size, p_mut, max_iter, decay_rate):
    """Performs the genetic algorithm on regressors"""
    
    Lambda = Lambda0 = Vyy0 - Vyx0@np.linalg.inv(Vxx0)@Vyx0.T
    n = Lambda.shape[0]  # dimension of augmented vector [y;x] is n? (here N?)
    m = Vxx.shape[0]
    print(f"GA: searching 2^{m} space. start p_mut={p_mut}, max_iter={max_iter}")

    # precompute logdets for Lambda and Lambda0
    logdet_Lambda = _logdet(Lambda)
    logdet_Lambda0 = _logdet(Lambda0)

    # initial parent = keep all
    parent = np.zeros(m, dtype=int)
    rho_ = np.sum(parent)

    # compute initial Vxx / Vxx0 logdets (full model)
    logdet_Vxx_full = _logdet(Vxx)
    logdet_Vxx0_full = _logdet(Vxx0)

    likelihood_max = get_likelihood(d0, time_idx, rho_, n, mu,
                                    logdet_Lambda, logdet_Lambda0,
                                    logdet_Vxx_full, logdet_Vxx0_full)
    # un-comment for plots
    # ll_history = []
    # pop_history = []

    iteration = 0
    while iteration < int(max_iter):
        mutations = [mutate(parent, p_mut) for _ in range(batch_size)]
        liks = []

        # un-comment for plots
        # likelihoods = []

        for mutated in mutations:
            rho_mut = int(np.sum(mutated))

            Vxx_m = reduce_matrix(Vxx, row_mask=mutated, col_mask=mutated)
            Vxx0_m = reduce_matrix(Vxx0, row_mask=mutated, col_mask=mutated)
            Vyx_m = reduce_matrix(Vyx, row_mask=None, col_mask=mutated)
            Vyx0_m = reduce_matrix(Vyx0, row_mask=None, col_mask=mutated)

            ld_Vxx_m = _logdet(Vxx_m)
            ld_Vxx0_m = _logdet(Vxx0_m)
            ld_Lambda_m = _logdet(Vyy - Vyx_m@np.linalg.inv(Vxx_m)@Vyx_m.T)
            ld_Lambda0_m = _logdet(Vyy0 - Vyx0_m@np.linalg.inv(Vxx0_m)@Vyx0_m.T)

            lk = get_likelihood(d0, time_idx, rho_mut, n, mu, ld_Lambda_m, ld_Lambda0_m, ld_Vxx_m, ld_Vxx0_m)
            # un-comment for plots
            # likelihoods.append(lk)

            liks.append((lk, mutated))

        best_mutation = max(liks, key=lambda x: x[0])[1].astype(int)

        # evaluate best_mutation
        rho_b = int(np.sum(best_mutation))

        Vxx_b = reduce_matrix(Vxx, row_mask=best_mutation, col_mask=best_mutation)
        Vxx0_b = reduce_matrix(Vxx0, row_mask=best_mutation, col_mask=best_mutation)
        Vyx_b = reduce_matrix(Vyx, row_mask=None, col_mask=best_mutation)
        Vyx0_b = reduce_matrix(Vyx0, row_mask=None, col_mask=best_mutation)

        ld_Vxx_b = _logdet(Vxx_b)
        ld_Vxx0_b = _logdet(Vxx0_b)
        ld_Lambda_b = _logdet(Vyy - Vyx_b@np.linalg.inv(Vxx_b)@Vyx_b.T)
        ld_Lambda0_b = _logdet(Vyy0 - Vyx0_b@np.linalg.inv(Vxx0_b)@Vyx0_b.T)

        lk_b = get_likelihood(d0, time_idx, rho_b, n, mu, ld_Lambda_b, ld_Lambda0_b, ld_Vxx_b, ld_Vxx0_b)

        if lk_b > likelihood_max:
            parent = best_mutation.copy()
            likelihood_max = lk_b
            # print(f"New best (mut): {parent}, lik={likelihood_max:.4f}")

        # crossover
        offspring = crossover(parent, best_mutation).astype(int)

        rho_off = int(np.sum(offspring))

        Vxx_off = reduce_matrix(Vxx, row_mask=offspring, col_mask=offspring)
        Vxx0_off = reduce_matrix(Vxx0, row_mask=offspring, col_mask=offspring)
        Vyx_off = reduce_matrix(Vyx, row_mask=None, col_mask=offspring)
        Vyx0_off = reduce_matrix(Vyx0, row_mask=None, col_mask=offspring)

        ld_Vxx_off = _logdet(Vxx_off)
        ld_Vxx0_off = _logdet(Vxx0_off)
        ld_Lambda_off = _logdet(Vyy - Vyx_off@np.linalg.inv(Vxx_off)@Vyx_off.T)
        ld_Lambda0_off = _logdet(Vyy0 - Vyx0_off@np.linalg.inv(Vxx0_off)@Vyx0_off.T)

        lk_off = get_likelihood(d0, time_idx, rho_off, n, mu, ld_Lambda_off, ld_Lambda0_off, ld_Vxx_off, ld_Vxx0_off)

        if lk_off > likelihood_max:
            parent = offspring.copy()
            likelihood_max = lk_off
            # print(f"New best (off): {parent}, lik={likelihood_max:.4f}")

        # un-comment for plots
        # if iteration % 5 == 0:
        #     pop_history.append(np.array(mutations))
        #     ll_history.append(np.array(likelihoods))
        
        # update mutation rate + iter
        p_mut *= decay_rate
        iteration += 1

    # OPTIONALLY: plot the results

    # n_iters = len(ll_history)
    # pop_size = len(ll_history[0])
    #
    # flat_pop = np.vstack(pop_history)
    # xticks = np.arange(n_iters) * 5
    # xtick_positions = np.arange(pop_size // 2, pop_size * n_iters, pop_size)
    # ll_array = np.array(ll_history)
    #
    # # --- Plot setup ---
    # fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=False, gridspec_kw={'height_ratios': [1, 1.5]})
    #
    # # --- Top: Likelihoods ---
    # for i in range(n_iters):
    #     ax1.scatter([i * 5] * pop_size, ll_array[i], color='tab:blue', alpha=0.7)
    # plt.gca().set_facecolor("white")
    # ax1.set_ylabel("log-likelihood")
    # ax1.set_title("Population Likelihoods")
    # ax1.grid(True)
    #
    # # --- Bottom: Binary Population Heatmap ---
    # # Transpose to shape (features, time points)
    # ax2.imshow(flat_pop.T, aspect='auto', cmap='Greys', interpolation='nearest')
    # ax2.set_ylabel("Regressor Index")
    # ax2.set_xlabel("Generation")
    # ax2.set_title("Population Feature Selection")
    #
    # ax2.set_xticks(xtick_positions)
    # ax2.set_xticklabels(xticks)
    #
    # plt.tight_layout()
    # plt.show()

    return parent, likelihood_max


def objective_omega(omega, d, sigma, a_prev):
    # e = d + omega ** 2 * sigma
    # x = d - d@np.linalg.inv(e)@d
    # return np.log(det(e)) + np.dot(a_prev, x@a_prev)
    e_inv = np.linalg.inv(d + omega ** 2 * sigma)
    return omega*np.trace(e_inv @ sigma) + omega* a_prev@d@e_inv@sigma@e_inv@d@a_prev

def get_omega(d, sigma, a_prev,
                      omega_min=1e-8, omega_max=1e3):
    """
    Minimizes the objective function directly.
    """
    res = minimize_scalar(
        objective_omega,
        args=(d, sigma, a_prev),
        bounds=(omega_min, omega_max),
        method='bounded'
    )
    if not res.success:
        raise RuntimeError(f"Minimization failed: {res.message}")
    return res.x

# def lprime_chol(omega, d, sigma, y_mu, a_prev):
#     e = d + 0.5 * omega**2 * sigma
#     L, lower = cho_factor(e)
#     b = 2.0 * d.dot(a_prev) + omega * y_mu
#
#     x = cho_solve((L, lower), b)
#     Y = cho_solve((L, lower), sigma)
#
#     trace_term = np.trace(Y)
#     quad_term = x.dot(sigma.dot(x))
#
#     return 0.5 * omega * trace_term - y_mu.dot(x) + 0.5 * omega * quad_term
#
#
# def get_omega(D, sigma, y_mu, a_prev):
#     sol = root_scalar(
#         lprime_chol,
#         args=(D, sigma, y_mu, a_prev),
#         bracket=[1e-6, 10.0],
#         method='brentq'
#     )
#     return sol.root

def sample_matrix_normal(p_hat, s, g_x, n=1, rng=None):
    """Sample matrix P from its posterior
    :arg
      p_hat : (N, rho) mean matrix
      s     : (N, N) positive-definite row-covariance (Sigma)
      V     : (rho, rho) positive-definite matrix appearing as in your formula (we use V so Sigma_col = V^{-1})
      n     : number of samples to draw
      rng   : np.random.Generator or None

    :return
      samples : (n, r, c) if n>1 else (r, c)
    """
    if rng is None:
        rng = np.random.default_rng()

    p_hat = np.asarray(p_hat)
    s = np.asarray(s)
    v_x = g_x@g_x.T
    v_x = np.asarray(v_x)
    r, c = p_hat.shape
    assert s.shape == (r, r)
    assert v_x.shape == (c, c)

    # Cholesky of S (lower triangular): S = L_s L_s^T
    s_inv = np.linalg.inv(s)
    L_s = cholesky(s_inv, lower=True)

    # Use Cholesky of V and triangular solve to get a factor of V^{-1} without explicit inverse:
    # V = L_v L_v^T  =>  V^{-1} = (L_v^{-1}) (L_v^{-1})^T
    L_v = cholesky(v_x, lower=True)
    # L_v_inv is lower triangular with L_v_inv @ L_v_inv.T = V^{-1}
    L_v_inv = solve_triangular(L_v, np.eye(c), lower=True)

    # draw standard normals Z ~ N(0, I) of shape (r, c) and transform
    if n == 1:
        z = rng.standard_normal(size=(r, c))
        p = p_hat + L_s @ z @ L_v_inv.T   # L_v_inv.T is the matching right factor
        return p
    else:
        samples = np.empty((n, r, c))
        for i in range(n):
            z = rng.standard_normal(size=(r, c))
            samples[i] = p_hat + L_s @ z @ L_v_inv.T
        return samples


def inv_and_logdet_spd(A, eps=1e-8):
    A = 0.5 * (A + A.T)  # enforce symmetry
    w, V = np.linalg.eigh(A)
    w_clipped = np.clip(w, eps, None)

    A_inv = (V / w_clipped) @ V.T
    logdet = np.sum(np.log(w_clipped))
    return A_inv, logdet

def func_F_for_H(phi, phi_0, h_new, h_prev):
    if not (0.0 < phi < 1.0):
        return np.inf

    try:
        h_prev_inv, logdet_p = inv_and_logdet_spd(h_prev)
        h_new_inv,  logdet_n = inv_and_logdet_spd(h_new)
    except np.linalg.LinAlgError:
        return np.inf

    h_tilde_inv = phi * h_prev_inv + (1 - phi) * h_new_inv

    # logdet of h_tilde_inv
    _, logdet_t = inv_and_logdet_spd(np.linalg.inv(h_tilde_inv))

    return (
        phi * np.log(phi / phi_0)
        + (1 - phi) * np.log((1 - phi) / (1 - phi_0))
        - 0.5 * logdet_t
        + 0.5 * phi * logdet_p
        + 0.5 * (1 - phi) * logdet_n
    )



def optimize_H(phi_0, h_prev, h_new):
    res = minimize_scalar(
        func_F_for_H,
        bounds=(1e-6, 1 - 1e-6),
        args=(phi_0, h_new, h_prev),
        method="bounded"
    )

    phi_opt = res.x
    # return phi_opt * h_prev + (1 - phi_opt) * h_new, phi_opt
    return phi_opt * h_prev + (1 - phi_opt) * h_new, phi_opt


def func_F_forecast(phi, phi0, y_hat, v_hat):
  """
  arg:
    phi: numpy array of mixing factors
    phi0: numpy array of prior mixing factors
    y_hat: numpy array of individual forecasts
    v_hat: numpy array of individual variances
  returns:
    F(phi) for forecast mixing
  """
  kl = 0
  for i in range(len(phi)):
    kl += phi[i]*(np.log(phi[i])-np.log(phi0[i]))
  f = 2*kl

  v = 1/np.sum(phi / v_hat)
  y = np.sum(y_hat * phi / v_hat)

  for i in range(len(phi)):
    f += phi[i]*y_hat[i]**2/v_hat[i] + phi[i]*np.log(v_hat[i])

  f += -np.log(v) - y**2*v

  return f


def opt_forecast_weights(y_hat, v_hat, phi0, n_restarts=200, seed=0):
    """
    Finds phi minimizing func_F_forecast subject to phi >= 0, sum(phi) = 1.
    Uses multiple random restarts with SLSQP to avoid local minima.
    """
    k     = len(y_hat)
    y_hat = np.array(y_hat, dtype=float)
    v_hat = np.array(v_hat, dtype=float)
    phi0  = np.array(phi0,  dtype=float)
    phi0  = phi0 / phi0.sum()
    rng   = np.random.default_rng(seed)

    def stable_objective(phi):
        # Clip inside objective so log never sees 0,
        # without blocking the optimizer from reaching boundaries
        phi_safe = np.clip(phi, 1e-300, 1.0)
        return func_F_forecast(phi_safe, phi0, y_hat, v_hat)

    constraints = {'type': 'eq', 'fun': lambda phi: np.sum(phi) - 1.0}
    bounds      = [(0.0, 1.0)] * k

    best_val    = np.inf
    best_phi    = phi0.copy()

    # Starting points: phi0, uniform, and random Dirichlet samples
    starts = [phi0, np.ones(k) / k]
    starts += [rng.dirichlet(np.ones(k)) for _ in range(n_restarts)]

    for phi_init in starts:
        phi_init = np.array(phi_init, dtype=float)
        phi_init = phi_init / phi_init.sum()
        try:
            result = minimize(stable_objective, phi_init,
                              method='SLSQP',
                              bounds=bounds,
                              constraints=constraints,
                              options={'ftol': 1e-12,
                                       'maxiter': 2000,
                                       'disp': False})
            if result.success and result.fun < best_val:
                best_val = result.fun
                best_phi = result.x
        except Exception:
            continue

    # Clean up numerical noise
    best_phi = np.clip(best_phi, 0.0, 1.0)
    best_phi /= best_phi.sum()
    return best_phi


def compute_eta(G_y_prev, G_x_prev, y, y_hat, x, delta_prev, rho, N=1):
    """
    Computes the stress signal eta_t in [0,1].

    Args:
        G_y_prev:  Upper triangular G_y from previous step (N x N)
        G_x_prev:  Upper triangular G_x from previous step (rho x rho)
        y:         Current response vector (N,)
        y_hat:     Current prediction vector (N,)
        x:         Current regressor vector (rho,)
        delta_prev: Counting statistic from previous step
        rho:       Number of regressors (l_z in your notebook)
        N:         Response dimension (n in your notebook)

    Returns:
        eta_t: stress signal in [0, 1]
    """
    e_hat = y - y_hat

    G_y_inv_e = solve_triangular(G_y_prev, e_hat, lower=False)
    G_x_inv_x = solve_triangular(G_x_prev, x, lower=False)

    kappa = float(G_y_inv_e @ G_y_inv_e)  # e' * Lambda^{-1} * e
    zeta = float(G_x_inv_x @ G_x_inv_x)  # x' * V_x^{-1} * x

    # Hotelling T^2, corrected for regressor leverage
    df1 = N
    df2 = delta_prev - rho + 1  # must be > 0

    if df2 <= 0:
        # Not enough data yet to have a meaningful reference distribution
        return 0.0

    T2 = (delta_prev - rho + N + 1) / (N * (1 + zeta)) * kappa

    F_stat = T2 * df2 / (df1 * (delta_prev - rho + N + 1))

    eta = f_dist.cdf(F_stat, df1, df2)
    return eta

# ---------------------------------------------------------------------------------------------
# Revised ideal (MK, Nov 2026): m^I keeps the model covariance and replaces the conditional mean
# of the returns by omega * a_t, so KLD(m||m^I) = 0.5 (omega a - mu)' W (omega a - mu) with
# W = Sigma^{-1}.  With the ideal rule r^I = N(a_prev, D^{-1}) the inner minimisation over the
# rules is analytic and
#     2 * min_r D(p_r||p^I) = J(omega) = ln|E| - ln|D| + c - b' E^{-1} b,
#     E = D + omega^2 W,  b = D a_prev + omega W mu,  c = a_prev' D a_prev + mu' W mu,
#     0.5 dJ/domega = phi(omega) = omega tr(E^{-1}W) + omega b'E^{-1}W E^{-1}b - mu' W E^{-1}b.
# J(0) = mu'W mu, J grows like 2N ln(omega), and phi(0) = -mu'W a_prev.  The outer maximisation of
# (20) is therefore still unbounded, while the maximisation of the integral displayed in (20),
# i.e. the minimisation of J, has an interior solution whenever mu'W a_prev > 0.
# See tests/test_new_ideal.py for the verification of every step.
# ---------------------------------------------------------------------------------------------

def _ideal_sv(w_mat, mu, tilt_mat=None):
    """Quadratic weight S and linear vector v of the mismatch term

        KLD(a) = 0.5 (omega T a - mu)' W (omega T a - mu)
               = 0.5 (omega^2 a' S a - 2 omega a' v) + const,
        S = T' W T,  v = T' W mu,

    with T = I for the ideal of the note (mean omega*a_t) and T = Sigma for the exponential-tilt
    ideal (mean omega*Sigma*a_t), which together with W = Sigma^{-1} reproduces the loss of the
    published paper, -omega a'mu + omega^2 a'Sigma a, with an elicited omega."""
    w_mat = np.asarray(w_mat, float)
    mu = np.asarray(mu, float).ravel()
    if tilt_mat is None:
        return w_mat, w_mat @ mu
    t = np.asarray(tilt_mat, float)
    return t.T @ w_mat @ t, t.T @ (w_mat @ mu)


def kld_ideal_J(omega, d, w_mat, mu, a_prev, tilt_mat=None):
    """J(omega) = 2 * min_r D(p_r||p^I) for the revised ideal (up to omega-independent terms)."""
    s_mat, v = _ideal_sv(w_mat, mu, tilt_mat)
    e = d + omega ** 2 * s_mat
    b = d @ a_prev + omega * v
    sign, ld_e = np.linalg.slogdet(e)
    if sign <= 0:
        return np.inf
    _, ld_d = np.linalg.slogdet(d)
    c = a_prev @ d @ a_prev + mu @ w_mat @ mu
    return ld_e - ld_d + c - b @ np.linalg.solve(e, b)


def kld_ideal_phi(omega, d, w_mat, mu, a_prev, tilt_mat=None):
    """phi(omega) = 0.5 dJ/domega; the elicited omega is its root (or 0). phi(0) = -v'a_prev."""
    s_mat, v = _ideal_sv(w_mat, mu, tilt_mat)
    e = d + omega ** 2 * s_mat
    b = d @ a_prev + omega * v
    ei_b = np.linalg.solve(e, b)
    tr = np.trace(np.linalg.solve(e, s_mat))
    return omega * tr + omega * (ei_b @ s_mat @ ei_b) - v @ ei_b


def get_omega_ideal(d, w_mat, mu, a_prev, omega_cap=1e8, tilt_mat=None):
    """Elicited risk weight under the revised ideal: the stationary point of J in (0, omega_cap).

    Returns 0.0 when phi(0) = -mu'W a_prev >= 0, i.e. when the forecast of the currently held
    portfolio is not attractive; then the ideal 'zero return' is the closest reachable one and the
    loss reduces to the transaction cost, so the policy holds its position."""
    d = np.asarray(d, float)
    w_mat = np.asarray(w_mat, float)
    mu = np.asarray(mu, float).ravel()
    a_prev = np.asarray(a_prev, float).ravel()

    if kld_ideal_phi(0.0, d, w_mat, mu, a_prev, tilt_mat) >= 0.0:
        return 0.0

    # bracket: phi(0) < 0 and phi ~ N/omega > 0 for large omega, so the root is bracketed by
    # doubling from the scale at which omega^2 W balances D
    s_mat, _ = _ideal_sv(w_mat, mu, tilt_mat)
    scale = np.sqrt(max(np.trace(d), 1e-300) / max(np.trace(s_mat), 1e-300))
    lo, hi = 0.0, max(scale, 1e-12)
    for _ in range(200):
        if kld_ideal_phi(hi, d, w_mat, mu, a_prev, tilt_mat) > 0.0:
            break
        lo = hi
        hi *= 2.0
        if hi > omega_cap:
            return float(omega_cap)
    else:
        return float(omega_cap)

    try:
        sol = root_scalar(kld_ideal_phi, args=(d, w_mat, mu, a_prev, tilt_mat),
                          bracket=[lo, hi], method='brentq', xtol=1e-14, rtol=1e-12)
        if sol.converged and sol.root > 0:
            return float(sol.root)
    except (ValueError, RuntimeError):
        pass
    res = minimize_scalar(kld_ideal_J, args=(d, w_mat, mu, a_prev, tilt_mat), bounds=(0.0, hi), method='bounded')
    return float(max(res.x, 0.0))


def simplex_sample(n, m=1024, seed=0):
    """Fixed uniform (Dirichlet(1,...,1)) sample of the action set Omega = {a >= 0, 1'a = 1}."""
    rng = np.random.default_rng(seed)
    a = rng.gamma(1.0, 1.0, size=(m, n))
    return a / a.sum(axis=1, keepdims=True)


def _log_z_simplex(omega, pts_cost, pts_quad, pts_lin):
    """ln of the Monte-Carlo estimate of int_Omega r^I(a) exp[-KLD(a)] da, up to an
    omega-independent factor. Vectorised in omega."""
    omega = np.atleast_1d(np.asarray(omega, float))
    val = -0.5 * (pts_cost[:, None] + omega[None, :] ** 2 * pts_quad[:, None]
                  - 2.0 * omega[None, :] * pts_lin[:, None])
    mx = val.max(axis=0)
    out = mx + np.log(np.mean(np.exp(val - mx[None, :]), axis=0))
    return out


def get_omega_ideal_simplex(d, w_mat, mu, a_prev, pts, n_grid=81, n_refine=40, tilt_mat=None):
    """Elicited risk weight under the revised ideal with the action constraint a in Omega respected.

    The inner minimisation over the rules r supported on Omega gives
        min_r D(p_r||p^I) = -ln int_Omega r^I(a) exp[-KLD(m||m^I)(a)] da + const(omega),
    so the elicitation maximises that integral, which is exactly the quantity displayed in (20) of
    the paper. On the bounded Omega the integral has an interior maximum: it is finite at omega = 0
    and tends to 0 as omega -> infinity, because no a in Omega can realise an unbounded ideal return.
    The integral is estimated on a fixed uniform sample of Omega (`pts`), which makes it a smooth,
    cheap function of omega; the maximiser is located on a logarithmic grid and refined by golden
    section."""
    d = np.asarray(d, float)
    w_mat = np.asarray(w_mat, float)
    mu = np.asarray(mu, float).ravel()
    a_prev = np.asarray(a_prev, float).ravel()

    s_mat, v = _ideal_sv(w_mat, mu, tilt_mat)
    dev = pts - a_prev[None, :]
    pts_cost = np.einsum('ij,jk,ik->i', dev, d, dev)
    ps = pts @ s_mat
    pts_quad = np.einsum('ij,ij->i', ps, pts)
    pts_lin = pts @ v

    # the natural scale of omega: the ideal return per unit weight that the forecast can support
    scale = float(np.sum(np.maximum(mu, 0.0)))
    if tilt_mat is not None:
        scale = max(scale, float(np.abs(v).sum() / max(np.trace(s_mat) / len(mu), 1e-300)))
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.abs(mu).max()) if np.any(mu) else 1.0
        if scale <= 0:
            return 0.0
    grid = np.concatenate(([0.0], np.logspace(np.log10(scale) - 3.0, np.log10(scale) + 3.0, n_grid)))
    vals = _log_z_simplex(grid, pts_cost, pts_quad, pts_lin)
    k = int(np.argmax(vals))
    if k == 0:
        return 0.0
    lo = grid[k - 1]
    hi = grid[min(k + 1, len(grid) - 1)]

    # golden-section maximisation of a unimodal ln Z on [lo, hi]
    gr = 0.6180339887498949
    x1 = hi - gr * (hi - lo)
    x2 = lo + gr * (hi - lo)
    f1 = _log_z_simplex(x1, pts_cost, pts_quad, pts_lin)[0]
    f2 = _log_z_simplex(x2, pts_cost, pts_quad, pts_lin)[0]
    for _ in range(n_refine):
        if f1 < f2:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + gr * (hi - lo)
            f2 = _log_z_simplex(x2, pts_cost, pts_quad, pts_lin)[0]
        else:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - gr * (hi - lo)
            f1 = _log_z_simplex(x1, pts_cost, pts_quad, pts_lin)[0]
        if hi - lo < 1e-12 * max(1.0, hi):
            break
    return float(0.5 * (lo + hi))


# ---------------------------------------------- aggregate (scalar) ideal, Nov 2026
# The ideal is stated on the decided scalar, the portfolio return z = a'y, instead of on y.
# The model induces N(a'mu, a'Sigma a) and the ideal is N(omega, sig2), so, unlike an ideal on
# y, the divergence penalises the true portfolio variance a'Sigma a, tracks the forecast rather
# than levering it, and is dimensionless. Derivation and checks: tests/test_scalar_ideal.py.


def _scalar_m(sigma, mu):
    """Second-moment matrix M = Sigma + mu mu' of the one-step return."""
    sigma = np.asarray(sigma, float)
    mu = np.asarray(mu, float).ravel()
    m_mat = sigma + np.outer(mu, mu)
    return 0.5 * (m_mat + m_mat.T)


def kld_scalar(a, sigma, mu, omega, sig2):
    """D(N(a'mu, a'Sigma a) || N(omega, sig2)), the divergence of the induced portfolio returns."""
    a = np.asarray(a, float).ravel()
    sigma = np.asarray(sigma, float)
    mu = np.asarray(mu, float).ravel()
    v = float(a @ sigma @ a)
    if v <= 0.0:
        return np.inf
    return 0.5 * (np.log(sig2 / v) + (v + (float(a @ mu) - omega) ** 2) / sig2 - 1.0)


def loss_scalar(a, a_prev, d, sigma, mu, omega, sig2, barrier=True):
    """Loss of the aggregate ideal (twice the sum of both divergences, constants dropped):

        L(a) = (a-a_prev)'D(a-a_prev) + [a'M a - 2 omega mu'a]/sig2 - ln(a'Sigma a).

    The log term is the only non-quadratic part. barrier=False drops it, which is what keeps the
    optimal decision rule Gaussian and the closed form for omega exact.
    """
    a = np.asarray(a, float).ravel()
    a_prev = np.asarray(a_prev, float).ravel()
    dev = a - a_prev
    m_mat = _scalar_m(sigma, mu)
    out = float(dev @ d @ dev) + (float(a @ m_mat @ a) - 2.0 * omega * float(a @ mu)) / sig2
    if barrier:
        v = float(a @ np.asarray(sigma, float) @ a)
        out -= np.log(max(v, 1e-300))
    return out


def kld_scalar_J(omega, d, sigma, mu, a_prev, sig2):
    """J(omega) = -2 ln int r^I(a) exp[-D(a)] da, barrier excluded, omega-free terms dropped.

    M carries no omega, so E = D + M/sig2 is omega-free and the log-determinant leaves the
    elicitation. What remains is a strictly convex parabola: max_omega is +infinity, and the
    integral displayed in (20) has a unique interior maximum (get_omega_scalar).
    """
    d = np.asarray(d, float)
    mu = np.asarray(mu, float).ravel()
    a_prev = np.asarray(a_prev, float).ravel()
    e = d + _scalar_m(sigma, mu) / sig2
    b = d @ a_prev + (omega / sig2) * mu
    return omega ** 2 / sig2 - float(b @ np.linalg.solve(e, b))


def get_omega_scalar(d, sigma, mu, a_prev, sig2):
    """Elicited target return: the maximiser of the elicitation integral over R^N, in closed form

        omega* = sig2 (mu'E^-1 D a_prev) / (sig2 - mu'E^-1 mu),   E = D + M/sig2.

    The denominator is positive for every forecast and covariance, so omega* is always finite. It
    may be negative, and tends to mu'a_prev as sig2 -> infinity.
    """
    d = np.asarray(d, float)
    mu = np.asarray(mu, float).ravel()
    a_prev = np.asarray(a_prev, float).ravel()
    e = d + _scalar_m(sigma, mu) / sig2
    ei_mu = np.linalg.solve(e, mu)
    den = sig2 - float(mu @ ei_mu)
    if den <= 0.0:                      # unreachable analytically; guard against rounding
        return float(mu @ a_prev)
    return float(sig2 * (ei_mu @ (d @ a_prev)) / den)


def _log_z_scalar_simplex(omega, pts_cost, pts_quad, pts_lin, sig2):
    """ln of the Monte-Carlo estimate of int_Omega r^I(a) exp[-L_quad(a)] da, up to an
    omega-independent factor. Vectorised in omega, which may be negative here."""
    omega = np.atleast_1d(np.asarray(omega, float))
    val = (-0.5 * (pts_cost[:, None] + pts_quad[:, None] / sig2)
           + omega[None, :] * pts_lin[:, None] / sig2
           - 0.5 * omega[None, :] ** 2 / sig2)
    mx = val.max(axis=0)
    return mx + np.log(np.mean(np.exp(val - mx[None, :]), axis=0))


def get_omega_scalar_simplex(d, sigma, mu, a_prev, sig2, pts, n_grid=161, n_refine=60):
    """The same elicitation restricted to the action set Omega = {a >= 0, 1'a = 1}.

    ln Z is strictly concave in omega for any realistic forecast spread, so a symmetric grid
    (omega may be negative) followed by golden section locates the maximiser.
    """
    d = np.asarray(d, float)
    sigma = np.asarray(sigma, float)
    mu = np.asarray(mu, float).ravel()
    a_prev = np.asarray(a_prev, float).ravel()

    m_mat = _scalar_m(sigma, mu)
    dev = pts - a_prev[None, :]
    pts_cost = np.einsum('ij,jk,ik->i', dev, d, dev)
    pts_quad = np.einsum('ij,ij->i', pts @ m_mat, pts)
    pts_lin = pts @ mu

    scale = float(np.abs(mu).max())
    if not np.isfinite(scale) or scale <= 0.0:
        return 0.0
    lo, hi = -4.0 * scale, 4.0 * scale
    grid = np.linspace(lo, hi, n_grid)
    vals = _log_z_scalar_simplex(grid, pts_cost, pts_quad, pts_lin, sig2)
    k = int(np.argmax(vals))
    lo = grid[max(k - 1, 0)]
    hi = grid[min(k + 1, n_grid - 1)]

    gr = 0.6180339887498949
    x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    f1 = _log_z_scalar_simplex(x1, pts_cost, pts_quad, pts_lin, sig2)[0]
    f2 = _log_z_scalar_simplex(x2, pts_cost, pts_quad, pts_lin, sig2)[0]
    for _ in range(n_refine):
        if f1 < f2:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + gr * (hi - lo)
            f2 = _log_z_scalar_simplex(x2, pts_cost, pts_quad, pts_lin, sig2)[0]
        else:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - gr * (hi - lo)
            f1 = _log_z_scalar_simplex(x1, pts_cost, pts_quad, pts_lin, sig2)[0]
        if hi - lo < 1e-14 * max(1.0, abs(hi)):
            break
    return float(0.5 * (lo + hi))


def ideal_variance(mode, sigma, a_prev):
    """Ideal return variance sig2 of the aggregate ideal.

        'current'      a_prev'Sigma a_prev, the variance of the portfolio held
        'hyperplane'   [1'Sigma^-1 1]^-1 = min over {1'a = 1} of a'Sigma a  (MK's (1))
        'simplex_min'  the same minimum over Omega = {a >= 0, 1'a = 1}, i.e. what is reachable
        'max_diag'     max_i Sigma_ii, the most volatile single asset

    The choice fixes the sign of 1/sig2 - 1/v over the action set, hence whether the ideal pulls
    towards minimum variance, holds the portfolio where it is, or raises variance by concentrating.
    With the barrier frozen it only weights risk against cost.
    """
    sigma = np.asarray(sigma, float)
    sigma = 0.5 * (sigma + sigma.T)
    a_prev = np.asarray(a_prev, float).ravel()
    n = len(a_prev)
    if mode == 'current':
        return max(float(a_prev @ sigma @ a_prev), 1e-18)
    if mode == 'hyperplane':
        one = np.ones(n)
        return max(1.0 / float(one @ np.linalg.solve(sigma, one)), 1e-18)
    if mode == 'max_diag':
        return max(float(np.max(np.diag(sigma))), 1e-18)
    if mode == 'simplex_min':
        res = minimize(lambda a: a @ sigma @ a, np.ones(n) / n, jac=lambda a: 2.0 * (sigma @ a),
                       method='SLSQP', bounds=[(0.0, 1.0)] * n,
                       constraints=({'type': 'eq', 'fun': lambda a: a.sum() - 1.0,
                                     'jac': lambda a: np.ones(n)},),
                       options={'maxiter': 300, 'ftol': 1e-16})
        if res.x is not None and np.all(np.isfinite(res.x)):
            a = np.maximum(res.x, 0.0)
            if a.sum() > 0:
                a = a / a.sum()
                return max(float(a @ sigma @ a), 1e-18)
        return max(float(a_prev @ sigma @ a_prev), 1e-18)
    raise ValueError(mode)
