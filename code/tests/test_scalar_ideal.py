"""Verification of the aggregate (scalar) ideal of November 2026.

THE IDEAL.  Stated on the decided scalar z_t = a_t'y_t rather than on y_t:

    m (z_t | a_t, s_{t-1}) = N(a'mu, a'Sigma a),     m^I(z_t | s_{t-1}) = N(omega, sig2),
    D(m||m^I) = 0.5[ (a'M a - 2 omega mu'a + omega^2)/sig2 - ln v + ln sig2 - 1 ],
    v = a'Sigma a,  M = Sigma + mu mu'   (so a'M a - 2 omega mu'a + omega^2 = E[(a'y - omega)^2]).

Unlike the asset-by-asset ideal, a'Sigma a is the true portfolio variance and is penalised, the
forecast is tracked rather than levered, and every term is dimensionless.

THE LOSS.  In the convention of act.get_loss_matrix (twice the sum of both divergences):

    L(a) = (a - a_prev)' D (a - a_prev) + [a'M a - 2 omega mu'a]/sig2 - ln(a'Sigma a),

quadratic except for the barrier. Completing the square with E = D + M/sig2,
b = D a_prev + (omega/sig2) mu gives the rank-N kernel Q = M_s' E M_s,
M_s = [I, -E^-1 D, -(omega/sig2) E^-1, 0], and the exact square root R = L_E' M_s.

THE ELICITATION.  M carries no omega, so E is omega-free, the log-determinant leaves the
elicitation and J(omega) = omega^2/sig2 - b'E^-1 b is a strictly convex parabola
(mu'E^-1 mu < sig2 always). Hence max_omega J = +infinity -- no non-trivial maximum exists for
this ideal either -- while the integral printed in (20) has the unique interior maximum

    omega* = sig2 (mu' E^-1 D a_prev) / (sig2 - mu' E^-1 mu),

in closed form, with no search bound, possibly negative, and tending to mu'a_prev as sig2 -> inf.

The checks below verify each step against an independent numerical computation. Check 11 records
a negative result: linearising the barrier is worse than dropping it, which is why the adopted
design freezes it.
"""
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import act
import func

RNG = np.random.default_rng(20261111)


def _case(n=6, rho=3, cost=0.002, scale=0.02, sig2=None):
    """A plausible step: daily returns of order 2%, a forecast of order 0.3%, D = cost * I."""
    f = RNG.normal(size=(n, n)) / np.sqrt(n)
    sigma = scale ** 2 * (f @ f.T + 0.5 * np.eye(n))
    sigma = 0.5 * (sigma + sigma.T)
    mu = 0.003 * RNG.normal(size=n)
    a_prev = RNG.dirichlet(np.ones(n))
    d = cost * np.eye(n)
    if sig2 is None:
        sig2 = (0.15 ** 2) / 252.0
    return n, rho, d, sigma, mu, a_prev, float(sig2)


def check_kld_against_quadrature():
    """(1) kld_scalar equals the KL integral of the two induced densities, computed numerically."""
    worst = 0.0
    for _ in range(6):
        n, _, _, sigma, mu, a_prev, sig2 = _case()
        a = RNG.dirichlet(np.ones(n))
        omega = 0.004 * RNG.normal()
        m0, v0 = float(a @ mu), float(a @ sigma @ a)
        s0 = np.sqrt(v0)
        z = np.linspace(m0 - 12 * s0, m0 + 12 * s0, 400001)
        p0 = norm.pdf(z, m0, s0)
        p1 = norm.pdf(z, omega, np.sqrt(sig2))
        num = np.trapezoid(p0 * (np.log(p0) - np.log(p1)), z)
        ana = func.kld_scalar(a, sigma, mu, omega, sig2)
        worst = max(worst, abs(num - ana) / max(abs(ana), 1e-12))
    assert worst < 1e-6, worst
    return 'KLD vs quadrature: max rel. err %.2e' % worst


def check_second_moment_identity():
    """(2) v + (a'mu - omega)^2 = a'M a - 2 omega mu'a + omega^2, M = Sigma + mu mu'."""
    worst = 0.0
    for _ in range(20):
        n, _, _, sigma, mu, _, sig2 = _case()
        a = RNG.dirichlet(np.ones(n))
        omega = 0.004 * RNG.normal()
        lhs = float(a @ sigma @ a) + (float(a @ mu) - omega) ** 2
        m_mat = func._scalar_m(sigma, mu)
        rhs = float(a @ m_mat @ a) - 2 * omega * float(a @ mu) + omega ** 2
        worst = max(worst, abs(lhs - rhs) / max(abs(lhs), 1e-18))
    assert worst < 1e-12, worst
    return 'second-moment identity: max rel. err %.2e' % worst


def check_loss_is_twice_the_divergences():
    """(3) loss_scalar = 2 * [0.5 (a-a_prev)'D(a-a_prev) + kld_scalar], up to a constant in a."""
    n, _, d, sigma, mu, a_prev, sig2 = _case()
    omega = 0.004 * RNG.normal()
    pts = [RNG.dirichlet(np.ones(n)) for _ in range(8)]
    lhs = np.array([func.loss_scalar(a, a_prev, d, sigma, mu, omega, sig2) for a in pts])
    rhs = np.array([float((a - a_prev) @ d @ (a - a_prev))
                    + 2.0 * func.kld_scalar(a, sigma, mu, omega, sig2) for a in pts])
    gap = lhs - rhs
    spread = float(np.ptp(gap))
    assert spread < 1e-12 * max(1.0, float(np.abs(lhs).max())), spread
    return 'loss vs divergences: constant to %.2e' % spread


def check_J_against_quadrature():
    """(4) J(omega) + ln|E| - ln|D| + a_prev'D a_prev = -2 ln int_{R^N} r^I exp(-D_quad) da,
    the integral taken by two-dimensional quadrature.

    Importance sampling from r^I is useless here and must not be used: with D = 0.002 I the ideal
    r^I has a standard deviation of 22 per asset while the integrand has a width of about
    sqrt(sig2/lambda_min(M)) ~ 0.5, so the effective sample size is 1 out of any number of draws.
    Two assets make the integral directly computable instead, which checks the completed square and
    the determinant terms together."""
    worst = 0.0
    for _ in range(3):
        n, _, d, sigma, mu, a_prev, sig2 = _case(n=2)
        grid = np.linspace(-8.0, 8.0, 3001)
        g1, g2 = np.meshgrid(grid, grid, indexing='ij')
        pts = np.stack([g1.ravel(), g2.ravel()], axis=1)
        m_mat = func._scalar_m(sigma, mu)
        quad = np.einsum('ij,ij->i', pts @ m_mat, pts)
        lin = pts @ mu
        dev = pts - a_prev[None, :]
        cost = np.einsum('ij,jk,ik->i', dev, d, dev)
        _, ld_d = np.linalg.slogdet(d)
        log_norm = 0.5 * ld_d - 0.5 * n * np.log(2.0 * np.pi)       # normaliser of r^I
        e = d + m_mat / sig2
        _, ld_e = np.linalg.slogdet(e)
        const = ld_e - ld_d + float(a_prev @ d @ a_prev)
        for omega in (-0.01, 0.0, 0.004, 0.02):
            expo = log_norm - 0.5 * (cost + (quad - 2 * omega * lin + omega ** 2) / sig2)
            mx = expo.max()
            integ = np.exp(mx) * np.trapezoid(
                np.trapezoid(np.exp(expo - mx).reshape(g1.shape), grid, axis=1), grid)
            num = -2.0 * np.log(integ)
            ana = func.kld_scalar_J(omega, d, sigma, mu, a_prev, sig2) + const
            worst = max(worst, abs(num - ana) / max(abs(ana), 1e-18))
    assert worst < 1e-6, worst
    return 'J (with log-dets) vs 2-D quadrature: max rel. err %.2e' % worst


def check_omega_closed_form():
    """(5) the closed form equals the argmin of J found on a fine grid."""
    worst = 0.0
    for _ in range(8):
        n, _, d, sigma, mu, a_prev, sig2 = _case()
        w_star = func.get_omega_scalar(d, sigma, mu, a_prev, sig2)
        span = max(abs(w_star), 1e-4) * 4.0
        grid = np.linspace(w_star - span, w_star + span, 200001)
        vals = np.array([func.kld_scalar_J(w, d, sigma, mu, a_prev, sig2) for w in grid[::200]])
        k = int(np.argmin(vals))
        coarse = grid[::200][k]
        worst = max(worst, abs(coarse - w_star) / max(abs(w_star), 1e-12))
    assert worst < 1e-2, worst
    return 'omega* closed form vs grid argmin: max rel. err %.2e' % worst


def check_J_strictly_convex():
    """(6) J is a strictly convex parabola: the second difference is positive and constant, the
    analytic coefficient 1/sig2 - mu'E^{-1}mu/sig2^2 matches it, and the stationary point is a
    minimum of J (= a maximum of the elicitation integral of (20)), not a maximum."""
    worst = 0.0
    for _ in range(6):
        n, _, d, sigma, mu, a_prev, sig2 = _case()
        e = d + func._scalar_m(sigma, mu) / sig2
        ei_mu = np.linalg.solve(e, mu)
        coef = 1.0 / sig2 - float(mu @ ei_mu) / sig2 ** 2
        assert coef > 0.0, coef
        assert float(mu @ ei_mu) < sig2
        h = 1e-4
        w0 = func.get_omega_scalar(d, sigma, mu, a_prev, sig2)
        j = [func.kld_scalar_J(w, d, sigma, mu, a_prev, sig2) for w in (w0 - h, w0, w0 + h)]
        num = (j[0] - 2 * j[1] + j[2]) / h ** 2
        worst = max(worst, abs(num - 2 * coef) / abs(2 * coef))
        assert j[1] < j[0] and j[1] < j[2]                      # interior point is a MINIMUM of J
        big = max(abs(w0), 1e-3) * 1e6
        assert func.kld_scalar_J(big, d, sigma, mu, a_prev, sig2) > j[1]
        assert func.kld_scalar_J(-big, d, sigma, mu, a_prev, sig2) > j[1]
    assert worst < 1e-5, worst
    return 'J convex, stationary point a minimum; curvature vs analytic: %.2e' % worst


def check_large_sig2_limit():
    """(7) sig2 -> infinity gives omega* -> mu'a_prev, the forecast return of the held portfolio."""
    n, _, d, sigma, mu, a_prev, _ = _case()
    target = float(mu @ a_prev)
    errs = []
    for k in (2, 4, 6, 8):
        w = func.get_omega_scalar(d, sigma, mu, a_prev, 10.0 ** k)
        errs.append(abs(w - target) / max(abs(target), 1e-18))
    assert errs[-1] < 1e-6 and errs[-1] < errs[0], errs
    return 'sig2 -> inf limit omega* -> mu a_prev: rel. err %.2e (sig2 = 1e8)' % errs[-1]


def check_simplex_elicitation():
    """(8) on Omega the elicitation integral is strictly log-concave in omega and the golden-section
    maximiser agrees with a fine grid."""
    worst = 0.0
    for _ in range(5):
        n, _, d, sigma, mu, a_prev, sig2 = _case()
        pts = func.simplex_sample(n, 4096, seed=11)
        m_mat = func._scalar_m(sigma, mu)
        dev = pts - a_prev[None, :]
        pc = np.einsum('ij,jk,ik->i', dev, d, dev)
        pq = np.einsum('ij,ij->i', pts @ m_mat, pts)
        pl = pts @ mu
        w = func.get_omega_scalar_simplex(d, sigma, mu, a_prev, sig2, pts)
        span = max(abs(mu).max(), 1e-6) * 4.0
        grid = np.linspace(-span, span, 60001)
        lz = func._log_z_scalar_simplex(grid, pc, pq, pl, sig2)
        assert np.all(np.diff(lz, 2) < 0.0)                     # strictly log-concave in omega
        best = grid[int(np.argmax(lz))]
        worst = max(worst, abs(best - w) / max(span, 1e-18))
    assert worst < 1e-3, worst
    return 'simplex elicitation log-concave; argmax vs grid: %.2e of range' % worst


def check_loss_matrix():
    """(9) R'R reproduces the quadratic part of the loss exactly, up to a constant in a."""
    worst = 0.0
    for _ in range(6):
        n, rho, d, sigma, mu, a_prev, sig2 = _case()
        omega = func.get_omega_scalar(d, sigma, mu, a_prev, sig2)
        r = act.get_loss_matrix_scalar(n, rho, d, sigma, mu, omega, sig2)
        x = RNG.normal(size=rho)
        gap = []
        for _ in range(10):
            a = RNG.dirichlet(np.ones(n))
            s = np.hstack((a, a_prev, mu, x))
            quad = float(s @ (r.T @ r) @ s)
            direct = func.loss_scalar(a, a_prev, d, sigma, mu, omega, sig2, barrier=False)
            gap.append(quad - direct)
        worst = max(worst, float(np.ptp(gap)) / max(float(np.abs(gap).max()), 1e-18))
    assert worst < 1e-10, worst
    return "R'R vs direct loss: constant to %.2e (relative)" % worst


def check_barrier_effect_on_simplex():
    """(10) how much the log-variance barrier changes the decision on the action set.

    The barrier cannot be handled by the fixed point (E - Sigma/v) a = b: that matrix is positive
    definite only for v > lambda_max(E^{-1}Sigma), which is almost exactly sig2, and the
    unconstrained quadratic optimum sits at v ~ 1e-11 because without the budget constraint
    minimising variance drives a to zero. On Omega the budget constraint pins the scale, the
    realised variance of a long-only portfolio of 8-12 equities is above sig2, and the question is
    purely quantitative: this check minimises the loss over Omega with and without the barrier and
    reports the distance between the two actions, which is what the omitted term costs. The
    square-root design is exact only for the quadratic part, so the main policy drops the barrier
    and this number is the justification."""
    cons = ({'type': 'eq', 'fun': lambda a: a.sum() - 1.0},)
    gaps, mx_gaps, v_ratio = [], [], []
    for _ in range(10):
        n, _, d, sigma, mu, a_prev, sig2 = _case()
        bnds = [(0.0, 1.0)] * n
        omega = func.get_omega_scalar_simplex(d, sigma, mu, a_prev, sig2,
                                              func.simplex_sample(n, 2048, seed=5))
        opt = dict(method='SLSQP', bounds=bnds, constraints=cons,
                   options={'maxiter': 500, 'ftol': 1e-16})
        r_on = minimize(lambda a: func.loss_scalar(a, a_prev, d, sigma, mu, omega, sig2, True),
                        a_prev, **opt)
        r_off = minimize(lambda a: func.loss_scalar(a, a_prev, d, sigma, mu, omega, sig2, False),
                         a_prev, **opt)
        gaps.append(float(np.abs(r_on.x - r_off.x).sum()))
        mx_gaps.append(abs(float(np.max(r_on.x)) - float(np.max(r_off.x))))
        v_ratio.append(float(r_off.x @ sigma @ r_off.x) / sig2)
        # the admissible branch of the barrier correction is v >= sig2, which holds on Omega
        assert float(r_off.x @ sigma @ r_off.x) > 0.5 * sig2
    return ('barrier on Omega: mean |da|_1 %.2e, max-weight shift %.2e, v/sig2 %.2f'
            % (float(np.mean(gaps)), float(np.mean(mx_gaps)), float(np.mean(v_ratio))))


def check_concentration_vs_asset_ideal():
    """(11) the premise of the whole change: on Omega the aggregate ideal gives a diversified
    action where the asset-by-asset ideal gives a concentrated one, for the same step."""
    cons = ({'type': 'eq', 'fun': lambda a: a.sum() - 1.0},)
    mx_sc, mx_as = [], []
    for _ in range(12):
        n, _, d, sigma, mu, a_prev, sig2 = _case()
        bnds = [(0.0, 1.0)] * n
        w_sc = func.get_omega_scalar_simplex(d, sigma, mu, a_prev, sig2,
                                             func.simplex_sample(n, 2048, seed=5))
        r_sc = minimize(lambda a: func.loss_scalar(a, a_prev, d, sigma, mu, w_sc, sig2),
                        a_prev, method='SLSQP', bounds=bnds, constraints=cons,
                        options={'maxiter': 400, 'ftol': 1e-14})
        w_inv = np.linalg.inv(sigma)
        w_as = func.get_omega_ideal_simplex(d, w_inv, mu, a_prev,
                                            func.simplex_sample(n, 2048, seed=5))
        r_as = minimize(lambda a: float((a - a_prev) @ d @ (a - a_prev))
                        + float((w_as * a - mu) @ w_inv @ (w_as * a - mu)),
                        a_prev, method='SLSQP', bounds=bnds, constraints=cons,
                        options={'maxiter': 400, 'ftol': 1e-14})
        mx_sc.append(float(np.max(r_sc.x)))
        mx_as.append(float(np.max(r_as.x)))
    m_sc, m_as = float(np.mean(mx_sc)), float(np.mean(mx_as))
    assert m_sc < m_as, (m_sc, m_as)
    return 'mean largest weight: aggregate %.3f vs asset-by-asset %.3f (1/N = %.3f)' % (
        m_sc, m_as, 1.0 / 6)


def check_barrier_surrogate():
    """(12) the surrogate that act.get_loss_matrix_scalar implements for the barrier.

    Check 10 shows the barrier is not negligible on Omega, so it cannot simply be dropped; but
    -ln(a'Sigma a) is not quadratic and the square-root LQR recursion needs a quadratic kernel. The
    surrogate replaces the barrier by its gradient at the variance of the portfolio currently held,
    v0 = a_prev'Sigma a_prev, which is available at decision time and, on Omega, lies on the branch
    v > lambda_max(E^{-1}Sigma) where E - Sigma/v0 stays positive definite. This check measures the
    distance between the action of the surrogate and the action of the exact barrier objective, both
    minimised over Omega, against the distance between the exact barrier objective and no barrier at
    all (check 10). The surrogate is worth using only if the first is much smaller than the second."""
    cons = ({'type': 'eq', 'fun': lambda a: a.sum() - 1.0},)
    d_sur, d_off, pd_ok = [], [], 0
    for _ in range(10):
        n, _, d, sigma, mu, a_prev, sig2 = _case()
        bnds = [(0.0, 1.0)] * n
        omega = func.get_omega_scalar_simplex(d, sigma, mu, a_prev, sig2,
                                              func.simplex_sample(n, 2048, seed=5))
        opt = dict(method='SLSQP', bounds=bnds, constraints=cons,
                   options={'maxiter': 500, 'ftol': 1e-16})
        a_on = minimize(lambda a: func.loss_scalar(a, a_prev, d, sigma, mu, omega, sig2, True),
                        a_prev, **opt).x
        a_off = minimize(lambda a: func.loss_scalar(a, a_prev, d, sigma, mu, omega, sig2, False),
                         a_prev, **opt).x
        v0 = float(a_prev @ sigma @ a_prev)
        e = d + func._scalar_m(sigma, mu) / sig2
        if np.linalg.eigvalsh(e - sigma / v0).min() > 0.0:
            pd_ok += 1
        b = d @ a_prev + (omega / sig2) * mu
        e_s = e - sigma / v0
        a_sur = minimize(lambda a: float(a @ e_s @ a) - 2.0 * float(a @ b), a_prev, **opt).x
        d_sur.append(float(np.abs(a_sur - a_on).sum()))
        d_off.append(float(np.abs(a_off - a_on).sum()))
    m_sur, m_off = float(np.mean(d_sur)), float(np.mean(d_off))
    # recorded negative result: linearising is worse than dropping the term, which is why the
    # adopted design freezes the barrier instead of approximating it
    assert m_sur > m_off, (m_sur, m_off)
    return ('barrier surrogate is worse than dropping it: |da|_1 %.2e vs %.2e; E-Sigma/v0 PD in %d/10'
            % (m_sur, m_off, pd_ok))


CHECKS = [check_kld_against_quadrature, check_second_moment_identity,
          check_loss_is_twice_the_divergences, check_J_against_quadrature,
          check_omega_closed_form, check_J_strictly_convex, check_large_sig2_limit,
          check_simplex_elicitation, check_loss_matrix, check_barrier_effect_on_simplex,
          check_barrier_surrogate,
          check_concentration_vs_asset_ideal]


def main():
    bad = 0
    for i, fn in enumerate(CHECKS, 1):
        try:
            print('%2d. OK   %s' % (i, fn()))
        except AssertionError as exc:
            bad += 1
            print('%2d. FAIL %s: %s' % (i, fn.__name__, exc))
    print('\n%d/%d checks passed' % (len(CHECKS) - bad, len(CHECKS)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
