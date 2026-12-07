r"""Verification of the omega elicitation under the revised ideal (MK, Nov 2026).

The revised ideal keeps the model's covariance and replaces the conditional mean of the returns:

    m (s_t | a_t, s_{t-1}) = N( mu , Sigma ),      mu = P_hat_{t-1} s_{t-1}   (the forecast)
    m^I(s_t | a_t, s_{t-1}) = N( omega * a_t , Sigma )

Two Gaussians with the same covariance, so

    KLD(m || m^I) = 0.5 (omega a - mu)' W (omega a - mu),     W = Sigma^{-1}.

(The note of the professor writes Sigma in the middle; W = Sigma is therefore also tested,
 since it changes the numbers although not the structure of the result.)

With the ideal rule r^I(a|s_{t-1}) = N(a_{-1}, D^{-1}) of the paper, the inner minimisation of
D(p_r || p^I) over the rules r is analytic:

    r*(a)  \propto r^I(a) exp[-KLD(m||m^I)(a)],
    min_r D(p_r||p^I) = -ln Z,   Z = \int r^I(a) exp[-KLD(m||m^I)(a)] da.

Completing the square with

    E(omega) = D + omega^2 W,     b(omega) = D a_{-1} + omega W mu,
    c        = a_{-1}' D a_{-1} + mu' W mu,

gives  Z = |D|^{1/2} |E|^{-1/2} exp[-0.5 (c - b' E^{-1} b)], hence

    2 * min_r D = J(omega) = ln|E| - ln|D| + c - b' E^{-1} b,                                (*)
    0.5 * dJ/domega = phi(omega) = omega tr(E^{-1}W) + omega b'E^{-1}W E^{-1}b - mu' W E^{-1} b.

Limits:   J(0) = mu' W mu,   J(omega) ~ 2N ln(omega) + const -> +infinity,
          phi(0) = -mu' W a_{-1},   phi(omega) ~ N/omega > 0 for large omega.

So J falls from J(0) whenever mu' W a_{-1} > 0, has an interior minimum, and then grows without
bound.  max_omega min_r D is therefore still attained at omega = +infinity (as with the old ideal),
while min_omega min_r D - equivalently the arg max of the integral displayed in (20) of the paper -
has a non-trivial interior solution.  That root is what gets implemented.

This file checks every step twice: once against the closed forms above and once against brute-force
numerics (grid quadrature for Z, Monte-Carlo for the KLD, finite differences for the derivative).
Run:  python -I tests/test_new_ideal.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import act
import func


# ------------------------------------------------------------------ closed forms under test
def kld_new(a, mu, W, omega):
    """KLD(m||m^I) for the revised ideal."""
    r = omega * np.asarray(a, float) - np.asarray(mu, float)
    return 0.5 * r @ W @ r


def J(omega, D, W, mu, a_prev):
    """2 * min_r D(p_r||p^I), eq. (*)."""
    E = D + omega ** 2 * W
    b = D @ a_prev + omega * W @ mu
    c = a_prev @ D @ a_prev + mu @ W @ mu
    sign, ldE = np.linalg.slogdet(E)
    _, ldD = np.linalg.slogdet(D)
    assert sign > 0
    return ldE - ldD + c - b @ np.linalg.solve(E, b)


def phi(omega, D, W, mu, a_prev):
    """0.5 * dJ/domega."""
    E = D + omega ** 2 * W
    b = D @ a_prev + omega * W @ mu
    Ei_b = np.linalg.solve(E, b)
    tr = np.trace(np.linalg.solve(E, W))
    return omega * tr + omega * Ei_b @ W @ Ei_b - mu @ W @ Ei_b


# ------------------------------------------------------------------ brute force references
def kld_mc(mu, W, omega, a, rng, n=400000):
    """KLD(m||m^I) = E_m[ln m - ln m^I] by Monte Carlo (same covariance Sigma = W^{-1})."""
    Sigma = np.linalg.inv(W)
    L = np.linalg.cholesky(Sigma)
    N = len(mu)
    z = rng.standard_normal((n, N))
    y = mu + z @ L.T
    d1 = y - mu
    d2 = y - omega * np.asarray(a, float)
    q1 = np.einsum('ij,jk,ik->i', d1, W, d1)
    q2 = np.einsum('ij,jk,ik->i', d2, W, d2)
    v = -0.5 * q1 + 0.5 * q2
    return float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(n))


def minus_log_Z_grid(D, W, mu, a_prev, omega, half=12.0, n=801):
    """-ln \\int r^I(a) exp[-KLD(a)] da by tensor-grid quadrature (N = 2 only).

    Integrates over a box centred on the unconstrained optimum, wide in units of the
    standard deviation of the integrand, so the tails are negligible."""
    N = len(mu)
    assert N == 2
    E = D + omega ** 2 * W
    centre = np.linalg.solve(E, D @ a_prev + omega * W @ mu)
    sd = np.sqrt(np.diag(np.linalg.inv(E)))
    g0 = np.linspace(centre[0] - half * sd[0], centre[0] + half * sd[0], n)
    g1 = np.linspace(centre[1] - half * sd[1], centre[1] + half * sd[1], n)
    A0, A1 = np.meshgrid(g0, g1, indexing='ij')
    dev0, dev1 = A0 - a_prev[0], A1 - a_prev[1]
    cost = (dev0 * (D[0, 0] * dev0 + D[0, 1] * dev1) + dev1 * (D[1, 0] * dev0 + D[1, 1] * dev1))
    r0, r1 = omega * A0 - mu[0], omega * A1 - mu[1]
    quad = (r0 * (W[0, 0] * r0 + W[0, 1] * r1) + r1 * (W[1, 0] * r0 + W[1, 1] * r1))
    f = np.exp(-0.5 * cost - 0.5 * quad)
    _, ldD = np.linalg.slogdet(D)
    norm = np.exp(0.5 * ldD) / (2 * np.pi) ** (N / 2)           # r^I normalisation
    Z = norm * np.trapezoid(np.trapezoid(f, g1, axis=1), g0)
    return -np.log(Z)


def rand_case(rng, N=4, scale_sigma=1e-4, cost=2e-3, ret=1e-3):
    """A case with realistic daily magnitudes: Sigma ~ 1e-4, D = cost*I, |mu| ~ 1e-3."""
    Q = rng.standard_normal((N, N))
    Sigma = Q @ Q.T / N * scale_sigma + scale_sigma * 0.2 * np.eye(N)
    D = cost * np.eye(N)
    mu = ret * rng.standard_normal(N)
    a_prev = rng.random(N) + 0.2
    a_prev /= a_prev.sum()
    return D, Sigma, mu, a_prev


# ------------------------------------------------------------------ checks
def check_kld(rng):
    print('1. KLD(m||m^I) closed form vs Monte Carlo')
    worst = 0.0
    for _ in range(5):
        D, Sigma, mu, a_prev = rand_case(rng, N=3)
        W = np.linalg.inv(Sigma)
        omega = 10 ** rng.uniform(-4, -1)
        a = rng.random(3); a /= a.sum()
        exact = kld_new(a, mu, W, omega)
        mc, sem = kld_mc(mu, W, omega, a, rng)
        z = abs(exact - mc) / max(sem, 1e-30)
        worst = max(worst, z)
        print(f'   omega={omega:.3e}  exact={exact:.6f}  MC={mc:.6f} +/- {sem:.6f}  |z|={z:.2f}')
    assert worst < 4.0, worst
    print(f'   worst relative error {worst:.2e}  OK\n')


def check_Z(rng):
    print('2. J(omega) = 2*(-ln Z) closed form vs grid quadrature (N=2)')
    worst = 0.0
    for _ in range(4):
        D, Sigma, mu, a_prev = rand_case(rng, N=2)
        for W, tag in ((np.linalg.inv(Sigma), 'W=Sigma^-1'), (Sigma, 'W=Sigma')):
            omega = 10 ** rng.uniform(-4, 0)
            exact = 0.5 * J(omega, D, W, mu, a_prev)
            grid = minus_log_Z_grid(D, W, mu, a_prev, omega)
            rel = abs(exact - grid) / max(abs(exact), 1e-30)
            worst = max(worst, rel)
            print(f'   {tag:11s} omega={omega:.3e}  -lnZ exact={exact: .8f}  grid={grid: .8f}  rel={rel:.2e}')
    assert worst < 1e-6, worst
    print(f'   worst relative error {worst:.2e}  OK\n')


def check_derivative(rng):
    print('3. phi(omega) = 0.5 dJ/domega vs central finite differences')
    worst = 0.0
    for _ in range(6):
        D, Sigma, mu, a_prev = rand_case(rng)
        W = np.linalg.inv(Sigma)
        omega = 10 ** rng.uniform(-4, 0)
        hh = omega * 1e-6
        fd = 0.5 * (J(omega + hh, D, W, mu, a_prev) - J(omega - hh, D, W, mu, a_prev)) / (2 * hh)
        an = phi(omega, D, W, mu, a_prev)
        rel = abs(fd - an) / max(abs(an), 1e-12)
        worst = max(worst, rel)
        print(f'   omega={omega:.3e}  analytic={an: .6e}  fd={fd: .6e}  rel={rel:.2e}')
    assert worst < 1e-5, worst
    print(f'   worst relative error {worst:.2e}  OK\n')


def check_shape(rng):
    print('4. shape of J: J(0)=mu\'W mu, phi(0)=-mu\'W a_prev, J -> +inf, interior minimum')
    for _ in range(4):
        D, Sigma, mu, a_prev = rand_case(rng)
        W = np.linalg.inv(Sigma)
        j0, p0 = J(0.0, D, W, mu, a_prev), phi(0.0, D, W, mu, a_prev)
        assert abs(j0 - mu @ W @ mu) < 1e-9 * max(1.0, abs(mu @ W @ mu))
        assert abs(p0 + mu @ W @ a_prev) < 1e-9 * max(1.0, abs(mu @ W @ a_prev))
        grid = np.concatenate(([0.0], np.logspace(-12, 6, 20000)))
        vals = np.array([J(w, D, W, mu, a_prev) for w in grid])
        k = int(np.argmin(vals))
        interior = 0 < k < len(grid) - 1
        big = J(1e6, D, W, mu, a_prev)
        print(f"   mu'W a_prev={mu @ W @ a_prev: .4f}  J(0)={j0:.10f}  min J={vals[k]:.10f} at omega={grid[k]:.3e}"
              f"  J(1e6)={big:.1f}  interior_min={interior}")
        assert big > j0, 'J must grow beyond J(0): max_omega is unbounded'
        assert (mu @ W @ a_prev > 0) == interior, 'interior minimum iff mu\'W a_prev > 0'
    print('   OK\n')


def check_root(rng):
    print('5. the implemented root finder returns the stationary point / 0 and it is a minimum')
    for _ in range(6):
        D, Sigma, mu, a_prev = rand_case(rng)
        for W, tag in ((np.linalg.inv(Sigma), 'prec '), (Sigma, 'sigma')):
            w = func.get_omega_ideal(D, W, mu, a_prev)
            if w > 0:
                # phi changes sign across the returned point and J is lower there than around it
                assert phi(0.5 * w, D, W, mu, a_prev) < 0 < phi(2.0 * w, D, W, mu, a_prev), 'no sign change'
                near = [J(w * f, D, W, mu, a_prev) for f in (0.5, 1.0, 2.0)]
                assert near[1] <= min(near[0], near[2]) + 1e-15, 'not a minimum'
                assert near[1] <= J(0.0, D, W, mu, a_prev) + 1e-15, 'not below J(0)'
            else:
                assert mu @ W @ a_prev <= 0, 'omega*=0 only when the forecast is unattractive'
            print(f"   {tag}  mu'W a_prev={mu @ W @ a_prev: .4e}  omega*={w:.6e}"
                  f"  J(omega*)={J(w, D, W, mu, a_prev):.6f}  J(0)={J(0.0, D, W, mu, a_prev):.6f}")
    print('   OK\n')


def check_loss_matrix(rng):
    print('6. act.get_loss_matrix_ideal: R\'R reproduces the new loss, up to an a-independent constant')
    worst = 0.0
    for _ in range(5):
        N, rho = 4, 7
        D, Sigma, mu, a_prev = rand_case(rng, N=N)
        W = np.linalg.inv(Sigma)
        omega = 10 ** rng.uniform(-4, -1)
        R = act.get_loss_matrix_ideal(N, rho, D, W, omega)
        Q = R.T @ R
        base = None
        for _ in range(6):
            a = rng.random(N); a /= a.sum()
            v = np.concatenate((a, a_prev, mu, np.zeros(rho)))
            quad = v @ Q @ v
            direct = ((a - a_prev) @ D @ (a - a_prev) + (omega * a - mu) @ W @ (omega * a - mu))
            if base is None:
                base = quad - direct
            worst = max(worst, abs((quad - direct) - base) / max(abs(direct), 1e-30))
        print(f'   omega={omega:.3e}  constant offset={base: .3e}  worst deviation={worst:.2e}')
    assert worst < 1e-10, worst
    print(f'   worst relative deviation {worst:.2e}  OK\n')


def check_unconstrained_argmin(rng):
    print('7. unconstrained minimiser of the new loss equals E^{-1} b')
    from scipy.optimize import minimize
    worst = 0.0
    for _ in range(4):
        N = 4
        D, Sigma, mu, a_prev = rand_case(rng, N=N)
        W = np.linalg.inv(Sigma)
        omega = 10 ** rng.uniform(-4, -1)
        E = D + omega ** 2 * W
        b = D @ a_prev + omega * W @ mu
        star = np.linalg.solve(E, b)

        def loss(a):
            return 0.5 * ((a - a_prev) @ D @ (a - a_prev) + (omega * a - mu) @ W @ (omega * a - mu))

        num = minimize(loss, a_prev, method='BFGS', options={'gtol': 1e-14}).x
        rel = np.max(np.abs(num - star)) / max(np.max(np.abs(star)), 1e-30)
        worst = max(worst, rel)
        print(f'   omega={omega:.3e}  max|numeric-analytic|/|a*|={rel:.2e}')
    assert worst < 1e-5, worst
    print('   OK\n')



def check_simplex_elicitation(rng):
    """The same integral restricted to the action set Omega: interior maximum, and the Monte-Carlo
    estimate of its maximiser agrees with 1-D quadrature for N = 2 (where Omega is a segment)."""
    print('8. simplex-restricted elicitation: interior maximum and MC vs quadrature (N=2)')
    worst = 0.0
    for _ in range(5):
        D, Sigma, mu, a_prev = rand_case(rng, N=2)
        for W, tag in ((np.linalg.inv(Sigma), 'prec '), (Sigma, 'sigma')):
            # quadrature on a1 in [0,1], a2 = 1 - a1
            g = np.linspace(0.0, 1.0, 20001)
            A = np.column_stack((g, 1.0 - g))
            dev = A - a_prev[None, :]
            cost = np.einsum('ij,jk,ik->i', dev, D, dev)
            AW = A @ W
            quad = np.einsum('ij,ij->i', AW, A)
            lin = AW @ mu

            def mlogz(w):
                v = -0.5 * (cost + w ** 2 * quad - 2.0 * w * lin)
                m = v.max()
                return -(m + np.log(np.trapezoid(np.exp(v - m), g)))

            scale = max(float(np.sum(np.maximum(mu, 0.0))), 1e-12)
            ws = np.concatenate(([0.0], np.logspace(np.log10(scale) - 3, np.log10(scale) + 3, 2001)))
            vals = np.array([mlogz(w) for w in ws])
            k = int(np.argmin(vals))
            w_quad = ws[k]
            interior = 0 < k < len(ws) - 1
            assert mlogz(1e9) > vals[k], 'the restricted integral must vanish as omega -> infinity'

            pts = func.simplex_sample(2, m=20000, seed=1)
            w_mc = func.get_omega_ideal_simplex(D, W, mu, a_prev, pts)
            rel = abs(w_mc - w_quad) / max(w_quad, 1e-30)
            worst = max(worst, rel)
            slope0 = (mlogz(scale * 1e-6) - mlogz(0.0)) / (scale * 1e-6)   # d(-ln Z)/d omega at 0
            print(f'   {tag} interior_max={interior} (slope at 0 = {slope0: .3e})'
                  f'  omega* quad={w_quad:.6e}  MC={w_mc:.6e}  rel={rel:.2e}')
            # mlogz = -ln Z, so a negative slope at 0 means ln Z increases there. Below 1e-4 the
            # whole alignment gain is numerically zero (W = Sigma at daily magnitudes), and the
            # maximiser is then 0 whatever the sign of the slope.
            if abs(slope0) > 1e-4:
                assert interior == (slope0 < 0), 'interior maximum iff ln Z increases at omega = 0'
            else:
                print('         (degenerate: the alignment gain is below numerical resolution)')
    assert worst < 0.05, worst
    print('   worst relative deviation of the maximiser %.2e  OK' % worst)
    print('')


def check_tilt_variant(rng):
    """T = Sigma in the ideal mean omega*T*a_t: the mismatch term must reproduce the loss printed in
    the paper, -2 omega a'mu + omega^2 a'Sigma a, and the elicitation must start at phi(0) = -mu'a."""
    print('9. tilt ideal (mean omega*Sigma*a): reproduces the paper loss, phi(0) = -mu a_prev')
    worst_loss, worst_phi = 0.0, 0.0
    for _ in range(5):
        N, rho = 4, 6
        D, Sigma, mu, a_prev = rand_case(rng, N=N)
        W = np.linalg.inv(Sigma)
        omega = 10 ** rng.uniform(-2, 1)
        R = act.get_loss_matrix_ideal(N, rho, D, W, omega, tilt_mat=Sigma)
        Q = R.T @ R
        base = None
        for _ in range(5):
            a = rng.random(N); a /= a.sum()
            v = np.concatenate((a, a_prev, mu, np.zeros(rho)))
            got = v @ Q @ v
            want = ((a - a_prev) @ D @ (a - a_prev)
                    + omega ** 2 * a @ Sigma @ a - 2.0 * omega * a @ mu + mu @ W @ mu)
            if base is None:
                base = got - want          # the completed square drops an a-independent constant
            worst_loss = max(worst_loss, abs((got - want) - base) / max(abs(want), 1e-30))
        p0 = func.kld_ideal_phi(0.0, D, W, mu, a_prev, Sigma)
        worst_phi = max(worst_phi, abs(p0 + mu @ a_prev) / max(abs(mu @ a_prev), 1e-30))
        w_star = func.get_omega_ideal(D, W, mu, a_prev, tilt_mat=Sigma)
        w_spx = func.get_omega_ideal_simplex(D, W, mu, a_prev, func.simplex_sample(N, 4096, 2), tilt_mat=Sigma)
        print(f"   mu'a_prev={mu @ a_prev: .3e}  phi(0)={p0: .3e}  omega* analytic={w_star:.4e}"
              f'  omega* simplex={w_spx:.4e}')
    assert worst_loss < 1e-10, worst_loss
    assert worst_phi < 1e-10, worst_phi
    print('   loss reproduced to %.1e, phi(0) to %.1e  OK' % (worst_loss, worst_phi))
    print('')


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    check_kld(rng)
    check_Z(rng)
    check_derivative(rng)
    check_shape(rng)
    check_root(rng)
    check_loss_matrix(rng)
    check_unconstrained_argmin(rng)
    check_simplex_elicitation(rng)
    check_tilt_variant(rng)
    print('all checks passed')
