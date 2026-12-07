"""Checks that the fixed SMALBE solver and the SLSQP reference agree on random simplex QPs, and shows how far
the legacy 'softmax' heuristic is from the constrained optimum."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import act  # noqa: E402


def objective(H_a, H_x, s, a):
    return 0.5 * np.sum((H_a @ a + H_x @ s) ** 2)


def brute_force(H_a, H_x, s, n=200000, seed=1):
    """Dirichlet sampling + local refinement as an independent sanity reference for small N."""
    rng = np.random.default_rng(seed)
    N = H_a.shape[0]
    A = rng.dirichlet(np.ones(N) * 0.3, size=n)
    vals = 0.5 * np.sum((A @ H_a.T + (H_x @ s)) ** 2, axis=1)
    return A[np.argmin(vals)], vals.min()


def main():
    rng = np.random.default_rng(0)
    worst_gap = 0.0
    softmax_gaps = []
    for trial in range(200):
        N = int(rng.integers(3, 13))
        m = 2 * N + 7
        H_a = rng.normal(size=(N, N)) * rng.uniform(0.01, 1.0)
        H_a = H_a + 0.5 * np.eye(N) * rng.uniform(0.1, 2.0)
        H_x = rng.normal(size=(N, m)) * rng.uniform(0.01, 1.0)
        s = rng.normal(size=m)
        a_guess = act._softmax(-np.linalg.solve(H_a, H_x @ s))
        a_slsqp = act.solve_simplex_qp_slsqp(H_a, H_x, s, a_guess)
        a_smalbe = act.smalbe_cqp_solver(H_a, H_x, s.reshape(-1, 1), N, None, a_guess)
        f_ref, f_sm, f_soft = (objective(H_a, H_x, s, a) for a in (a_slsqp, a_smalbe, a_guess))
        f_best = min(f_ref, f_sm)
        if N <= 6:
            a_bf, f_bf = brute_force(H_a, H_x, s)
            assert f_best <= f_bf + 1e-9, (trial, f_best, f_bf)
        gap = abs(f_ref - f_sm) / max(abs(f_best), 1e-12)
        worst_gap = max(worst_gap, gap)
        softmax_gaps.append((f_soft - f_best) / max(abs(f_best), 1e-12))
        assert abs(a_slsqp.sum() - 1) < 1e-9 and a_slsqp.min() >= -1e-12
        assert abs(a_smalbe.sum() - 1) < 1e-9 and a_smalbe.min() >= -1e-12
    print(f'SLSQP vs fixed SMALBE: worst relative objective gap over 200 random QPs = {worst_gap:.2e}')
    print(f'legacy softmax heuristic: median relative excess loss = {np.median(softmax_gaps):.3f}, '
          f'max = {np.max(softmax_gaps):.3f}')
    assert worst_gap < 1e-6, worst_gap
    print('OK')


if __name__ == '__main__':
    main()
