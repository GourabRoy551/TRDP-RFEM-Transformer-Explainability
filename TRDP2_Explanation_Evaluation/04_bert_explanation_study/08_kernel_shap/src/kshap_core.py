"""Kernel SHAP estimator (Lundberg & Lee 2017), our own implementation. Pure numpy: no model, no torch, no CUDA.

Players  : the M words of a text (word_groups(): contiguous WordPieces; [CLS]/[SEP]/punctuation are never players).
Coalition: z in {0,1}^M, 1 = word kept. Bit w of a coalition's integer code = player w.
Value    : value_fn(Z) -> f(h_x(z)) for every row z of Z (the caller masks dropped words with [MASK] and returns the
           softmax probability of the class predicted for the original text).

Kernel weight   pi(z) = (M - 1) / [ C(M, |z|) * |z| * (M - |z|) ]            (0 < |z| < M)
Estimator       phi = argmin sum_z pi(z) [ f(h_x(z)) - phi_0 - sum_w phi_w z_w ]^2
                subject to  phi_0 = f(all words masked)  and  phi_0 + sum_w phi_w = f(x)   (exact additivity).
The additivity constraint is enforced by eliminating the last player (as the shap library does):
    phi_M = Delta - sum_{w<M} phi_w,  Delta = f(x) - phi_0
    =>  f(z) - phi_0 - z_M * Delta = sum_{w<M} phi_w (z_w - z_M)      (ordinary weighted least squares in M-1 unknowns)
The constrained solution is unique, so which player is eliminated does not change the result.

Sampling
  exact   : if 2^M - 2 <= budget, every coalition with 0 < |z| < M is evaluated, weighted by pi(z).
            (Then phi equals the exact Shapley values; checked against the Shapley formula in self_test().)
  sampled : budget/2 coalition sizes s ~ P(s) proportional to the total kernel weight of size s,
            C(M, s) pi = (M - 1) / (s (M - s)); members uniform within the size; each draw is paired with its
            complement (sizes s and M - s carry equal weight). Because the sampling probability of a coalition is
            proportional to pi(z), every draw gets the same regression weight. Duplicate draws are merged and their
            weights (counts) summed; this is identical to keeping the duplicate rows, and saves model calls.
  The budget B counts coalition draws (both members of each pair). Model calls = unique coalitions + 2 endpoints.
"""
import math
import numpy as np

MAX_EXACT_M = 20          # never enumerate more than 2^20 coalitions, whatever the budget


def default_budget(M):
    return 2 * M + 2048


def kernel_weight(M, s):
    """pi(z) for one coalition of size s, 0 < s < M."""
    return (M - 1) / (math.comb(M, s) * s * (M - s))


def size_distribution(M):
    """Sizes 1..M-1 and P(size = s), proportional to the total kernel weight C(M, s) pi(s) = (M-1) / (s (M-s))."""
    s = np.arange(1, M)
    w = (M - 1) / (s * (M - s))
    return s, w / w.sum()


def is_exact(M, budget):
    return M <= MAX_EXACT_M and 2 ** M - 2 <= budget


def all_coalitions(M):
    """Every coalition with 0 < |z| < M, in integer-code order 1 .. 2^M - 2, with its kernel weight pi(z)."""
    codes = np.arange(1, 2 ** M - 1, dtype=np.int64)
    Z = ((codes[:, None] >> np.arange(M)) & 1).astype(np.int8)
    pi = np.array([0.0] + [kernel_weight(M, s) for s in range(1, M)] + [0.0])
    return Z, pi[Z.sum(1)]


def sample_coalitions(M, budget, rng):
    """Paired sampling. Returns (unique coalitions, merged weights = draw counts, number of draws)."""
    n_pairs = budget // 2
    sizes, p = size_distribution(M)
    s = rng.choice(sizes, size=n_pairs, p=p)
    ranks = rng.random((n_pairs, M)).argsort(1).argsort(1)      # a uniform random permutation per draw
    Z = (ranks < s[:, None]).astype(np.int8)                      # its first s players = uniform subset of size s
    Z = np.concatenate([Z, 1 - Z])                                # complements
    uniq, counts = np.unique(Z, axis=0, return_counts=True)
    return uniq, counts.astype(float), len(Z)


def solve_constrained_wls(Z, w, v, f0, f1):
    """Constrained weighted least squares above. Returns (phi (M,), rank of the reduced design)."""
    M = Z.shape[1]
    delta = f1 - f0
    if M == 1:
        return np.array([delta]), 0
    Zf = Z.astype(float)
    X = Zf[:, :-1] - Zf[:, -1:]
    y = v - f0 - Zf[:, -1] * delta
    sw = np.sqrt(w)
    beta, _, rank, _ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return np.append(beta, delta - beta.sum()), int(rank)


def kernel_shap(M, value_fn, budget, rng, mode='auto'):
    """mode: 'auto' (exact if 2^M - 2 <= budget), 'exact' or 'sampled'. One value_fn call for all coalitions."""
    if M == 0:
        f = value_fn(np.zeros((1, 0), np.int8))
        return dict(phi=np.zeros(0), phi0=float(f[0]), fx=float(f[0]), M=0, budget=budget, exact=True, n_draws=0,
                    n_unique=0, n_model_calls=1, rank=0, additivity_error=0.0)
    exact = is_exact(M, budget) if mode == 'auto' else (mode == 'exact')
    if exact:
        assert M <= MAX_EXACT_M, f'exact enumeration refused for M = {M}'
        Z, w = all_coalitions(M)
        n_draws = len(Z)
    else:
        Z, w, n_draws = sample_coalitions(M, budget, rng)
    ends = np.stack([np.zeros(M, np.int8), np.ones(M, np.int8)])
    f = np.asarray(value_fn(np.concatenate([ends, Z])), float)
    f0, f1, v = float(f[0]), float(f[1]), f[2:]
    phi, rank = solve_constrained_wls(Z, w, v, f0, f1)
    out = dict(phi=phi, phi0=f0, fx=f1, M=M, budget=budget, exact=bool(exact), n_draws=int(n_draws),
               n_unique=int(len(Z)), n_model_calls=int(len(Z) + 2), rank=rank,
               additivity_error=float(abs(f0 + phi.sum() - f1)))
    if exact:   # the full game table, indexed by coalition code (for the Shapley-formula check)
        out['table'] = np.concatenate([[f0], v, [f1]])
    return out


def shapley_formula(table, M):
    """Exact Shapley values from the full game table (code -> value): phi_w = sum_S s!(M-s-1)!/M! [v(S+w) - v(S)]."""
    codes = np.arange(2 ** M, dtype=np.int64)
    size = ((codes[:, None] >> np.arange(M)) & 1).sum(1)
    coef = np.array([math.factorial(s) * math.factorial(M - s - 1) / math.factorial(M) for s in range(M)])
    phi = np.zeros(M)
    for w in range(M):
        S = codes[(codes >> w) & 1 == 0]
        phi[w] = (coef[size[S]] * (table[S | (1 << w)] - table[S])).sum()
    return phi


def self_test(verbose=True):
    """Synthetic games with known answers (no model). Raises AssertionError on any failure."""
    rng = np.random.default_rng(0)
    res = {}
    # 1. additive game: phi_w = a_w exactly, in the exact and in the sampled mode (any sample spanning the space)
    M = 14
    a = rng.normal(size=M)
    game = lambda Z: 0.3 + Z @ a
    for mode in ('exact', 'sampled'):
        r = kernel_shap(M, game, default_budget(M), np.random.default_rng(1), mode=mode)
        err = float(np.abs(r['phi'] - a).max())
        assert err < 1e-9 and r['additivity_error'] < 1e-12, (mode, err)
        res[f'additive_{mode}_max_err'] = err
    # 2. random non-additive game: exact WLS == Shapley formula
    for M in (1, 2, 3, 7, 10):
        tab = rng.random(2 ** M)
        game = lambda Z, tab=tab, M=M: tab[(Z.astype(np.int64) << np.arange(M)).sum(1)]
        r = kernel_shap(M, game, default_budget(M), rng, mode='exact')
        err = float(np.abs(r['phi'] - shapley_formula(tab, M)).max())
        assert err < 1e-9 and r['additivity_error'] < 1e-12, (M, err)
        res[f'random_game_M{M}_exact_vs_formula_max_err'] = err
    # 3. sampled estimate approaches the formula on a smooth non-additive game (M = 16 -> not exact at the budget)
    M = 16
    a, b = rng.normal(size=M), rng.normal(size=(M, M)) * 0.05
    game = lambda Z: Z @ a + np.einsum('ni,ij,nj->n', Z.astype(float), b, Z.astype(float))
    truth = a + 0.5 * (b + b.T).sum(1)   # pair terms b_ij z_i z_j split equally; diagonal b_ii z_i^2 = b_ii z_i is additive
    r = kernel_shap(M, game, default_budget(M), np.random.default_rng(2), mode='auto')
    assert not r['exact'] and r['rank'] == M - 1
    err = float(np.abs(r['phi'] - truth).max())
    assert err < 0.05, err
    res['quadratic_M16_sampled_max_err'] = err
    # 4. sampling: sizes follow the kernel, members uniform, pairs are complements
    Z, w, n = sample_coalitions(20, 200000, np.random.default_rng(3))
    sizes = np.repeat(Z.sum(1), w.astype(int))
    _, p = size_distribution(20)
    emp = np.bincount(sizes, minlength=20)[1:20] / len(sizes)
    assert np.abs(emp - p).max() < 0.005, np.abs(emp - p).max()
    member = (Z * w[:, None]).sum(0) / w.sum()
    assert np.abs(member - 0.5).max() < 0.01, member      # paired sampling -> every player kept half the time
    res['size_distribution_max_abs_dev'] = float(np.abs(emp - p).max())
    if verbose:
        for k, v in res.items():
            print(f'  {k:45s} {v:.3e}')
    return res


if __name__ == '__main__':
    self_test()
    print('kshap_core self-test passed')
