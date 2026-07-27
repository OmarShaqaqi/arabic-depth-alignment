"""Cross-lingual alignment metrics.

Retrieval is the primary metric: it has an interpretable chance baseline
(1/n) and, in synthetic validation, cleanly recovers a planted signal at
n = 16.

Linear CKA is included for completeness but is NOT discriminative at this
sample size — on synthetic data with an unambiguous planted signal, matched
and shuffled pairings both score ~0.97. Report it only with that caveat, or
omit it.
"""

import numpy as np

_EPS = 1e-8


def _center_unit(X):
    X = X - X.mean(0, keepdims=True)
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), _EPS, None)


def similarity_matrix(A, E):
    """Cosine similarities after per-language centering.

    Centering removes the constant 'this input is Arabic/English' offset,
    which is shared by all cases within a language and would otherwise
    dominate every pairwise similarity.
    """
    return _center_unit(A) @ _center_unit(E).T


def _rank_scores(S):
    n = S.shape[0]
    order = (-S).argsort(axis=1)
    hits = order[:, 0] == np.arange(n)
    ranks = np.array([int(np.where(order[i] == i)[0][0]) + 1 for i in range(n)])
    return hits, ranks


def retrieval(A, E, return_per_case=False):
    """Nearest-neighbour case retrieval, averaged over both directions.

    Returns dict with top1, mrr, mean_rank. With return_per_case, also
    returns the per-case hit vector (used for bootstrap CIs).
    """
    S = similarity_matrix(A, E)
    h_f, r_f = _rank_scores(S)      # Arabic -> English
    h_b, r_b = _rank_scores(S.T)    # English -> Arabic

    out = {
        "top1": float((h_f.mean() + h_b.mean()) / 2),
        "mrr": float(((1 / r_f).mean() + (1 / r_b).mean()) / 2),
        "mean_rank": float((r_f.mean() + r_b.mean()) / 2),
    }
    if return_per_case:
        out["per_case_hit"] = (h_f.astype(float) + h_b.astype(float)) / 2
        out["per_case_rr"] = (1 / r_f + 1 / r_b) / 2
    return out


def linear_cka(A, E):
    """Linear CKA via Gram matrices.

    Equivalent to ||E^T A||_F^2 / (||A^T A||_F ||E^T E||_F) but O(n^2 d)
    rather than O(d^2 n), which matters when d >> n.
    """
    A = A - A.mean(0, keepdims=True)
    E = E - E.mean(0, keepdims=True)
    K, L = A @ A.T, E @ E.T
    num = float((K * L).sum())
    den = float(np.linalg.norm(K) * np.linalg.norm(L))
    return num / max(den, _EPS)


def shuffled_control(A, E, n_perm=200, seed=0):
    """Same metrics under a derangement of the case pairing.

    This is the baseline that matters: it distinguishes 'the model encodes
    THIS case' from 'all Saudi commercial-court prompts look alike'.
    """
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    top1, mrr, cka = [], [], []
    tries = 0
    while len(top1) < n_perm and tries < n_perm * 20:
        tries += 1
        p = rng.permutation(n)
        if np.any(p == np.arange(n)):
            continue
        Ep = E[p]
        r = retrieval(A, Ep)
        top1.append(r["top1"])
        mrr.append(r["mrr"])
        cka.append(linear_cka(A, Ep))
    return {
        "top1": float(np.mean(top1)),
        "top1_p95": float(np.percentile(top1, 95)),
        "mrr": float(np.mean(mrr)),
        "cka": float(np.mean(cka)),
    }


def bootstrap_ci(per_case, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap over cases.

    Reviewer KHiK asked for variance across the 16 cases; this supplies it.
    """
    rng = np.random.default_rng(seed)
    per_case = np.asarray(per_case, dtype=float)
    n = len(per_case)
    draws = per_case[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def permutation_pvalue(observed, A, E, metric="top1", n_perm=1000, seed=0):
    """Fraction of derangements reaching the observed value.

    A one-sided test that the matched pairing beats chance.
    """
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    hits, tries, done = 0, 0, 0
    while done < n_perm and tries < n_perm * 20:
        tries += 1
        p = rng.permutation(n)
        if np.any(p == np.arange(n)):
            continue
        val = retrieval(A, E[p])[metric] if metric != "cka" else linear_cka(A, E[p])
        hits += int(val >= observed)
        done += 1
    return (hits + 1) / (done + 1)
