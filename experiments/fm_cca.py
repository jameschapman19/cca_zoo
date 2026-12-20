"""Minimal FM-CCA experiment: rCCA on frozen tabular-foundation-model embeddings vs raw rCCA / ridge.

Split: train = context C (+) fit F (disjoint), test T. Embeddings of F and T are *query* rows conditioned on C
only; CCA/regressions are fit on F; T is never seen before final evaluation. C is strictly a subset of train.
"""
import argparse, time, json
import torch
import numpy as np
from scipy.linalg import eigh
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

K = 5  # number of canonical components used


def make_views(n, regime, rng, d=20, k=5, noise=0.5):
    z = rng.standard_normal((n, k))
    def view(seed):
        r = np.random.default_rng(seed)
        W1, W2 = r.standard_normal((k, d)), r.standard_normal((k, d))
        lin = z @ W1
        if regime == "nonlinear":
            lin = np.sin(1.5 * lin) + 0.5 * (z @ W2) ** 2 / np.sqrt(k)
        return lin + noise * rng.standard_normal((n, d)) * lin.std()
    return view(1), view(2)  # fixed mixing per view (seeded); per-row noise from rng


# ---------- regularised CCA: whiten with (1-c)*S + c*I ----------
def _isqrt(S):
    w, V = eigh(S)
    return (V / np.sqrt(w)) @ V.T


class RCCA:
    def __init__(self, c, k=K):
        self.c, self.k = c, k

    def fit(self, A, B):
        self.ma, self.mb = A.mean(0), B.mean(0)
        A, B = A - self.ma, B - self.mb
        n = len(A)
        r = lambda S: (1 - self.c) * S + self.c * np.eye(len(S))
        Sa, Sb, Sab = r(A.T @ A / n), r(B.T @ B / n), A.T @ B / n * (1 - self.c)
        Ia, Ib = _isqrt(Sa), _isqrt(Sb)
        U, s, Vt = np.linalg.svd(Ia @ Sab @ Ib)
        self.Wa, self.Wb = Ia @ U[:, :self.k], Ib @ Vt.T[:, :self.k]
        return self

    def tf(self, A, B):
        return (A - self.ma) @ self.Wa, (B - self.mb) @ self.Wb


def canon_corr(ZA, ZB):
    return np.array([np.corrcoef(ZA[:, i], ZB[:, i])[0, 1] for i in range(ZA.shape[1])])


def select_c(A, B, grid, seed=0):
    """c maximising mean held-out sum of top-K canonical correlations (5-fold CV on fit rows only)."""
    sc = []
    for c in grid:
        s = 0
        for tr, va in KFold(5, shuffle=True, random_state=seed).split(A):
            m = RCCA(c).fit(A[tr], B[tr])
            s += canon_corr(*m.tf(A[va], B[va])).sum()
        sc.append(s)
    return grid[int(np.argmax(sc))]


def ridge_fit(X, Y, lam):
    mx, my = X.mean(0), Y.mean(0)
    Xc = X - mx
    W = np.linalg.solve(Xc.T @ Xc + lam * len(X) * np.eye(X.shape[1]), Xc.T @ (Y - my))
    return lambda Z: (Z - mx) @ W + my


def select_lam(X, Y, grid, seed=0):
    sc = []
    for lam in grid:
        e = 0
        for tr, va in KFold(5, shuffle=True, random_state=seed).split(X):
            e += ((ridge_fit(X[tr], Y[tr], lam)(X[va]) - Y[va]) ** 2).mean()
        sc.append(e)
    return grid[int(np.argmin(sc))]


# ---------- embedders ----------
class MockEmbedder:
    """Deterministic random-feature embedder (no weights): context-only standardisation + random ReLU features."""
    name = "mock"
    def __init__(self, dim=192, seed=0):
        self.dim, self.seed = dim, seed
    def embed(self, Xc, yc, Xq):
        sc = StandardScaler().fit(Xc)
        r = np.random.default_rng(self.seed)
        W, b = r.standard_normal((Xc.shape[1], self.dim)) / np.sqrt(Xc.shape[1]), r.uniform(0, 2 * np.pi, self.dim)
        return [np.cos(sc.transform(X) @ W + b) for X in Xq]


class TabPFNEmbedder:
    name = "tabpfn"
    def __init__(self, n_estimators=2, model_path='auto'):
        from tabpfn import TabPFNRegressor
        self.mk = lambda: TabPFNRegressor(n_estimators=n_estimators, device="cpu", random_state=0, model_path=model_path, inference_precision=torch.float32)
    def embed(self, Xc, yc, Xq):
        m = self.mk().fit(Xc, yc)  # frozen weights; context = C rows only
        return [m.get_embeddings(X, data_source="test").mean(0) for X in Xq]


def view_embeddings(emb, Xc, Xf, Xt):
    # unsupervised ICL target: leading PC of the *same view*, fit on context rows only (no cross-view info, no test info)
    sc = StandardScaler().fit(Xc)
    pca = PCA(1).fit(sc.transform(Xc))
    yc = pca.transform(sc.transform(Xc))[:, 0]
    return emb.embed(Xc, yc, [Xf, Xt])


def run(regime, emb, n_ctx, n_fit, n_test, seed):
    rng = np.random.default_rng(seed)
    X0, X1 = make_views(n_ctx + n_fit + n_test, regime, rng)
    ic, jf, jt = np.arange(n_ctx), np.arange(n_ctx, n_ctx + n_fit), np.arange(n_ctx + n_fit, n_ctx + n_fit + n_test)
    assert not (set(ic) & set(jt)) and not (set(jf) & set(jt)) and not (set(ic) & set(jf))
    # standardise with train (C+F) statistics only
    s0, s1 = StandardScaler().fit(X0[:n_ctx + n_fit]), StandardScaler().fit(X1[:n_ctx + n_fit])
    X0, X1 = s0.transform(X0), s1.transform(X1)
    out = {}
    t = time.time()
    E0f, E0t = view_embeddings(emb, X0[ic], X0[jf], X0[jt])
    E1f, E1t = view_embeddings(emb, X1[ic], X1[jf], X1[jt])
    out["embed_s"] = time.time() - t
    out["emb_dim"] = E0f.shape[1]
    se0, se1 = StandardScaler().fit(E0f), StandardScaler().fit(E1f)
    E0f, E0t, E1f, E1t = se0.transform(E0f), se0.transform(E0t), se1.transform(E1f), se1.transform(E1t)

    cgrid = [0.01, 0.03, 0.1, 0.3, 0.6, 0.9]
    lgrid = [1e-3, 1e-2, 1e-1, 1, 10]
    res = {}
    # name: (A_fit, B_fit, A_test, B_test, Y_fit_target, Y_test_target) ; prediction target is always raw standardised X1
    jtrain = np.r_[ic, jf]
    setups = {
        "raw rCCA (F rows)": (X0[jf], X1[jf], X0[jt], X1[jt]),
        "raw rCCA (C+F rows)": (X0[jtrain], X1[jtrain], X0[jt], X1[jt]),
        "FM rCCA (F rows)": (E0f, E1f, E0t, E1t),
    }
    for name, (A, B, At, Bt) in setups.items():
        c = select_c(A, B, cgrid)
        m = RCCA(c).fit(A, B)
        ZA, ZB = m.tf(At, Bt)
        ZAf, _ = m.tf(A, B)
        # cross-view prediction of raw X1 from top-K canonical variates of view 0
        Yfit = X1[jf] if len(A) == len(jf) else X1[jtrain]
        Af_lin = ZAf
        pred = ridge_fit(Af_lin, Yfit, 1e-6)(ZA)
        res[name] = dict(c=c, corr=canon_corr(ZA, ZB).round(3).tolist(), mse=float(((pred - X1[jt]) ** 2).mean()))
    # ridge on X0 (raw), ridge on FM embedding of X0 -> raw X1
    for name, (A, At, Y) in {"ridge X0 (F rows)": (X0[jf], X0[jt], X1[jf]),
                             "ridge X0 (C+F rows)": (X0[jtrain], X0[jt], X1[jtrain]),
                             "ridge FM(X0) (F rows)": (E0f, E0t, X1[jf])}.items():
        lam = select_lam(A, Y, lgrid)
        res[name] = dict(lam=lam, mse=float(((ridge_fit(A, Y, lam)(At) - X1[jt]) ** 2).mean()))
    res["mean-predictor"] = dict(mse=float(((X1[jf].mean(0) - X1[jt]) ** 2).mean()))
    out["res"] = res
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="tabpfn", choices=["tabpfn", "mock"])
    ap.add_argument("--model_path", default="auto")
    ap.add_argument("--n_ctx", type=int, default=800)
    ap.add_argument("--n_fit", type=int, default=1200)
    ap.add_argument("--n_test", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="experiments/fm_cca_results.json")
    a = ap.parse_args()
    emb = TabPFNEmbedder(model_path=a.model_path) if a.embedder == "tabpfn" else MockEmbedder()
    t0 = time.time()
    allres = {}
    for regime in ["linear", "nonlinear"]:
        allres[regime] = [run(regime, emb, a.n_ctx, a.n_fit, a.n_test, s) for s in range(a.seeds)]
        print(regime, "done", f"{time.time() - t0:.0f}s", flush=True)
    allres["wall_s"] = time.time() - t0
    allres["args"] = vars(a)
    json.dump(allres, open(a.out, "w"), indent=1)
    print("wall", allres["wall_s"])
