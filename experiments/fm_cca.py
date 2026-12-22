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
        yc = yc.reshape(len(yc), -1)  # mock ignores targets (deterministic features of X only)
        return [np.cos(sc.transform(X) @ W + b) for X in Xq]


class TabPFNEmbedder:
    name = "tabpfn"
    def __init__(self, n_estimators=2, model_path='auto'):
        from tabpfn import TabPFNRegressor
        self.mk = lambda: TabPFNRegressor(n_estimators=n_estimators, device="cpu", random_state=0, model_path=model_path, inference_precision=torch.float32)
    def embed(self, Xc, yc, Xq):
        # frozen weights; context = C rows only. One embedding per target column, concatenated.
        yc = yc.reshape(len(yc), -1)
        outs = [[] for _ in Xq]
        for j in range(yc.shape[1]):
            m = self.mk().fit(Xc, yc[:, j])
            for o, X in zip(outs, Xq):
                o.append(m.get_embeddings(X, data_source="test").mean(0))
        return [np.concatenate(o, 1) for o in outs]


CGRID = [0.01, 0.03, 0.1, 0.3, 0.6, 0.9]
LGRID = [1e-3, 1e-2, 1e-1, 1, 10]


def pc1_targets(X0c, X1c):
    """Leading PC of each view on context rows (same-view, unsupervised)."""
    out = []
    for X in (X0c, X1c):
        sc = StandardScaler().fit(X)
        out.append(PCA(1).fit(sc.transform(X)).transform(sc.transform(X))[:, 0])
    return out  # [target for view0 embedding, target for view1 embedding]


def pilot_cca_targets(X0c, X1c, k=3):
    """Pilot rCCA fit on context rows only; view v's embedding is conditioned on the OPPOSITE view's top-k variates."""
    c = select_c(X0c, X1c, CGRID)
    ZA, ZB = RCCA(c, k=k).fit(X0c, X1c).tf(X0c, X1c)
    return [ZB, ZA], c


def fm_eval(E0f, E0t, E1f, E1t, X1f, X1t):
    se0, se1 = StandardScaler().fit(E0f), StandardScaler().fit(E1f)
    E0f, E0t, E1f, E1t = se0.transform(E0f), se0.transform(E0t), se1.transform(E1f), se1.transform(E1t)
    c = select_c(E0f, E1f, CGRID)
    m = RCCA(c).fit(E0f, E1f)
    ZAt, ZBt = m.tf(E0t, E1t)
    ZAf, _ = m.tf(E0f, E1f)
    pred = ridge_fit(ZAf, X1f, 1e-6)(ZAt)
    r1 = dict(c=c, corr=canon_corr(ZAt, ZBt).round(3).tolist(), mse=float(((pred - X1t) ** 2).mean()), dim=E0f.shape[1])
    lam = select_lam(E0f, X1f, LGRID)
    r2 = dict(lam=lam, mse=float(((ridge_fit(E0f, X1f, lam)(E0t) - X1t) ** 2).mean()))
    return r1, r2


def upper_bound(X0tr, X1tr, X0t, X1t, n_cols, n_est, model_path):
    """Columnwise TabPFN regression X0 -> each X1 column; context = all train rows (C+F). Times each column."""
    from tabpfn import TabPFNRegressor
    mses, times = [], []
    for j in range(n_cols):
        t = time.time()
        m = TabPFNRegressor(n_estimators=n_est, device="cpu", random_state=0, inference_precision=torch.float32,
                              model_path=model_path)
        pred = m.fit(X0tr, X1tr[:, j]).predict(X0t)
        mses.append(float(((pred - X1t[:, j]) ** 2).mean()))
        times.append(time.time() - t)
        print(f"    upper col {j}: mse={mses[-1]:.3f} {times[-1]:.0f}s", flush=True)
    return mses, times


def run(regime, emb, targets, n_ctx, n_fit, n_test, seed, upper_cols, upper_est, model_path):
    rng = np.random.default_rng(seed)
    X0, X1 = make_views(n_ctx + n_fit + n_test, regime, rng)
    ic, jf, jt = np.arange(n_ctx), np.arange(n_ctx, n_ctx + n_fit), np.arange(n_ctx + n_fit, n_ctx + n_fit + n_test)
    assert not (set(ic) & set(jt)) and not (set(jf) & set(jt)) and not (set(ic) & set(jf))
    assert (len(ic), len(jf), len(jt)) == (n_ctx, n_fit, n_test)
    s0, s1 = StandardScaler().fit(X0[:n_ctx + n_fit]), StandardScaler().fit(X1[:n_ctx + n_fit])
    X0, X1 = s0.transform(X0), s1.transform(X1)
    jtrain = np.r_[ic, jf]
    res, out = {}, {}

    # reference lines (raw)
    for name, rows in {"raw rCCA (F rows)": jf, "raw rCCA (C+F rows)": jtrain}.items():
        A, B = X0[rows], X1[rows]
        c = select_c(A, B, CGRID)
        m = RCCA(c).fit(A, B)
        ZA, ZB = m.tf(X0[jt], X1[jt])
        pred = ridge_fit(m.tf(A, B)[0], B, 1e-6)(ZA)
        res[name] = dict(c=c, corr=canon_corr(ZA, ZB).round(3).tolist(), mse=float(((pred - X1[jt]) ** 2).mean()))
    for name, rows in {"ridge X0 (F rows)": jf, "ridge X0 (C+F rows)": jtrain}.items():
        lam = select_lam(X0[rows], X1[rows], LGRID)
        f = ridge_fit(X0[rows], X1[rows], lam)
        res[name] = dict(lam=lam, mse=float(((f(X0[jt]) - X1[jt]) ** 2).mean()))
        if rows is jtrain:
            ridge_col = ((f(X0[jt]) - X1[jt]) ** 2).mean(0)
    res["mean-predictor"] = dict(mse=float(((X1[jf].mean(0) - X1[jt]) ** 2).mean()))

    # FM embeddings under each in-context target
    for tname in targets:
        t = time.time()
        if tname == "pc1":
            y0, y1 = pc1_targets(X0[ic], X1[ic])
        else:
            (y0, y1), pc = pilot_cca_targets(X0[ic], X1[ic])
            res["pilot rCCA (ctx only)"] = dict(c=pc)
        E0f, E0t = emb.embed(X0[ic], y0, [X0[jf], X0[jt]])
        E1f, E1t = emb.embed(X1[ic], y1, [X1[jf], X1[jt]])
        r1, r2 = fm_eval(E0f, E0t, E1f, E1t, X1[jf], X1[jt])
        res[f"FM rCCA [{tname}]"], res[f"ridge FM(X0) [{tname}]"] = r1, r2
        out[f"embed_s[{tname}]"] = time.time() - t

    if upper_cols:
        t = time.time()
        mses, times = upper_bound(X0[jtrain], X1[jtrain], X0[jt], X1[jt], upper_cols, upper_est, model_path)
        d = X1.shape[1]
        out["upper"] = dict(cols=upper_cols, total_cols=d, mse_subset=float(np.mean(mses)),
                            ridge_raw_subset=float(ridge_col[:upper_cols].mean()), sec_per_col=float(np.mean(times)),
                            extrapolated_total_s=float(np.mean(times) * d), wall_s=time.time() - t)
    out["res"] = res
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="tabpfn", choices=["tabpfn", "mock"])
    ap.add_argument("--model_path", default="auto")
    ap.add_argument("--targets", default="pc1,pilot")
    ap.add_argument("--upper_cols", type=int, default=0, help="# of X1 columns for the columnwise-TabPFN upper bound (20 = all)")
    ap.add_argument("--upper_est", type=int, default=1)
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
        allres[regime] = [run(regime, emb, a.targets.split(","), a.n_ctx, a.n_fit, a.n_test, s, a.upper_cols, a.upper_est, a.model_path)
                          for s in range(a.seeds)]
        print(regime, "done", f"{time.time() - t0:.0f}s", flush=True)
    allres["wall_s"] = time.time() - t0
    allres["args"] = vars(a)
    json.dump(allres, open(a.out, "w"), indent=1)
    print("wall", allres["wall_s"])
