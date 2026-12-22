"""Train and test views for every benchmark problem."""

from __future__ import annotations

import urllib.request
import zipfile
from functools import cache
from pathlib import Path

import h5py
import numpy as np
import rdata
import scipy.sparse as sp
from problems import signal, warped_gaussian

DATA = Path(__file__).parent / "data"
URLS = {
    "pbmc10k.h5": "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/"
    "pbmc_10k_protein_v3/pbmc_10k_protein_v3_filtered_feature_bc_matrix.h5",
    "breast.rda": "https://raw.githubusercontent.com/mixOmicsTeam/mixOmics/"
    "master/data/breast.TCGA.rda",
    "mfeat.zip": "https://archive.ics.uci.edu/static/public/72/multiple+features.zip",
}
Views = list[np.ndarray]


def download() -> None:
    """Fetch the public datasets once."""
    DATA.mkdir(exist_ok=True)
    for name, url in URLS.items():
        if not (DATA / name).exists():
            # 10x refuses urllib's default user agent.
            request = urllib.request.Request(url, headers={"User-Agent": "cca-zoo"})
            with urllib.request.urlopen(request) as response:
                (DATA / name).write_bytes(response.read())


@cache
def citeseq() -> Views:
    """PBMC CITE-seq (10x, CC BY 4.0): 1000 most variable genes, 14 proteins."""
    with h5py.File(DATA / "pbmc10k.h5") as f:
        m = f["matrix"]
        counts = sp.csc_matrix(
            (m["data"][:], m["indices"][:], m["indptr"][:]), shape=m["shape"][:]
        ).T.tocsr()
        kind = m["features/feature_type"][:]
        names = m["features/name"][:]
    rna = counts[:, kind == b"Gene Expression"].astype(np.float64)
    rna = sp.diags(1e4 / np.asarray(rna.sum(1)).ravel()) @ rna
    rna = rna.log1p().tocsc()
    mean = np.asarray(rna.mean(0)).ravel()
    var = np.asarray(rna.multiply(rna).mean(0)).ravel() - mean**2
    rna = rna[:, np.argsort(var)[-1000:]].toarray()
    antibody = (kind == b"Antibody Capture") & (np.char.find(names, b"control") < 0)
    protein = np.log1p(counts[:, antibody].toarray())
    return [rna, protein - protein.mean(1, keepdims=True)]


@cache
def breast() -> Views:
    """Breast TCGA from mixOmics: mRNA and miRNA of 220 tumours."""
    d = rdata.read_rda(DATA / "breast.rda")["breast.TCGA"]
    return [
        np.vstack([np.asarray(d[s][k]) for s in ("data.train", "data.test")])
        for k in ("mrna", "mirna")
    ]


@cache
def mfeat() -> Views:
    """UCI multiple features: Zernike moments and morphology of 2000 digits."""
    with zipfile.ZipFile(DATA / "mfeat.zip") as z:
        return [np.loadtxt(z.open(f"mfeat-{k}"), dtype=float) for k in ("zer", "mor")]


def _split(views: Views, rng: np.random.Generator, n: int, n_test: int) -> list[Views]:
    order = rng.permutation(len(views[0]))
    return [[v[idx] for v in views] for idx in (order[:n], order[n : n + n_test])]


def load(cell: dict, seed: int) -> list[Views]:
    """``[train, test]`` views of one benchmark cell."""
    rng = np.random.default_rng(seed)
    kind, n = cell["kind"], cell["n"]
    if kind == "citeseq":
        train, test = _split(citeseq(), rng, n, 2000)
        mean = train[0].mean(0)
        components = np.linalg.svd(train[0] - mean, full_matrices=False)[2][:50].T
        for split in (train, test):
            split[0] = (split[0] - mean) @ components
        return [train, test]
    if kind == "breast":
        return _split(breast(), rng, n, 70)
    if kind == "mfeat":
        return _split(mfeat(), rng, n, 2000 - n)
    if kind == "warped":
        views = warped_gaussian(rng, n + 2000)
    else:
        views = signal(rng, n + 2000, cell["p"], kind, cell["rho"], sparse=False)
    return [[v[:n] for v in views], [v[n:] for v in views]]
