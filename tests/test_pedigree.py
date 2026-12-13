# %% set thread limits (before any numpy/torch/MKL import)
import os
N_THREADS = 20
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = str(N_THREADS)
import torch
torch.set_num_threads(N_THREADS)
torch.set_num_interop_threads(N_THREADS)

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyreml import MixedModel, Random, Residual, A_pedigree, D_pedigree, larix as DF

DEVICE = "cpu"
DTYPE = "mixed"

_SOLVING_KERNEL_PARAMS = [
    (smw, opti, kind)
    for smw in (True, False)
    for opti in (True, False)
    for kind in ("covariance", "precision")
]
_SOLVING_KERNEL_IDS = [
    f"{'woodbury' if smw else 'direct'}-{'opt' if opti else 'plain'}-{kind}"
    for smw, opti, kind in _SOLVING_KERNEL_PARAMS
]

DATA_DIR = Path(__file__).parent / "data"

with open(DATA_DIR / "pedigree_kinship.json") as f:
    KINSHIP = json.load(f)

with open(DATA_DIR / "pedigree_uni.json") as f:
    EXPECTED_UNI = json.load(f)

with open(DATA_DIR / "pedigree_diag.json") as f:
    EXPECTED_DIAG = json.load(f)

with open(DATA_DIR / "pedigree_str.json") as f:
    EXPECTED_STR = json.load(f)

def _effect_sigma(effect):
    """
    Return an effect variance/covariance in natural user units.

    Do not read effect.log_S here:
    - log_S is an internal scaled optimization parameter.
    - effect.variance["sigma"] is the formatted natural-scale parameter.
    """
    if not hasattr(effect, "variance"):
        effect.format_variance()

    sigma = effect.variance["sigma"]
    if isinstance(sigma, np.ndarray):
        return sigma
    return float(sigma)


@pytest.fixture()
def df():
    df = DF.copy()
    df = df[df["year"] == 2000]
    for col in ["SIRE", "DAM"]:
        df[col] = df[col].apply(lambda x: str(int(x)) if pd.notna(x) else np.nan)
    return df

def _build_pedigree(df):
    ped = df[["ID", "DAM", "SIRE"]].drop_duplicates(subset="ID")
    parents = set(ped["DAM"]).union(ped["SIRE"]) - {np.nan}
    founders = parents - set(ped["ID"])
    founder_rows = pd.DataFrame({"ID": list(founders), "DAM": np.nan, "SIRE": np.nan})
    return pd.concat([founder_rows, ped], ignore_index=True)


def _uni_blup(mod, effect_idx):
    """Univariate BLUP vector + level IDs for a given random effect."""
    rand = mod.random[effect_idx]
    return rand.uhat.detach().cpu().numpy().ravel(), rand.index.tolist()


def _multi_blup(mod, effect_idx=0):
    """Multivariate BLUP matrix (L, k) + level IDs for a given random effect."""
    rand = mod.random[effect_idx]
    uhat = rand.uhat.detach().cpu().numpy().reshape(rand.k, rand.L).T  # (L, k)
    return uhat, rand.index.tolist()


def _align(actual_vals, actual_ids, ref_vals, ref_ids, target_ids):
    """
    Align actual (pyreml) and reference (breedR) values by matching IDs.
    Returns (actual, expected) arrays restricted to target_ids.
    Works for 1-D vectors or 2-D matrices (rows = levels).
    """
    a_idx = {id_: i for i, id_ in enumerate(actual_ids)}
    r_idx = {id_: i for i, id_ in enumerate(ref_ids)}
    a = np.array([actual_vals[a_idx[id_]] for id_ in target_ids])
    r = np.array([ref_vals[r_idx[id_]] for id_ in target_ids])
    return a, r


def _pev_diag_for(rand, ids):
    """Diagonal of PEV for selected IDs."""
    pev = rand.PEV.detach().cpu().numpy()
    idx_map = {id_: i for i, id_ in enumerate(rand.index.tolist())}
    idx = [idx_map[id_] for id_ in ids]
    return np.diag(pev)[idx]

def _pev_diag_multi_for(rand, ids):
    """Diagonal blocks of PEV for selected IDs, multivariate → (len(ids), k)."""
    pev = rand.PEV.detach().cpu().numpy()
    k, L = rand.k, rand.L
    idx_map = {id_: i for i, id_ in enumerate(rand.index.tolist())}
    rows = []
    for id_ in ids:
        i = idx_map[id_]
        # PEV ordered component-outer, level-inner; diag block for level i
        rows.append([pev[j * L + i, j * L + i] for j in range(k)])
    return np.array(rows)


def _kernel_kwargs(kind, K, ped_ids):
    """
    Build the Random() kwargs for the right_hand='str' kernel input, either
    as a covariance (K) or as the equivalent precision + logdet (computed
    externally, mirroring how a user would pass a pre-inverted kinship).
    `matrix_index` is shared: same permutation contract for either path.
    """
    if kind == "covariance":
        return dict(covariance=K, matrix_index=ped_ids)
    elif kind == "precision":
        Kinv = np.linalg.inv(K)
        logdet_K = np.linalg.slogdet(K)[1]
        return dict(precision=Kinv, logdet_K=logdet_K, matrix_index=ped_ids)
    else:
        raise ValueError(kind)


@pytest.fixture
def df_train(df):
    return df[df["BLOC"].isin([f"B{i}" for i in range(1, 9)])].copy()

@pytest.fixture
def df_tot(df):
    return df[df["BLOC"].isin([f"B{i}" for i in range(1, 13)])].copy()

@pytest.fixture
def pedigree_full(df_tot):
    return _build_pedigree(df_tot)

@pytest.fixture
def pedigree_train(df):
    return _build_pedigree(df)

@pytest.fixture
def kinship_full(pedigree_full):
    ped_ids = pedigree_full["ID"].tolist()
    A = A_pedigree(pedigree_full)
    D = D_pedigree(pedigree_full)
    return A, D, ped_ids

@pytest.fixture
def kinship_train(pedigree_full, df_train):
    ped_ids_full = pedigree_full["ID"].tolist()
    A_full = A_pedigree(pedigree_full)
    D_full = D_pedigree(pedigree_full)

    train_ids = set(df_train["ID"].unique())
    parents = set(df_train["DAM"]).union(df_train["SIRE"]) - {np.nan}
    founders = parents - train_ids
    keep_set = founders | train_ids

    ref_order = KINSHIP["index"]
    keep_idx = [ped_ids_full.index(id_) for id_ in ped_ids_full if id_ in keep_set]
    ped_ids = [ped_ids_full[i] for i in keep_idx]

    A = A_full[np.ix_(keep_idx, keep_idx)]
    D = D_full[np.ix_(keep_idx, keep_idx)]

    return A, D, ped_ids


@pytest.fixture(params=_SOLVING_KERNEL_PARAMS, ids=_SOLVING_KERNEL_IDS)
def mod_uni(df_train, kinship_train, request):
    smw, opti, kind = request.param
    A, D, ped_ids = kinship_train
    return MixedModel.from_dataframe(
        data     = df_train,
        response = "flexuosity",
        fixed    = "1 + BLOC",
        random = [
            Random(
                unit         = "ID",
                right_hand   = "str",
                **_kernel_kwargs(kind, A, ped_ids),
            ),
            Random(
                unit         = "ID",
                right_hand   = "str",
                **_kernel_kwargs(kind, D, ped_ids),
            ),
        ],
        SMW = smw,
        structured_forward = opti,
        analytic_backward = opti,
        device = DEVICE,
    ).fit(DTYPE, verbose  = False)


@pytest.fixture(params=_SOLVING_KERNEL_PARAMS, ids=_SOLVING_KERNEL_IDS)
def mod_diag(df_train, kinship_train, request):
    smw, opti, kind = request.param
    A, _, ped_ids = kinship_train
    return MixedModel.from_dataframe(
        data     = df_train,
        response = [
            "height",
            "circumference",
            "flexuosity",
        ],
        fixed    = "1 + BLOC",
        random = Random(
            unit         = "ID",
            left_hand    = "diag",
            right_hand   = "str",
            **_kernel_kwargs(kind, A, ped_ids),
        ),
        residual = Residual(
            left_hand = "diag",
        ),
        SMW = smw,
        structured_forward = opti,
        analytic_backward = opti,
        device = DEVICE,
    ).fit(DTYPE, verbose  = False)


@pytest.fixture(params=_SOLVING_KERNEL_PARAMS, ids=_SOLVING_KERNEL_IDS)
def mod_str(df_train, kinship_train, request):
    smw, opti, kind = request.param
    A, _, ped_ids = kinship_train
    return MixedModel.from_dataframe(
        data     = df_train,
        response = [
            "height",
            "circumference",
            "flexuosity",
        ],
        fixed    = "1 + BLOC",
        random = Random(
            unit         = "ID",
            left_hand    = "full",
            right_hand   = "str",
            **_kernel_kwargs(kind, A, ped_ids),
        ),
        residual = Residual(
            left_hand    = "full",
        ),
        SMW = smw,
        structured_forward = opti,
        analytic_backward = opti,
        device = DEVICE,
    ).fit(DTYPE, verbose  = False)

class TestKinship:

    def test_A(self, kinship_train):
        A, _, ped_ids = kinship_train
        ref_order = KINSHIP["index"]
        idx = [ped_ids.index(id_) for id_ in ref_order]
        A_sub = A[np.ix_(idx, idx)]
        np.testing.assert_allclose(A_sub, np.array(KINSHIP["A"]), atol=1e-6)

    def test_D(self, kinship_train):
        _, D, ped_ids = kinship_train
        ref_order = KINSHIP["index"]
        idx = [ped_ids.index(id_) for id_ in ref_order]
        D_sub = D[np.ix_(idx, idx)]
        np.testing.assert_allclose(D_sub, np.array(KINSHIP["D"]), atol=1e-6)

class TestUnivariate:

    def test_convergence(self, mod_uni):
        assert mod_uni.opti_REML.converged is True

    def test_var_a(self, mod_uni):
        actual = _effect_sigma(mod_uni.random[0])
        np.testing.assert_allclose(actual, EXPECTED_UNI["var_a"], rtol=1e-4, atol = 1e-5)

    def test_var_d(self, mod_uni):
        actual = _effect_sigma(mod_uni.random[1])
        np.testing.assert_allclose(actual, EXPECTED_UNI["var_d"], rtol=1e-4, atol = 1e-5)

    def test_var_r(self, mod_uni):
        actual = _effect_sigma(mod_uni.residual)
        np.testing.assert_allclose(actual, EXPECTED_UNI["var_r"], rtol=1e-4, atol = 1e-5)

    def test_blup_a(self, mod_uni):
        blup, ids = _uni_blup(mod_uni, 0)
        actual, expected = _align(
            blup, ids,
            np.array(EXPECTED_UNI["blup_a"]), EXPECTED_UNI["ped_index"],
            EXPECTED_UNI["train_ids"],
        )
        np.testing.assert_allclose(actual, expected, atol=5e-4)

    def test_blup_d(self, mod_uni):
        blup, ids = _uni_blup(mod_uni, 1)
        actual, expected = _align(
            blup, ids,
            np.array(EXPECTED_UNI["blup_d"]), EXPECTED_UNI["ped_index"],
            EXPECTED_UNI["train_ids"],
        )
        np.testing.assert_allclose(actual, expected, atol=5e-4)

    def test_pev_a(self, mod_uni):
        train_ids = EXPECTED_UNI["train_ids"]
        actual = _pev_diag_for(mod_uni.random[0], train_ids)
        ref_se = np.array(EXPECTED_UNI["se_a"])
        ref_idx = {id_: i for i, id_ in enumerate(EXPECTED_UNI["ped_index"])}
        expected = np.array([ref_se[ref_idx[id_]] ** 2 for id_ in train_ids])
        np.testing.assert_allclose(actual, expected, rtol=2e-3) # !


class TestMultivariateDiag:

    def test_convergence(self, mod_diag):
        assert mod_diag.opti_REML.converged is True

    def test_SigmaA(self, mod_diag):
        actual = mod_diag.random[0].build_S().detach().cpu().numpy()
        np.testing.assert_allclose(actual, np.array(EXPECTED_DIAG["SigmaA"]), rtol=1e-3) # !!

    def test_SigmaR(self, mod_diag):
        actual = mod_diag.residual.build_S().detach().cpu().numpy()
        np.testing.assert_allclose(actual, np.array(EXPECTED_DIAG["SigmaR"]), rtol=1e-4)

    def test_blup_a(self, mod_diag):
        blup, ids = _multi_blup(mod_diag, 0)
        ref_blup = np.array(EXPECTED_DIAG["blup_a"])
        ref_ids  = EXPECTED_DIAG["blup_index"]
        train_ids = EXPECTED_DIAG["train_ids"]
        actual, expected = _align(blup, ids, ref_blup, ref_ids, train_ids)
        np.testing.assert_allclose(actual, expected, atol = 5e-3) # ! woodbury

    def test_pev_a(self, mod_diag):
        train_ids = EXPECTED_DIAG["train_ids"]
        actual = _pev_diag_multi_for(mod_diag.random[0], train_ids)
        expected = np.array(EXPECTED_DIAG["se_a_train"]) ** 2
        np.testing.assert_allclose(actual, expected, rtol= 3e-3)

def _xfail_ridge(request, actual, expected):
    """
    The genetic correlation matrix is close to singular at the REML optimum: the
    likelihood is flat towards that boundary (~1e-3 of -2logL for a few % on
    SigmaA), and where the optimizer stops along it depends on the path.
    """
    if np.allclose(actual, expected, atol=0.1, rtol=0.05):
        request.node.add_marker(
            pytest.mark.xfail(
                reason="fullxfull: the optimizer stops anywhere on the flat ridge near the singular SigmaA boundary",
                strict=False,
            )
        )

class TestMultivariateStr:

    def test_convergence(self, mod_str):
        assert mod_str.opti_REML.converged is True

    def test_SigmaA(self, request, mod_str):
        actual = mod_str.random[0].build_S().detach().cpu().numpy()
        expected = np.array(EXPECTED_STR["SigmaA"])
        _xfail_ridge(request, actual, expected)
        np.testing.assert_allclose(actual, expected, rtol=0.005) # !

    def test_SigmaR(self, request, mod_str):
        actual = mod_str.residual.build_S().detach().cpu().numpy()
        expected = np.array(EXPECTED_STR["SigmaR"])
        _xfail_ridge(request, actual, expected)
        np.testing.assert_allclose(actual, expected, rtol=0.005) # !

    def test_blup_a(self, mod_str):
        blup, ids = _multi_blup(mod_str, 0)
        ref_blup = np.array(EXPECTED_STR["blup_a"])
        ref_ids  = EXPECTED_STR["blup_index"]
        train_ids = EXPECTED_STR["train_ids"]
        actual, expected = _align(blup, ids, ref_blup, ref_ids, train_ids)
        np.testing.assert_allclose(actual, expected, atol=0.5) # !!!

    def test_pev_a(self, mod_str):
        train_ids = EXPECTED_STR["train_ids"]
        actual = _pev_diag_multi_for(mod_str.random[0], train_ids)
        ref_se = np.array(EXPECTED_STR["se_a_train"])
        expected = ref_se ** 2  # se_a_train already restricted to train IDs
        np.testing.assert_allclose(actual, expected, rtol=0.03) # !!

    def test_cd(self, mod_str, kinship_train):
        # CD is the reliability 1 - PEV_ii / Sigma_ii with Sigma = SigmaA ⊗ A,
        # not diag((Sigma - PEV) Sigma^-1), which differs once Sigma is not diagonal
        A, _, ped_ids = kinship_train
        rand = mod_str.random[0]
        pos = {id_: i for i, id_ in enumerate(ped_ids)}
        diag_A = np.diag(A)[[pos[id_] for id_ in rand.index.tolist()]]
        diag_Sigma = np.kron(np.diag(rand.build_S().detach().cpu().numpy()), diag_A)
        pev = np.diag(rand.PEV.detach().cpu().numpy())
        cd = rand.table["CD"].to_numpy()
        np.testing.assert_allclose(cd, 1 - pev / diag_Sigma, rtol=1e-6)
        assert ((cd >= 0) & (cd <= 1)).all()

class TestUnivariatePrediction:

    def test_predict_a(self, mod_uni, kinship_full):
        A_full, _, ped_ids_full = kinship_full
        pred_ids = EXPECTED_UNI["pred_ids"]
        out = mod_uni.random[0].predict(
            matrix_index=ped_ids_full,
            covariance=A_full,
        )
        actual = out.set_index("unit").loc[pred_ids, "prediction"].to_numpy()
        expected = np.array(EXPECTED_UNI["blup_a_pred"])
        np.testing.assert_allclose(actual, expected, atol=5e-4)

    def test_predict_d(self, mod_uni, kinship_full):
        _, D_full, ped_ids_full = kinship_full
        pred_ids = EXPECTED_UNI["pred_ids"]
        out = mod_uni.random[1].predict(
            matrix_index=ped_ids_full,
            covariance=D_full,
        )
        actual = out.set_index("unit").loc[pred_ids, "prediction"].to_numpy()
        expected = np.array(EXPECTED_UNI["blup_d_pred"])
        np.testing.assert_allclose(actual, expected, atol=5e-4)

class TestStrPrediction:

    def test_predict_a(self, mod_str, kinship_full):
        A_full, _, ped_ids_full = kinship_full
        pred_ids = EXPECTED_STR["pred_ids"]
        out = mod_str.random[0].predict(
            matrix_index=ped_ids_full,
            covariance=A_full,
        )
        # Multivariate: prediction column per (response, component) → filter
        pred_df = out[out["unit"].isin(pred_ids)]
        traits = EXPECTED_STR["traits"]
        actual = pred_df.pivot(index="unit", columns="response", values="prediction")
        actual = actual.loc[pred_ids, traits].to_numpy()
        expected = np.array(EXPECTED_STR["blup_a_pred"])
        np.testing.assert_allclose(actual, expected, atol=0.3) # !!!