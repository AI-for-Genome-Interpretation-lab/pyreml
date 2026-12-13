import gc
import json
import weakref
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyreml import (
    MixedModel,
    Random,
    Residual,
    A_pedigree,
    prepare_pedigree,
    larix as DF,
)

DEVICE = "cpu"
DTYPE = "mixed"

DATA_DIR = Path(__file__).parent / "data"

with open(DATA_DIR / "regression_fixed.json") as f:
    EXPECTED_FIXED_REG = json.load(f)

with open(DATA_DIR / "regression_random.json") as f:
    EXPECTED_RANDOM_REG = json.load(f)

SOLVING = [(True, True), (True, False), (False, True), (False, False)]
SOLVING_IDS = ["woodbury-opt", "woodbury-plain", "direct-opt", "direct-plain"]


@pytest.fixture
def df():

    df = DF.copy()
    df = df[df["year"] == 2000]
    df["circumference"] = (df["circumference"] - df["circumference"].mean()) / df["circumference"].std()
    df["height"] = (df["height"] - df["height"].mean()) / df["height"].std()
    df["ID"] = np.arange(len(df))

    return df


@pytest.fixture
def mod_ols(df):
    return MixedModel.from_dataframe(
        data=df,
        response="height",
        fixed="1 + BLOC + circumference",
        device = DEVICE,
    ).fit(DTYPE, verbose  = False)


@pytest.fixture(params=SOLVING, ids=SOLVING_IDS)
def mod_lmm(df, request, profiling):
    smw, opti = request.param
    return MixedModel.from_dataframe(
        data=df,
        response="height",
        fixed="1 + circumference",
        random=Random(
            unit="BLOC",
            formula="1 + circumference",
            left_hand="full",
        ),
        SMW=smw,
        structured_forward=opti,
        analytic_backward=opti,
        device = DEVICE,
        profiling = profiling,
    ).fit(DTYPE, verbose  = False)


@pytest.fixture(params=[True, False], ids=["profiled", "joint"])
def profiling(request):
    return request.param


@pytest.fixture
def df_longitudinal():
    """Full longitudinal Larix data, year shifted to a zero origin."""
    df = DF.copy()
    df["year"] = df["year"] - df["year"].min()
    return df


@pytest.fixture
def mod_degenerate(df_longitudinal, profiling):
    """
    Genetic + permanent environment random regression: the same unit carries a
    kinship-structured and an iid 1 + year term, on top of a year-heterogeneous
    residual. Optimizing beta jointly with the variances drifts into an
    ill-conditioned region and stalls: the fit must be flagged degenerate and
    not converged. With beta profiled out, it converges cleanly.
    """
    ped = prepare_pedigree(df_longitudinal[["ID", "DAM", "SIRE"]])
    K = A_pedigree(ped)

    return MixedModel.from_dataframe(
        data=df_longitudinal,
        response="height",
        fixed="1 + year",
        random=[
            Random(
                unit="ID",
                formula="1 + year",
                left_hand="full",
                right_hand="str",
                covariance=K,
                matrix_index=ped["id"].tolist(),
            ),
            Random(
                unit="ID",
                formula="1 + year",
                left_hand="full",
                right_hand="iid",
            ),
        ],
        residual=Residual(
            left_hand="iid",
            right_hand="het",
            het_formula="C(year)",
        ),
        device=DEVICE,
        profiling=profiling,
    ).fit(DTYPE, verbose=False)


@pytest.fixture
def mod_permanent(df_longitudinal):
    """
    Same random regression, permanent environment only. Dropping the
    kinship-structured term removes the competition on the slope variance and
    leaves the likelihood well resolved.
    """
    return MixedModel.from_dataframe(
        data=df_longitudinal,
        response="height",
        fixed="1 + year",
        random=Random(
            unit="ID",
            formula="1 + year",
            left_hand="full",
            right_hand="iid",
        ),
        residual=Residual(
            left_hand="iid",
            right_hand="het",
            het_formula="C(year)",
        ),
        device=DEVICE,
    ).fit(DTYPE, verbose=False)

class TestOLS:

    def test_do_REML(self, mod_ols):
        assert mod_ols.do_REML is False

    def test_random(self, mod_ols):
        assert mod_ols.random == []

    def test_response(self, mod_ols):
        assert mod_ols.response == ["height"]

    def test_beta(self, mod_ols):
        expected = EXPECTED_FIXED_REG["beta"]
        actual = mod_ols.estimates["estimate"].tolist()
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_eev(self, mod_ols):
        expected = EXPECTED_FIXED_REG["eev"]
        actual = mod_ols.EEV.detach().cpu().numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_residuals(self, mod_ols):
        expected = EXPECTED_FIXED_REG["residuals"]
        actual = mod_ols.residual.table["residual"].tolist()
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_tvals(self, mod_ols):
        expected = EXPECTED_FIXED_REG["tvals"]
        actual = mod_ols.estimates["t"].tolist()
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_aic(self, mod_ols):
            expected = EXPECTED_FIXED_REG["aic"]
            actual = float(mod_ols.AIC)
            np.testing.assert_allclose(actual, expected, atol=1e-10)

class TestLMM:

    def test_convergence(self, mod_lmm):
        assert mod_lmm.opti_REML.converged is True

    def test_do_REML(self, mod_lmm):
        assert mod_lmm.do_REML is True

    def test_response(self, mod_lmm):
        assert mod_lmm.response == ["height"]

    def test_beta(self, mod_lmm):
        expected = EXPECTED_RANDOM_REG["beta"]
        actual = mod_lmm.estimates["estimate"].tolist()
        np.testing.assert_allclose(actual, expected, atol=1e-4)

    def test_eev(self, mod_lmm):
        expected = EXPECTED_RANDOM_REG["eev"]
        actual = mod_lmm.EEV.detach().cpu().numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-4)

    def test_varcorr(self, mod_lmm):
        expected = EXPECTED_RANDOM_REG["varcorr"]
        actual = mod_lmm.random[0].build_S().detach().cpu().numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-4)

    def test_sigma_r(self, mod_lmm):
        expected = EXPECTED_RANDOM_REG["sigma_r"]
        actual = float(mod_lmm.residual.variance["sigma"])
        np.testing.assert_allclose(actual, expected, atol=1e-4)

    def test_blup(self, mod_lmm):
        expected = np.array(EXPECTED_RANDOM_REG["blup"])  # (n_levels, n_components)
        rand = mod_lmm.random[0]
        # pyreml: (n_components * n_levels,) -> reshape to (n_components, n_levels) -> T
        actual = rand.uhat.detach().cpu().numpy().reshape(rand.c, rand.L).T
        np.testing.assert_allclose(actual, expected, atol=1e-4)

    def test_residuals(self, mod_lmm):
        expected = EXPECTED_RANDOM_REG["residuals"]
        actual = mod_lmm.residual.table["residual"].tolist()
        np.testing.assert_allclose(actual, expected, atol=1e-4)

    def test_pev_diagonal_blocks(self, mod_lmm):
        expected = np.array(EXPECTED_RANDOM_REG["pev"])  # (2, 2, n_levels)
        rand = mod_lmm.random[0]
        pev = rand.PEV.detach().cpu().numpy()  # (k*c*L, k*c*L)
        c, L = rand.c, rand.L
        for i in range(L):
            # diagonal block for level i: rows/cols i, i+L (component-outer, level-inner)
            idx = [i + j * L for j in range(c)]
            block = pev[np.ix_(idx, idx)]
            np.testing.assert_allclose(block, expected[:, :, i], atol=2.5e-3)

    def test_tvals(self, mod_lmm):
        expected = EXPECTED_RANDOM_REG["tvals"]
        actual = mod_lmm.estimates["t"].tolist()
        np.testing.assert_allclose(actual, expected, rtol=1e-5) # woodbury

    def test_aic(self, mod_lmm):
        expected = EXPECTED_RANDOM_REG["aic"]
        actual = float(mod_lmm.AIC)
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_no_reference_cycle(self, df):
        # direct solve + closed-form gradient: beta.grad used to carry a graph
        # back to beta through V-inverse, a cycle invisible to the garbage
        # collector that leaked one n x n matrix per fit
        model = MixedModel.from_dataframe(
            data=df,
            response="height",
            fixed="1 + circumference",
            random=Random(unit="BLOC", formula="1 + circumference", left_hand="full"),
            SMW=False,
            structured_forward=True,
            analytic_backward=True,
            device=DEVICE,
        ).fit(DTYPE, verbose=False)
        beta = weakref.ref(model.beta)
        del model
        gc.collect()
        assert beta() is None

class TestGeneticAndPermanentEnvironment:

    def test_degenerate_flag(self, mod_degenerate, profiling):
        assert mod_degenerate.opti_REML.degenerate is not profiling

    def test_converged(self, mod_degenerate, profiling):
        assert mod_degenerate.opti_REML.converged is profiling


class TestPermanentEnvironment:

    def test_not_degenerate(self, mod_permanent):
        assert mod_permanent.opti_REML.degenerate is False

    def test_converged(self, mod_permanent):
        assert mod_permanent.opti_REML.converged is True