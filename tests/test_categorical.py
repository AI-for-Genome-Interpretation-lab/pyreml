"""
Binomial and ordinal responses: pyreml against R::ordinal::clmm.

The data, the simulated truth and the clmm estimates are frozen by
reference/categorical.py. Each scenario is fitted with Laplace and with DL, and
each pyreml estimate must be close to clmm's within the tolerance, or else
closer to the truth than clmm's is:
the variance in absolute difference, the thresholds, fixed effects and
predictions in RMSE of the difference. The tolerances are a first
guess, to be calibrated on the observed differences.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from pyreml import MixedModel, Random

HERE = os.path.dirname(os.path.abspath(__file__))
REF_JSON = os.path.join(HERE, "data", "categorical.json")
REF_NPZ = os.path.join(HERE, "data", "categorical.npz")

with open(REF_JSON) as f:
    REF = json.load(f)

SCENARIOS = REF["config"]["scenarios"]

# absolute tolerances, per method and quantity: REML (pyreml) and ML (clmm)
# differ on the variance, DL is an approximation of the Laplace fit
TOL = {
    "laplace": {"variance": 0.5, "thresholds": 0.1, "fixed": 0.1, "blup": 0.1},
    "dl":      {"variance": 2.0, "thresholds": 0.3, "fixed": 0.3, "blup": 0.3},
}

# DL is a first-order approximation, known to break down at high h2: not tested there
FITS = [(s, m) for s in SCENARIOS for m in TOL if not (m == "dl" and s.endswith("_h85"))]

# block levels separated in the simulated data (only observed in an extreme
# category): estimated as NaN by pyreml
SEPARATED = {"bino1_h50": 1}

def rmse(estimate, reference):
    estimate, reference = np.asarray(estimate, dtype=float), np.asarray(reference, dtype=float)
    return float(np.sqrt(np.mean((estimate - reference) ** 2)))


def check(estimate, truth, clmm, tol, n_nan = 0):
    """
    Close to clmm within tol, or else closer to the simulated truth than clmm
    is, on the estimates that are not NaN, of which there must be n_nan.
    """
    estimate = np.atleast_1d(np.asarray(estimate, dtype=float))
    keep = ~np.isnan(estimate)
    assert (~keep).sum() == n_nan
    estimate, truth, clmm = estimate[keep], np.atleast_1d(truth)[keep], np.atleast_1d(clmm)[keep]
    to_clmm, to_truth, clmm_to_truth = rmse(estimate, clmm), rmse(estimate, truth), rmse(clmm, truth)
    assert to_clmm <= tol or to_truth < clmm_to_truth, (
        f"vs clmm {to_clmm:.4g} (tolerance {tol}), vs truth {to_truth:.4g} (clmm vs truth {clmm_to_truth:.4g})"
    )

@pytest.fixture(scope="module", params=FITS, ids=lambda p: f"{p[0]}-{p[1]}")
def fitted(request):
    name, method = request.param
    with np.load(REF_NPZ) as z:
        df = pd.DataFrame({
            "group": z[f"{name}_group"],
            "block": z[f"{name}_block"],
            "y": z[f"{name}_y"],
        })

    model = MixedModel.from_dataframe(
        data        = df,
        response    = "y",
        categorical = "y",
        fixed       = "1 + C(block)",
        random      = Random(unit = "group"),
    ).fit(laplace = method == "laplace", verbose = False)

    return model, {**REF["scenarios"][name], "name": name}, method


def test_converged(fitted):
    model, _, method = fitted
    assert model.latent.laplace == (method == "laplace")
    assert model.opti_REML.converged
    assert model.newton_converged


def test_variance(fitted):
    model, ref, method = fitted
    sigma = model.latent.random[0].variance["sigma"]
    check(sigma, ref["truth"]["sigma_u"], ref["clmm"]["sigma_u"], TOL[method]["variance"])


def test_thresholds(fitted):
    model, ref, method = fitted
    tau = model.latent.thresholds["estimate"]
    check(tau, ref["truth"]["thresholds"], ref["clmm"]["thresholds"], TOL[method]["thresholds"])


def test_fixed(fitted):
    model, ref, method = fitted
    terms = list(ref["truth"]["fixed"])
    est = model.latent.estimates.set_index("term")["estimate"].loc[terms]
    check(
        est,
        [ref["truth"]["fixed"][t] for t in terms],
        [ref["clmm"]["fixed"][t] for t in terms],
        TOL[method]["fixed"],
        n_nan = SEPARATED.get(ref["name"], 0),
    )


def test_blup(fitted):
    model, ref, method = fitted
    groups = list(ref["truth"]["u"])
    pred = model.latent.random[0].table.set_index("unit")["prediction"].loc[groups]
    check(
        pred,
        [ref["truth"]["u"][g] for g in groups],
        [ref["clmm"]["u"][g] for g in groups],
        TOL[method]["blup"],
    )


def test_separated_category():
    """
    Boundary case: a block only observed in the highest category is separated,
    and takes that category away from the latent model. Its effect and the
    highest threshold are NaN, the others are estimated.
    """
    with np.load(REF_NPZ) as z:
        df = pd.DataFrame({
            "group": z["ordinal_h50_group"],
            "block": z["ordinal_h50_block"],
            "y": z["ordinal_h50_y"],
        })
    df = df[df["block"].isin(["B01", "B02"])].copy()
    df.loc[df["block"] == "B02", "y"] = 5                        # B02 only in the highest category
    df.loc[(df["block"] == "B01") & (df["y"] == 5), "y"] = 4     # which B01 then never reaches

    with pytest.warns(UserWarning, match="separation"):
        model = MixedModel.from_dataframe(
            data        = df,
            response    = "y",
            categorical = "y",
            fixed       = "1 + C(block)",
            random      = Random(unit = "group"),
        )
    model.fit(verbose = False)

    tau = model.latent.thresholds
    assert tau["threshold"].tolist() == [1, 2, 3, 4]
    assert np.isfinite(tau["estimate"].iloc[:3]).all() and np.isnan(tau["estimate"].iloc[3])
    assert np.all(np.diff(tau["estimate"].iloc[:3]) > 0)

    est = model.latent.estimates.set_index("term")
    assert np.isnan(est.loc["C(block)[T.B02]", "estimate"])
    assert model.EEV.shape == (len(est), len(est))


def test_categorical_laplace_retains_zero_residual_gradient():
    frame = pd.DataFrame({
        "group": np.repeat(np.arange(4), 6),
        "y": [0, 0, 0, 1, 1, 2, 0, 0, 1, 1, 2, 2, 0, 1, 1, 2, 2, 2, 0, 0, 1, 2, 2, 2],
    })
    model = MixedModel.from_dataframe(frame, "y", categorical="y", random=Random(unit="group"))
    model.latent.laplace = True
    gradient, = torch.autograd.grad(model.Laplace_loss(), model.residual.log_S)
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)
