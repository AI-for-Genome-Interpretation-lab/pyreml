"""
Binomial and ordinal responses.

Against R::ordinal::clmm: the data, the simulated truth and the clmm estimates
are frozen by reference/categorical.py. Each scenario is fitted with Laplace and
with DL, and each pyreml estimate must be close to clmm's within the tolerance,
or else be closer to the truth than clmm's is, without overshooting it: no
farther from clmm's than the truth is, plus the tolerance. The variance is
compared in relative difference (to the true variance, with a tolerance on the
agreement with clmm capped at an absolute 0.5 for Laplace and 2.0 for DL), the thresholds, fixed effects
and predictions in RMSE of the difference.

Then two checks that do not rely on clmm:
    - a separated category (boundary case),
    - a multivariate fit (two categorical and one Gaussian responses, diagonal
      random variance) against the univariate fits it factorizes into.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from pyreml import MixedModel, Random, Residual

HERE = os.path.dirname(os.path.abspath(__file__))
REF_JSON = os.path.join(HERE, "data", "categorical.json")
REF_NPZ = os.path.join(HERE, "data", "categorical.npz")

with open(REF_JSON) as f:
    REF = json.load(f)

SCENARIOS = REF["config"]["scenarios"]

# tolerances, per method and quantity, relative for the variance and absolute
# otherwise: REML (pyreml) and ML (clmm) differ on the variance, DL is an
# approximation of the Laplace fit
TOL = {
    "laplace": {"variance": 0.25, "thresholds": 0.1, "fixed": 0.1, "blup": 0.1},
    "dl":      {"variance": 0.50, "thresholds": 0.3, "fixed": 0.3, "blup": 0.3},
}

# absolute caps on the variance tolerance: the relative one must never be looser
VARIANCE_CAP = {"laplace": 0.5, "dl": 2.0}

# DL is a first-order approximation, known to break down at high h2: not tested there
FITS = [(s, m) for s in SCENARIOS for m in TOL if not (m == "dl" and s.endswith("_h85"))]

# block levels separated in the simulated data (only observed in an extreme
# category): estimated as NaN by pyreml
SEPARATED = {"bino1_h50": 1}

## for multivariate only
RESPONSES = ["y", "b", "g"]
CATEGORICAL = ["y", "b"]

def rmse(estimate, reference):
    estimate, reference = np.asarray(estimate, dtype=float), np.asarray(reference, dtype=float)
    return float(np.sqrt(np.mean((estimate - reference) ** 2)))


def check(estimate, truth, clmm, tol, n_nan = 0, margin = None):
    """
    Close to clmm within tol, or else closer to the simulated truth than clmm
    is and no farther from clmm than the truth is, plus margin (tol by
    default), on the estimates that are not NaN, of which there must be n_nan.
    """
    margin = tol if margin is None else margin
    estimate = np.atleast_1d(np.asarray(estimate, dtype=float))
    keep = ~np.isnan(estimate)
    assert (~keep).sum() == n_nan
    estimate, truth, clmm = estimate[keep], np.atleast_1d(truth)[keep], np.atleast_1d(clmm)[keep]
    to_clmm, to_truth, clmm_to_truth = rmse(estimate, clmm), rmse(estimate, truth), rmse(clmm, truth)
    assert to_clmm <= tol or (to_truth < clmm_to_truth and to_clmm <= clmm_to_truth + margin), (
        f"vs clmm {to_clmm:.4g} (tolerance {tol}), vs truth {to_truth:.4g} (clmm vs truth {clmm_to_truth:.4g})"
    )


def load(name):
    with np.load(REF_NPZ) as z:
        return pd.DataFrame({
            "group": z[f"{name}_group"],
            "block": z[f"{name}_block"],
            "y": z[f"{name}_y"],
        })

@pytest.fixture(scope="module", params=FITS, ids=lambda p: f"{p[0]}-{p[1]}")
def fitted(request):
    name, method = request.param
    df = load(name)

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
    if method == "laplace":
        assert model.marginal_converged


def test_variance(fitted):
    """Relative to the true variance, which spans 0.18 to 5.7 across h2."""
    model, ref, method = fitted
    truth = ref["truth"]["sigma_u"]
    sigma = model.latent.random[0].variance["sigma"]
    # the cap binds the agreement with clmm only: the overshoot margin did not
    # exist before, and keeps the uncapped relative tolerance
    tol = min(TOL[method]["variance"], VARIANCE_CAP[method] / truth)
    check(sigma / truth, 1.0, ref["clmm"]["sigma_u"] / truth, tol, margin = TOL[method]["variance"])


def test_thresholds(fitted):
    model, ref, method = fitted
    base = REF["config"]["traits"][ref["trait"]]["base"]
    tau = model.latent.thresholds
    assert tau["threshold"].tolist() == list(range(base, base + len(ref["truth"]["thresholds"])))
    check(tau["estimate"], ref["truth"]["thresholds"], ref["clmm"]["thresholds"], TOL[method]["thresholds"])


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
    df = load("ordinal_h50")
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

    est = model.latent.estimates
    row = est.index[est["term"] == "C(block)[T.B02]"][0]
    assert np.isnan(est.loc[row, "estimate"])
    assert model.EEV.shape == (len(est), len(est))
    assert torch.isnan(model.EEV[row]).all() and torch.isnan(model.EEV[:, row]).all()

def test_categorical_laplace_retains_zero_residual_gradient():
    frame = pd.DataFrame({
        "group": np.repeat(np.arange(4), 6),
        "y": [0, 0, 0, 1, 1, 2, 0, 0, 1, 1, 2, 2, 0, 1, 1, 2, 2, 2, 0, 0, 1, 2, 2, 2],
    })
    model = MixedModel.from_dataframe(frame, "y", categorical="y", random=Random(unit="group"))
    model.latent.laplace = True
    gradient, = torch.autograd.grad(model.Laplace_loss(), model.residual.log_S)
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)

def multivariate_data():
    """ordinal_h50 on 4 blocks where every category is observed, plus a binary and a Gaussian response"""
    df = load("ordinal_h50")
    df = df[df["block"].isin(["B04", "B05", "B06", "B07"])].copy()
    df["b"] = (df["y"] >= 4).astype(int)                     # binary, coded 0-1
    rng = np.random.default_rng(0)
    groups = sorted(df["group"].unique())
    u = dict(zip(groups, rng.normal(size=len(groups))))
    blocks = {b: i / 4 for i, b in enumerate(sorted(df["block"].unique()))}
    df["g"] = 10 + df["block"].map(blocks) + df["group"].map(u) + rng.normal(size=len(df))
    return df


@pytest.fixture(scope="module", params=["laplace", "dl"])
def univariate(request):
    df = multivariate_data()
    fits = {
        r: MixedModel.from_dataframe(
            data        = df,
            response    = r,
            categorical = r if r in CATEGORICAL else None,
            fixed       = "1 + C(block)",
            random      = Random(unit = "group"),
        ).fit(laplace = request.param == "laplace", verbose = False)
        for r in RESPONSES
    }
    return request.param, df, fits


@pytest.mark.parametrize("left_hand", ["diag", "full"])
def test_multivariate(univariate, left_hand):
    """
    Two categorical responses (ordinal, binary) and a Gaussian one, with
    diagonal random variance: the likelihood factorizes into the univariate
    ones, so the multivariate fit must give the univariate results. With a
    full residual, the latent convention overrides the categorical rows and
    columns, and the factorization must hold all the same.
    """
    method, df, uni = univariate
    if method == "dl" and left_hand == "full":
        pytest.skip("DL approximation is stronger")

    multi = MixedModel.from_dataframe(
        data        = df,
        response    = RESPONSES,
        categorical = CATEGORICAL,
        fixed       = "1 + C(block)",
        random      = Random(unit = "group", left_hand = "diag"),
        residual    = Residual(left_hand = left_hand),
    ).fit(laplace = method == "laplace", verbose = False)

    def close(a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        np.testing.assert_allclose(a, b, rtol = 1e-4, atol = 1e-4 * np.abs(b).max())

    assert multi.opti_REML.converged and multi.newton_converged
    if method == "laplace":
        assert multi.marginal_converged

    sigma = np.diag(multi.latent.random[0].variance["sigma"])
    for i, r in enumerate(RESPONSES):
        close(sigma[i], uni[r].latent.random[0].variance["sigma"])

        est = multi.latent.estimates
        close(est.loc[est["response"] == r, "estimate"], uni[r].latent.estimates["estimate"])

        blup = multi.latent.random[0].table
        close(blup.loc[blup["response"] == r, "prediction"], uni[r].latent.random[0].table["prediction"])

        if r in CATEGORICAL:
            tau = multi.latent.thresholds
            assert tau.loc[tau["response"] == r, "threshold"].tolist() == uni[r].latent.thresholds["threshold"].tolist()
            close(tau.loc[tau["response"] == r, "estimate"], uni[r].latent.thresholds["estimate"])

    # the Gaussian residual is the only free residual parameter
    close(np.atleast_2d(multi.residual.variance["sigma"])[2, 2], uni["g"].residual.variance["sigma"])
    close(multi.neg2loglik, sum(m.neg2loglik for m in uni.values()))
    assert multi.n_params == sum(m.n_params for m in uni.values())

@pytest.mark.parametrize("name", ["ordinal_h50", "bino1_h50"])
def test_diagonal_latent_matches_dense(name, monkeypatch):
    """
    With categorical responses only, penalized() takes a diagonal shortcut
    (R_L = I). Forcing the dense path (a non-categorical response name makes
    the shortcut condition fail) must give the same Laplace terms and the
    same gradients. bino1_h50 carries a separated level.
    """
    model = MixedModel.from_dataframe(
        data=load(name), response="y", categorical="y",
        fixed="1 + C(block)", random=Random(unit="group"),
    )
    model.migrate(torch.double)
    model.latent.laplace = True
    model.Newton()                      # mode at the initial variances
    params = list(model.opti_REML.params)

    def evaluate():
        f, LH, RH, logdet_R, logdet_G, eta = model.penalized(
            model.beta_L, model.uhat_L, model.tau, True)
        loss = f + logdet_R + logdet_G + torch.logdet(0.5 * (LH + LH.T))
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        grads = [torch.zeros_like(p) if g is None else g for p, g in zip(params, grads)]
        return [t.detach() for t in (f, LH, RH, logdet_R, eta)], loss.detach(), grads

    diag_terms, diag_loss, diag_grads = evaluate()
    monkeypatch.setattr(model, "response", model.response + ["__dense__"])
    dense_terms, dense_loss, dense_grads = evaluate()

    for a, b in zip(diag_terms, dense_terms):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(diag_loss, dense_loss, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(diag_grads, dense_grads, rtol=1e-10, atol=1e-10)