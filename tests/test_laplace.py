"""
Laplace on a Gaussian model: the approximation is exact, so forcing it on a
GBLUP must give the REML results.

A GBLUP of DTF1 (meiosim, Arabidopsis, 1000 SNPs) is fitted twice from the same
specification: once with .fit(), once with Laplace forced through the internal
attributes, along the path .fit() takes with Laplace: latent.laplace, .Laplace(),
.marginal() (thresholds and fixed effects on the marginal likelihood, identical
to the joint mode in the Gaussian case) and the final .Newton() on the random
effects.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from meiosim import Arabidopsis
from meiosim.Population import MISSING
from pyreml import MixedModel, Random, A_genomic

DTYPE = "double"
TOL = 1e-5


@pytest.fixture(scope="module")
def data():
    pop = Arabidopsis(n_SNPs = 1000, seed = 42)
    df = pop.phenotypes[["individual", "DTF1"]].dropna().reset_index(drop = True)

    geno = pd.DataFrame(pop.genotypes, index = pop.metadata["individual"])
    snp = geno.loc[df["individual"]].to_numpy().astype(np.float64)
    snp[snp == MISSING] = np.nan
    K = A_genomic(snp - 1.0, shrink = True)

    return {"df": df, "K": K, "ids": df["individual"].tolist()}


def build(data):
    return MixedModel.from_dataframe(
        data     = data["df"],
        response = "DTF1",
        fixed    = "1",
        random   = Random(
            unit         = "individual",
            right_hand   = "str",
            covariance   = data["K"],
            matrix_index = data["ids"],
        ),
    )


@pytest.fixture(scope="module")
def reml(data):
    return build(data).fit(dtype = DTYPE, verbose = False)


@pytest.fixture(scope="module")
def laplace(data):
    model = build(data)
    model.latent.laplace = True   # forces Laplace on a model without categorical response
    model.Laplace()
    model.marginal()
    model.Newton(terminate = True, location = False)
    return model


def close(a, b):
    a, b = np.asarray(a, dtype = float), np.asarray(b, dtype = float)
    np.testing.assert_allclose(b, a, rtol = TOL, atol = TOL * np.abs(a).max())


def test_converged(reml, laplace):
    assert reml.opti_REML.converged
    assert laplace.opti_REML.converged
    assert laplace.marginal_converged
    assert laplace.newton_converged


def test_loglik(reml, laplace):
    close(reml.neg2loglik, laplace.neg2loglik)
    close(reml.AIC, laplace.AIC)
    assert reml.n_params == laplace.n_params


def test_variances(reml, laplace):
    close(reml.random[0].variance["sigma"], laplace.random[0].variance["sigma"])
    close(reml.residual.variance["sigma"], laplace.residual.variance["sigma"])


def test_fixed(reml, laplace):
    close(reml.estimates["estimate"], laplace.estimates["estimate"])
    close(reml.estimates["SE"], laplace.estimates["SE"])


def test_blup(reml, laplace):
    close(reml.random[0].table["prediction"], laplace.random[0].table["prediction"])
    close(reml.random[0].table["SE"], laplace.random[0].table["SE"])

