"""
Freeze the reference for the categorical (binomial / ordinal) test.

Six pure simulations, one per (trait, h2), each fitted by R::ordinal::clmm. The
script stores the data, the simulated truth and the clmm estimates: the test
then fits pyreml (Laplace) on the same data and requires it to be at least as
accurate as clmm against the truth. The comparison is the study itself, frozen
with the package: it must pass once and never regress.

Design, shared by the six scenarios:
    - N_GROUP groups, each observed in k of the N_BLOCK blocks, k drawn
      uniformly in 1..9 and the blocks without replacement, with r repetitions
      per group x block, r drawn uniformly in 1..5. The imbalance makes the
      shrinkage of the predictions matter.
    - liability l = b[block] + u[group] + e, e ~ N(0, 1), u ~ N(0, s2_u) with
      s2_u = h2 / (1 - h2): h2 is the share of the latent variance (block
      excluded) carried by the group effect.
    - block effects spread over +/- 1 latent standard deviation.
    - thresholds placed on the latent standard deviation so that the marginal
      proportions stay stable across h2: 70 / 30 for the binomial (coded 0-1),
      very unbalanced 5 / 10 / 60 / 20 / 5 for the ordinal (coded 1-5).

Truth, in the treatment coding both clmm and pyreml estimate: the reference
block effect b[0] is absorbed by the thresholds, so the target thresholds are
tau - b[0] and the target fixed effects the contrasts b[k] - b[0].

Run from tests/reference/. Writes ../data/categorical.json and
../data/categorical.npz.
"""

# %% load packages
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.packages import importr
from rpy2.robjects.conversion import localconverter

importr("ordinal")

# %% config
SEED = 42

OUT_JSON = "../data/categorical.json"
OUT_NPZ = "../data/categorical.npz"

N_GROUP = 100
N_BLOCK = 10
K_MIN, K_MAX = 1, 9          # blocks observed per group, uniform
R_MIN, R_MAX = 1, 5          # repetitions per group x block, uniform

H2 = [0.15, 0.5, 0.85]
TRAITS = {
    "bino1": {"base": 0, "proportions": [0.1, 0.9]},
    "bino2": {"base": 0, "proportions": [0.30, 0.70]},
    "ordinal":  {"base": 1, "proportions": [0.05, 0.10, 0.60, 0.20, 0.05]},
}

# zero-padded labels: patsy and R sort the levels the same way, so B01 is the
# treatment-coding reference on both sides
block_labels = [f"B{b + 1:02d}" for b in range(N_BLOCK)]
group_labels = [f"G{g:03d}" for g in range(N_GROUP)]


# %% simulate and fit clmm
reference = {
    "config": {
        "seed": SEED,
        "n_group": N_GROUP,
        "n_block": N_BLOCK,
        "k_range": [K_MIN, K_MAX],
        "r_range": [R_MIN, R_MAX],
        "h2": H2,
        "traits": TRAITS,
        "scenarios": [],
    },
    "scenarios": {},
}
arrays = {}

for t, (trait, spec) in enumerate(TRAITS.items()):
    for h, h2 in enumerate(H2):

        name = f"{trait}_h{round(100 * h2):02d}"
        rng = np.random.default_rng(np.random.SeedSequence([SEED, t, h]))

        s2_u = h2 / (1 - h2)
        sd_latent = np.sqrt(1 + s2_u)

        b = np.linspace(-1, 1, N_BLOCK) * sd_latent
        tau = sd_latent * norm.ppf(np.cumsum(spec["proportions"])[:-1])
        u = rng.normal(scale=np.sqrt(s2_u), size=N_GROUP)

        # unbalanced design: group g observed in k_g blocks out of N_BLOCK,
        # each group x block cell repeated r times
        k = rng.integers(K_MIN, K_MAX + 1, size=N_GROUP)
        cells = [
            (g, x)
            for g, k_g in enumerate(k)
            for x in np.sort(rng.choice(N_BLOCK, size=k_g, replace=False))
        ]
        r = rng.integers(R_MIN, R_MAX + 1, size=len(cells))
        group = np.repeat([g for g, _ in cells], r)
        block = np.repeat([x for _, x in cells], r)

        liability = b[block] + u[group] + rng.normal(size=len(group))
        y = np.searchsorted(tau, liability) + spec["base"]

        levels = np.arange(spec["base"], spec["base"] + len(spec["proportions"]))
        assert np.array_equal(np.unique(y), levels), f"{name}: a level is not observed"

        df = pd.DataFrame({
            "group": [group_labels[g] for g in group],
            "block": [block_labels[x] for x in block],
            "y": y,
        })

        # clmm, Laplace (nAGQ = 1), probit link: P(Y <= j) = Phi(theta_j - eta),
        # the same parameterization as pyreml's thresholds
        with localconverter(ro.default_converter + pandas2ri.converter):
            ro.globalenv["df"] = ro.conversion.py2rpy(df)
        ro.r("""
            df$y     <- factor(df$y, ordered = TRUE)
            df$block <- factor(df$block)
            df$group <- factor(df$group)
            fit <- clmm(y ~ block + (1 | group), data = df, link = "probit", nAGQ = 1)
        """)

        clmm_beta = dict(zip(ro.r("names(fit$beta)"), ro.r("as.numeric(fit$beta)")))
        clmm_ranef = dict(zip(ro.r("rownames(ranef(fit)$group)"), ro.r("as.numeric(ranef(fit)$group[, 1])")))

        reference["config"]["scenarios"].append(name)
        reference["scenarios"][name] = {
            "trait": trait,
            "h2": h2,
            "n_obs": int(len(y)),
            "proportions_observed": [float(np.mean(y == lv)) for lv in levels],
            "truth": {
                "sigma_u": float(s2_u),
                "thresholds": (tau - b[0]).tolist(),
                "fixed": {
                    f"C(block)[T.{block_labels[x]}]": float(b[x] - b[0])
                    for x in range(1, N_BLOCK)
                },
                "u": dict(zip(group_labels, u.tolist())),
            },
            "clmm": {
                "sigma_u": float(ro.r("as.numeric(VarCorr(fit)$group)")[0]),
                "thresholds": list(ro.r("as.numeric(fit$alpha)")),
                "fixed": {
                    f"C(block)[T.{key[len('block'):]}]": float(v)
                    for key, v in clmm_beta.items()
                },
                "u": {g: float(v) for g, v in clmm_ranef.items()},
                "logLik": float(ro.r("as.numeric(fit$logLik)")[0]),
                "convergence": int(ro.r("fit$optRes$convergence")[0]),
                "message": str(ro.r("fit$optRes$message")[0]),
                "max_gradient": float(ro.r("max(abs(fit$gradient))")[0]),
            },
        }

        arrays[f"{name}_group"] = df["group"].to_numpy(dtype=str)
        arrays[f"{name}_block"] = df["block"].to_numpy(dtype=str)
        arrays[f"{name}_y"] = y

        print(name, reference["scenarios"][name]["proportions_observed"], reference["scenarios"][name]["clmm"]["message"])


# %% write
with open(OUT_JSON, "w") as f:
    json.dump(reference, f, indent=2)

np.savez(OUT_NPZ, **arrays)
