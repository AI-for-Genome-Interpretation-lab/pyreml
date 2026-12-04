<h1><a href="https://ai-for-genome-interpretation-lab.github.io/pyreml"><img src="https://raw.githubusercontent.com/ai-for-genome-interpretation-lab/pyreml/main/doc/img/logo/pyreml.png" alt="pyreml" width="250"/></a></h1>

**pyreml** is a general-purpose linear mixed model solver. It fits linear mixed models for a wide range of applications: quantitative genetics, spatial statistics, health sciences, among others.

Models are fitted by direct differentiation of the Restricted Maximum Likelihood (REML), using [**PyTorch**](https://pytorch.org/) for variance parameter estimation. It benefits from PyTorch parallelization and GPU acceleration.

## Installation

Install **pyreml** with `pip`:

```sh
pip install pyreml
```

Or `conda`:

```sh
conda install -c conda-forge pyreml
```

Or build it from source:
```sh
git clone https://github.com/ai-for-genome-interpretation-lab/pyreml.git
pip install ./pyreml
```

## The model

**pyreml** fits the linear mixed model:

$$
\mathbf{y} = \mathbf{X}\mathbf{\beta} + \mathbf{Z}\mathbf{u} + \mathbf{r},
\qquad
\mathbf{u} \sim \mathcal{N}(\mathbf{0}, \mathbf{G}),
\qquad
\mathbf{r} \sim \mathcal{N}(\mathbf{0}, \mathbf{R}),
$$

where $\mathbf{X}$ and $\mathbf{Z}$ are the incidence matrices of the fixed effects $\mathbf{\beta}$ and the random effects $\mathbf{u}$, and $\mathbf{G}$ and $\mathbf{R}$ are the covariances of $\mathbf{u}$ and $\mathbf{r}$.
These two covariances are assembled from the structures declared by the user.

### Variance structures

**pyreml** decomposes each random effect $\mathbf{a}$ (and the residual) with a Kronecker product:

$$
\mathbf{a} \sim \mathcal{N}(\mathbf{0}, \mathbf{G_a}),
\qquad
\mathbf{G_a} = \mathbf{\Sigma_a} \otimes \mathbf{K_a},
$$

where:

- $\mathbf{\Sigma_a}$ is the **left-hand** factor, *i.e.* the covariance *across the components* of the effect,

- $\mathbf{K_a}$ is the **right-hand** factor, *i.e.* the covariance *across its levels*.

The two factors are set independently, through `left_hand` and `right_hand` arguments of the `Random` and `Residual` objects.

The philosophy behind this parameterization is to provide a simple, flexible and unified framework for a large variety of use cases, such as:

- multivariate (multiple response) analysis,
- random regression and random factors,
- heteroscedasticity from a user-defined specification.

### Factor-analytic

Large and dense $\mathbf{\Sigma_a}$ can be approximated by the direct estimation of their principal components, using the Factor-analytic (FA) approach:

$$
\mathbf{\Sigma_a} = \mathbf{Q_a}\mathbf{\Lambda_a}\mathbf{Q_a}^\top
+ \mathbf{\Psi_a},
$$

with:

- $\mathbf{Q_a}$ the principal axes,
- $\mathbf{\Lambda_a}$ the equivalent of eigen-value associated with each axis,
- $\mathbf{\Psi_a}$ the specificity, *i.e.* a diagonal matrix with the remaining variance.

The first goal of the FA model is to reduce the number of parameters to estimate.
On the other hand, the direct inference on the latent factorial structure can also be seen as a data-mining tool:

<div align="center">
  <img src="https://raw.githubusercontent.com/ai-for-genome-interpretation-lab/pyreml/main/doc/img/fa.png" alt="FA" width="800">
</div>

### Categorical responses

Using a Laplace approximation of the restricted likelihood, **pyreml** supports the analysis of binomial and ordinal responses using a probit link function:

$$
\Phi^{-1}(P(y \geq k | \mathbf{X}, \mathbf{Z})) =  \mathbf{X}\beta_L + \mathbf{Z}u_L - \mathbf{1}\tau_{k-1},
$$

with:

- $\Phi^{-1}$ the probit function,
- $k$ an observable category,
- $\beta_L$ and $u_L$ the fixed and random effects on the latent, unobserved scale,
- $\tau_1, \tau_2, \dots, \tau_{K-1}$ a series of thresholds estimated by the model.

This generalized mixed model hence aims at modeling the probability of belonging to one or to another category:

<div align="center">
  <img src="https://raw.githubusercontent.com/ai-for-genome-interpretation-lab/pyreml/main/doc/img/ordinal.png" alt="Ordinal" width="600">
</div>

### Pure prediction

**pyreml** enables prediction of unobserved levels of a structured random effect, for instance genomic prediction, or geospatial predictions:

<div align="center">
  <img src="https://raw.githubusercontent.com/ai-for-genome-interpretation-lab/pyreml/main/doc/img/kriging.png" alt="Kriging" width="400">
</div>

## Illustrative example

As an illustrative example, let's carry out the genetic analysis of the `larix` dataset, using the genetic helpers provided by **pyreml**.
This model provides a heteroscedastic structure to the residuals.

```python
from pprint import pprint
from pyreml import (
    MixedModel,
    Random,
    Residual,
    A_pedigree,
    prepare_pedigree,
    larix as df,
)

df = df[df["year"] == 2000].copy()
ped = prepare_pedigree(df[["ID","SIRE","DAM"]])
K = A_pedigree(ped)

model = MixedModel.from_dataframe(
    data     = df,
    response = "height",
    fixed    = "1 + C(BLOC)",
    random   = Random(
        formula      = "1",
        unit         = "ID",
        right_hand   = "str",
        covariance   = K,
        matrix_index = ped["id"].tolist(),
    ),
    residual = Residual(
        right_hand = "het",
        het_formula = "1 + C(BLOC)",
    ),
    device = "cuda",
)

model.fit()

pprint(model.estimates)
pprint(model.random[0].variance)
pprint(model.residual.variance)
model.random[0].table.head()
```

## Documentation

The documentation is available at [this address](https://ai-for-genome-interpretation-lab.github.io/pyreml).

## Citation

Please cite this package as:

Marchal, A., Trottier, C., Bry, X., Raimondi, D., 2026. pyreml: a general-purpose, GPU-accelerated mixed model solver in Python. bioRxiv preprint. https://doi.org/10.64898/2026.10.20.757556

## Code

The code is available at [this address](https://github.com/ai-for-genome-interpretation-lab/pyreml).

## License

Copyright © 2026 CNRS, University of Montpellier

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see <https://www.gnu.org/licenses/>. 