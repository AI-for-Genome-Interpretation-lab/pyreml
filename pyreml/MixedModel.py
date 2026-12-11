import copy
import types
from typing import Callable, Literal

import numpy as np
from scipy.linalg import block_diag
import pandas as pd
import patsy
import torch
import torch.nn as nn
import math
import time
import warnings

from .Optimizer import OptiMix, MAX_DIGITS
from .GaussianComponents import Random, Residual
from .Variance import Variance
from .Latent import Latent
from ._version import __version__


class MixedModel:

    @classmethod
    def from_dataframe(
        cls,
        data: pd.DataFrame,
        response: str | list[str],
        categorical: None | str | list[str] = None,
        fixed: str = "1",
        random: None | Random | list[Random] = None,
        residual: Residual | None = None,
        SMW: bool | None = None,
        structured_forward: bool | None = None,
        analytic_backward: bool | None = None,
        device: str = "cpu",
        profiling: bool = True,
    ):

        response = [response] if isinstance(response, str) else list(response)
        categorical = [] if categorical is None else ([categorical] if isinstance(categorical, str) else list(categorical))
        if not set(categorical) <= set(response):
            raise ValueError(f"categorical must be a subset of response, got {categorical}")
        residual = Residual() if residual is None else residual
        random = [] if random is None else (random if isinstance(random, list) else [random])

        ## Filter NAs
        missing = [
            c
            for r in random
            for c in ([r.unit] if isinstance(r.unit, str) else list(r.unit))
            if c not in data.columns
        ]
        if missing:
            raise ValueError(f"random grouping variables not found in data: {missing}")
        
        keep = data.index
        for formula in [fixed] + [r.formula for r in random]:
            usable = patsy.dmatrix(
                formula, data=data, NA_action="drop", return_type="dataframe"
            ).index
            keep = keep[keep.isin(usable)]

            any_response = data[response].notna().any(axis=1)
            keep = keep[keep.isin(data.index[any_response])]

        unit_cols = [
            c
            for r in random
            for c in ([r.unit] if isinstance(r.unit, str) else list(r.unit))
        ]
        if unit_cols:
            keep = keep[keep.isin(data.dropna(subset=unit_cols).index)]

        data = data.loc[keep].copy()

        # categorical levels: consecutive integers from 0 or 1, recoded to 1..K
        categorical_base = {}
        for resp in categorical:
            levels = np.sort(data[resp].dropna().unique())
            if len(levels) < 2 or levels[0] not in (0, 1) or not np.array_equal(levels, np.arange(levels[0], levels[0] + len(levels))):
                raise ValueError(f"categorical response {resp} must be coded as consecutive integers starting from 0 or 1, got {levels}")
            categorical_base[resp] = int(levels[0])
            data[resp] = data[resp] + 1 - categorical_base[resp]

        masks = [data[resp].notna().to_numpy() for resp in response]

        y = np.hstack(
            [data.loc[m, resp].to_numpy() for resp, m in zip(response, masks)]
        )
        scale = np.array([float(data[resp].std()) for resp in response], dtype=float)
        scale = np.where(np.isfinite(scale) & (scale > 0.0), scale, 1.0)

        ## Build X
        dm = patsy.dmatrix(fixed, data=data, return_type="dataframe")
        fixed_names = dm.design_info.column_names
        X_base = np.asarray(dm)
        
        empty = np.where(~X_base.any(axis=0))[0]
        keep = [i for i in range(X_base.shape[1]) if i not in set(empty)]
        X_base = X_base[:, keep]
        fixed_names = [fixed_names[i] for i in keep]

        X = block_diag(*[X_base[m] for m in masks])

        # latent design: the thresholds take the role of the intercept, dropped if
        # present. An indicator column whose observations all sit in an extreme
        # category is separated: its effect goes to infinity, where these
        # observations carry no information (P = 1). The column is dropped from
        # the latent design, its observations from the latent likelihood, and
        # its estimate is reported as NaN.
        no_intercept = [i for i, name in enumerate(fixed_names) if name != "Intercept"]
        latent_cols, separated, separated_obs = [], {}, []
        for resp, m in zip(response, masks):
            Xr = X_base[m]
            cols = no_intercept if resp in categorical else list(range(Xr.shape[1]))
            rows = np.zeros(len(Xr), dtype=bool)
            if resp in categorical:
                yr = data.loc[m, resp].to_numpy()
                sep = [
                    j for j in cols
                    if np.isin(Xr[:, j], (0, 1)).all() and Xr[:, j].any()
                    and set(yr[Xr[:, j] == 1]) in ({1}, {yr.max()})
                ]
                for j in sep:
                    rows |= Xr[:, j] == 1
                cols = [j for j in cols if j not in sep]
                if sep:
                    separated[resp] = [fixed_names[j] for j in sep]
                    warnings.warn(
                        f"{resp}: {separated[resp]} only observed in an extreme category (separation): "
                        f"estimated as NaN, their {int(rows.sum())} observations dropped from the latent model."
                    )
                    lost = {1, yr.max()} - set(yr[~rows])
                    if lost:
                        warnings.warn(f"{resp}: category {sorted(int(c) - 1 + categorical_base[resp] for c in lost)} only observed in separated levels: its threshold is NaN.")
            latent_cols.append(cols)
            separated_obs.append(rows)
        X_L = block_diag(*[X_base[m][:, cols] for m, cols in zip(masks, latent_cols)])

        ## build Z and everything random related
        random_blocks = []
        random_blocks_inv = []
        varparams = []

        # per-effect designs feeding the structured decomposition, residual
        # appended last so that Variance can flag it
        designs = []

        q_random = 0
        for r in random:
            # design lays the incidence in factored form on the component; the
            # dense Z is only materialized if the dense branch below reads it
            r.design(data, response, scale=scale, device = device)
            random_blocks.append(r.varmeth())
            random_blocks_inv.append(r.varmeth_inv())
            varparams.extend(r.varparams)
            # M is None for a random effect: from_designs reads (F_base, lev_base)
            designs.append((None, r.c, r.L, r))
            q_random += len(response) * r.c * r.L

        # categorical residuals start at variance 1, covariance 0: the latent convention
        res_scale = np.where(np.isin(response, categorical), 1.0, scale)
        grid_base = residual.design(data, response, scale=res_scale, device = device)
        # response-outer stacking: response r occupies cells [r·L, (r+1)·L)
        grid_res = np.concatenate([
            grid_base[m] + r * residual.L for r, m in enumerate(masks)
        ])
        residual.check_Rtrick(grid_res)
        designs.append((grid_base, residual.c, residual.L, residual))

        variance = Variance.from_designs(designs, masks, device)

        varparams.extend(residual.varparams)

        # The dense incidence is materialized only when some route still reads
        # it. On the fully diagonal structured path Rinv is a per-cell scale,
        # so every Z product — Z'Rinv Z, Z'Rinv r, Z'Rinv X, and diag(Z C⁻¹ Z')
        # — runs through the per-block facing of Variance instead, and Z itself
        # (n×q at the 300k×15k scale) is never formed. Anything else — a
        # non-diagonal residual, a force-off of the SMW / structured layers, or
        # a capacitance matrix not worth solving — keeps the legacy behavior.
        # analytic_backward stays in the gate on purpose: keeping it lets the
        # plain-autograd variants keep a dense-Z reference to cross-validate
        # the factored path against. The facing (ZtM/Zv/ZtWZ/_diag_ZCinvZ) is
        # autograd-safe (index_add_/gathers on graph-carrying weights), so this
        # is a coverage choice, not a hard requirement — drop it once the
        # trade-off is settled on a benchmark.
        skip_Z = (
            bool(random)
            and residual.R_is_diagonal
            and SMW is not False
            and structured_forward is not False
            and analytic_backward is not False
            and q_random < y.shape[0]
        )
        if skip_Z:
            Z = None
        elif designs[:-1]:
            # reading comp.Z is what materializes the dense incidence, and only
            # this (dense-Z) route does
            Z = np.hstack([
                block_diag(*[comp.Z[m] for m in masks])
                for _, _, _, comp in designs[:-1]
            ])
        else:
            Z = None

        X = torch.as_tensor(X, dtype=torch.double, device=device)
        X_L = torch.as_tensor(X_L, dtype=torch.double, device=device)
        Z = torch.as_tensor(Z, dtype=torch.double, device=device) if Z is not None else None
        w_grid = torch.as_tensor(grid_res, dtype=torch.long, device=device)
        y = torch.as_tensor(y, dtype=torch.double, device=device).reshape(-1, 1)

        do_REML = (
            bool(random)
            or len(response) > 1
            or residual.right_hand != "iid"
        )

        def varmeth(self):
            R_tot = residual.varmeth()
            R = R_tot()[self.w_grid][:, self.w_grid]

            if not random_blocks:
                return None, R

            G = torch.block_diag(*[block() for block in random_blocks])
            return G, R

        def varmeth_inv(self):
            Rinv, logdet_R = residual.varmeth_inv()(self.w_grid)

            if not random_blocks_inv:
                return None, Rinv, None, logdet_R

            inv_logdets = [blk() for blk in random_blocks_inv]
            Ginv = torch.block_diag(*[gi for gi, _ in inv_logdets])
            logdet_G = sum(ld for _, ld in inv_logdets)
            return Ginv, Rinv, logdet_G, logdet_R

        mm = cls(
            y=y,
            X=X,
            Z=Z,
            params=[p["tensor"] for p in varparams],
            varmeth = varmeth,
            varmeth_inv = varmeth_inv,
            q=q_random,
            do_REML=do_REML,
            device = device,
            profiling = profiling,
        )
        mm.w_grid = w_grid
        mm.response = response
        mm.fixed_names = fixed_names
        mm.categorical = categorical
        mm.categorical_base = categorical_base
        mm.X_L = X_L
        mm.latent_terms = [(resp, fixed_names[j]) for resp, cols in zip(response, latent_cols) for j in cols]
        mm.separated = separated
        mm.separated_obs = torch.as_tensor(np.concatenate(separated_obs), device=device)
        mm.tau = None
        mm.residual = residual
        mm.random = [rand for rand in random]
        mm.variance = variance
        mm.latent = Latent(mm)

        variance.embed_residual(mm._Z, mm._X, mm.w_grid, residual)

        # SMW resolution, in three layers of increasing authority.
        #
        # 1. optimization rule: what is worth doing given the dimensions and
        #    the residual structure
        # 2. user decision: overrides the heuristic, since only the caller
        #    knows what they are measuring
        # 3. operability rule: the residual embedding either exists or it does
        #    not, and no preference can conjure it

        if not residual.Rtrick:
            mm.SMW = False
        if SMW is None and residual.Rtrick and variance.embed is not None and q_random > 0:
            # optimization rule: the constructor only sees the width and has
            # already applied q < n; this layer additionally requires a diagonal
            # residual and an existing embedding before trusting the dimension
            mm.SMW = q_random < y.shape[0]
        if SMW is not None:
            mm.SMW = SMW
        if variance.embed is None:
            mm.SMW = False

        # solving strategy, resolved once, on the same three layers as SMW: both
        # optimizations need the per-effect decomposition this constructor
        # builds, the caller may then switch either off, and neither can be
        # switched on against a structure that does not support it.
        mm.structured_forward = True
        mm.analytic_backward = True

        if structured_forward is not None:
            mm.structured_forward = structured_forward
        if analytic_backward is not None:
            mm.analytic_backward = analytic_backward
        if not variance.blocks:
            mm.structured_forward = False
            mm.analytic_backward = False

        mm.migrate()

        return mm

    def __init__(
        self,
        y: torch.Tensor,
        X: torch.Tensor,
        params: list[torch.Tensor],
        Z: None | torch.Tensor = None,
        q: None | int = None,
        varmeth: Callable | None = None,
        varmeth_inv: Callable | None = None,
        do_REML: bool = True,
        device = "cpu",
        profiling: bool = True,
    ):
        self.device = device
        # beta profiled out of the REML (GLS at each evaluation) rather than
        # optimized with the variance parameters; False for m2n2 and the tests
        self._profiling = profiling

        if not all(p.is_leaf and p.requires_grad for p in params):
            raise ValueError("params must be a list of torch tensors with requires_grad=True")

        self.y = y
        self.X = X
        self.Z = Z
        self.params = params
        self.n, self.p = X.shape

        # the width of the random incidence. from_dataframe hands it in even
        # when the incidence is factored and Z stays None, rather than letting
        # this constructor repair self.q from the outside after the fact.
        self.q = q if q is not None else (Z.shape[1] if Z is not None else 0)

        if varmeth is None and varmeth_inv is None:
            raise ValueError("At least one of varmeth or varmeth_inv must be provided")
        elif varmeth_inv is None:            # only the direct path is available
            self.SMW = False
        elif varmeth is None:                # only the Woodbury path is available
            self.SMW = True
        elif self.q == 0:                    # nothing to correct: V = R
            self.SMW = False
        else:                                # both paths are available: choose by dimension
            self.SMW = (self.q < self.n)

        self.beta = nn.Parameter(torch.zeros(self.X.shape[1], 1, dtype=torch.double, device = device))

        self.do_REML     = do_REML
        self.varmeth     = types.MethodType(varmeth, self) if varmeth is not None else None
        self.varmeth_inv = types.MethodType(varmeth_inv, self) if varmeth_inv is not None else None
        self.variance    = Variance()
        self.structured_forward = False
        self.analytic_backward  = False

        # no categorical response on the low-level constructor: from_dataframe overrides
        self.categorical = []
        self.latent = Latent(self)

        self.opti_REML = OptiMix(
            params = self.params if self._profiling else [self.beta, *self.params],
            compute_loss = self.REML_loss,
        )
        if self.q > 0:
            self.uhat = nn.Parameter(torch.zeros(self.q, 1, dtype=torch.double, device = device))

        self.migrate()

    def migrate(self, dtype: torch.dtype = torch.double):

        self.dtype = dtype

        if dtype == torch.double:
            self._y, self._X, self._Z = self.y, self.X, self.Z

        else:
            self._y = self.y.to(dtype)
            self._X = self.X.to(dtype)
            self._Z = self.Z.to(dtype) if self.Z is not None else None

        # latent design and Newton state (from_dataframe with categorical responses)
        if getattr(self, "X_L", None) is not None:
            self._X_L = self.X_L.to(dtype)
        if getattr(self, "tau", None) is not None:
            self.tau, self.beta_L, self.uhat_L = (t.to(dtype) for t in (self.tau, self.beta_L, self.uhat_L))

        for rand in getattr(self, "random", []):
            rand.migrate(dtype)

        residual = getattr(self, "residual", None)
        if residual is not None:
            residual.migrate(dtype)

        self.variance.to(dtype)

        # an identity embedding aliases Z and X: the model has just recast them,
        # so the alias is re-pointed rather than the buffers copied
        embed = self.variance.embed
        if embed is not None and embed.is_identity:
            embed.Zg, embed.Xg = self._Z, self._X

    def log(self):
        if not self._log:
            print("(no log)")
            return

        head = self._log[0]
        entries = self._log[1:]

        def fmt(key, v):
            if isinstance(v, bool):
                return str(v)
            if "time" in key and isinstance(v, (int, float)):
                return f"{float(v):.2f}"
            if key.startswith("digits") and isinstance(v, (int, float)):
                return f"{float(v):.2f}"
            if ("logLik" in key or "loss" in key or "absolute" in key) \
                    and isinstance(v, (int, float)):
                return f"{float(v):.10f}"
            if isinstance(v, float):
                return f"{v:.6g}"
            if v is None:
                return ""
            return str(v)

        # only the likelihood scale is aligned: the absolute tolerance must be
        # readable against the -2logLik it is compared to
        def aligned(key):
            return "logLik" in key or "loss" in key or "absolute" in key

        # ---- blocks (title, [(key, value), ...]) ----
        blocks = []

        # platform
        plat = [("device", str(head.get("device", "")))]
        if "gpu" in head:
            plat.append(("gpu", str(head["gpu"])))
        if "threads" in head:
            plat.append(("n threads", str(head["threads"])))
        plat.append(("pyreml", str(head.get("pyreml", ""))))
        plat.append(("torch", str(head.get("torch", ""))))
        if "cuda" in head:
            plat.append(("cuda", str(head["cuda"])))
        blocks.append(("platform", plat))

        # model
        model_keys = ["n obs", "n fixed effects", "n random effects",
                      "n variance parameters"]
        model = [(k, fmt(k, head[k])) for k in model_keys if k in head]
        blocks.append(("model", model))

        solving_keys = ["SMW", "structured forward", "analytical backward"]
        solving = [(k, fmt(k, head[k])) for k in solving_keys if k in head]
        blocks.append(("solving", solving))

        # steps
        for e in entries:
            step = e.get("step", "")
            dtype = e.get("dtype", "")
            title = f"{step} - {dtype}" if dtype else step
            kv = [(k, fmt(k, v)) for k, v in e.items()
                  if k not in ("step", "dtype")]
            blocks.append((title, kv))

        # ---- widths ----
        w_k = max(len(k) for _, kv in blocks for k, _ in kv)

        # integer-part width of the likelihood scale
        w_int = max(
            (len(v.split(".")[0]) for _, kv in blocks for k, v in kv if aligned(k)),
            default=0,
        )

        rule = "-" * 60

        # ---- timestamp ----
        t0 = head.get("t0")
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)) if t0 else ""
        print(stamp)

        print(rule)
        for title, kv in blocks:
            print("  " + title)
            for k, v in kv:
                if aligned(k):
                    v = v.rjust(w_int + len(v) - len(v.split(".")[0]))
                print("    " + k.ljust(w_k) + "  " + v)
            print(rule)

    def fit(
        self,
        dtype: Literal["mixed", "float", "double"] = "mixed",
        laplace: bool = True,
        verbose = True,
    ):

        if not self.do_REML and getattr(self, "residual", None) is None:
            raise ValueError(
                "do_REML=False requires a residual component (from_dataframe); "
                "the low-level constructor only supports REML."
            )

        t0 = time.time()
        info = {
            "device": self.device,
            "t0": t0,
            "n obs": self.n,
            "n fixed effects": self.p,
            "n random effects": self.q,
            "SMW": self.SMW,
            "structured forward": self.structured_forward,
            "analytical backward": self.analytic_backward,
            "pyreml": __version__,
            "torch": torch.__version__,
        }
        if self.device == "cpu":
            info["threads"] = torch.get_num_threads()
        elif self.device.startswith("cuda"):
            info["cuda"] = torch.version.cuda
            info["gpu"] = torch.cuda.get_device_name(self.device)

        _log = []

        if dtype == "mixed" and not self.do_REML:
            dtype = "double"

        if dtype != "mixed":
            if dtype in ["double", "float64", torch.double]:
                dtype = "double"
                self.migrate(torch.double)
            elif dtype in ["float", "float32", torch.float]:
                dtype = "float"
                self.migrate(torch.float32)
            else:
                raise ValueError(f'Allowed types are "mixed" (default), "double" and "float".')

        # categorical responses: Laplace substitutes REML and Newton substitutes
        # HMME, or DL follows HMME; the dtype strategy is unchanged
        self.latent.laplace = laplace
        use_laplace = bool(self.categorical) and laplace
        estimate = self.Laplace if use_laplace else self.REML

        def predict():
            if use_laplace:
                self.marginal()
                self.Newton(terminate = True, location = False)
                return {"convergence": self.marginal_converged and self.newton_converged, "Laplace loss": self.neg2loglik}
            self.HMME()
            if self.categorical:
                self.DL()
                return {"convergence": self.newton_converged, "REML loss": self.neg2loglik}
            return {"REML loss": self.neg2loglik}

        def estimate_log():
            return {
                "convergence": self.opti_REML.converged,
                f"{estimate.__name__} -2logLik": self.opti_REML.loss[-1],
                "absolute tolerance": self.opti_REML.absolute_tolerance,
                "degenerate": self.opti_REML.degenerate,
                "digits tolerance total": self.opti_REML.digits_tolerance_total,
                "digits machine": self.opti_REML.digits_machine,
                "digits cancellation": self.opti_REML.digits_cancellation,
                "digits roundoff": self.opti_REML.digits_roundoff,
                "digits conditionning": self.opti_REML.digits_conditionning,
                "n steps total": len(self.opti_REML.loss),
                "n steps adam": self.opti_REML.adam_total,
            }

        predict_name = "marginal + Newton" if use_laplace else ("HMME + DL" if self.categorical else "HMME")

        if self.do_REML:

            if dtype == "mixed":
            
                self.migrate(torch.float)
                self.OLS(terminate = False)
                t1 = time.time()
                _log.append({
                    "step": "OLS",
                    "dtype": "float",
                    "time": t1 - t0,
                })

                estimate()
                t2 = time.time()
                _log.append({
                    "step": estimate.__name__,
                    "dtype": "float",
                    "time": t2 - t1,
                    **estimate_log(),
                })

                self.migrate(torch.double)
                estimate()
                t3 = time.time()
                _log.append({
                    "step": estimate.__name__,
                    "dtype": "double",
                    "time": t3 - t2,
                    **estimate_log(),
                })
                
                out = predict()
                _log.append({
                    "step": predict_name,
                    "dtype": "double",
                    "time": time.time() - t3,
                    **out,
                })

            else :
                
                self.OLS(terminate = False)
                t1 = time.time()
                _log.append({
                    "step": "OLS",
                    "dtype": dtype,
                    "time": t1 - t0,
                })

                estimate()
                t2 = time.time()
                _log.append({
                    "step": estimate.__name__,
                    "dtype": dtype,
                    "time": t2 - t1,
                    **estimate_log(),
                })
                
                out = predict()
                _log.append({
                    "step": predict_name,
                    "dtype": dtype,
                    "time": time.time() - t2,
                    **out,
                })

        elif use_laplace:
            self.marginal()
            self.Newton(terminate = True, location = False)
            _log.append({
                "step": "marginal + Newton",
                "dtype": dtype,
                "time": time.time() - t0,
                "convergence": self.marginal_converged and self.newton_converged,
                "Laplace loss": self.neg2loglik,
            })

        else:
            self.OLS(terminate = True)
            out = {"ML loss": self.neg2loglik}
            if self.categorical:
                self.DL()
                out["convergence"] = self.newton_converged
            _log.append({
                "step": "OLS + DL" if self.categorical else "OLS",
                "dtype": dtype,
                "time": time.time() - t0,
                **out,
            })

        info["n variance parameters"] = getattr(self, "df_var", None)
        self._log = [info] + _log

        if verbose :
            self.log()

        return self

    def OLS(
        self,
        terminate: bool = False,
    ):
        """
        Estimate fixed effects with ordinary least squares, beta = (X'X)^-1 X'y
        """
        with torch.no_grad():

            XtX = self._X.T @ self._X
            Xty = self._X.T @ self._y

            b = torch.linalg.solve(XtX, Xty)

            resid = self._y - self._X @ b
            sigma2 = (resid.T @ resid).squeeze() / (self.n - self.p)
            EEV = sigma2 * torch.linalg.inv(XtX)

        self.beta.data.copy_(b)

        if terminate:
            sd = self.residual.scale_d()
            if sd is None:
                log_s0 = torch.log(sigma2)
            else:
                log_s0 = torch.log(sigma2) - 2.0 * torch.log(sd.reshape(()))
            
            self.residual.log_S.data.copy_(log_s0)
            self.residual.format_variance()

            self.EEV = EEV
            self.format_fixed()

            beta = self.beta.to(self.dtype)
            residuals = (self._y - self._X @ beta).flatten()
            self.residual.format_residuals(residuals, self.w_grid)

            self.compute_AIC(REML = False)
    
    def ML_loss(self):

        if self.residual.log_S.numel() != 1:
            raise ValueError(
                f"ML_loss expects a scalar residual variance (iid OLS path), "
                f"got {self.residual.log_S.numel()} elements."
            )
        
        s2  = self.residual.build_S().reshape(())
        s2_ML = s2 * (self.n - self.p) / self.n
        const = self.n * math.log(2*math.pi)
        logdet_V = self.n * torch.log(s2_ML)
        quad = self.n
        return logdet_V + quad + const
    
    def REML(
        self,
        n_epoch: int = 10_000,
        criterion: float = None,
    ):
        """
        Restricted maximum likelihood estimation of the variance components, beta
        profiled out (or optimized with them, _profiling False)
        - n_epoch: the number of epochs
        - criterion: debug only. Overrides the adaptive tolerance with a fixed
          absolute threshold on |delta -2logL|. Leave it to None in production.
        """

        self.opti_REML.set_loss(self.REML_loss)
        self.opti_REML.run(
            n_epoch=n_epoch,
            criterion = criterion,
        )

        for rand in getattr(self, "random", []):
            rand.format_variance()

        residual = getattr(self, "residual", None)
        if residual is not None:
            residual.format_variance()

    def REML_loss(self, return_everything = False):
        """
        -2 log L_REML = logdet V + r'V-inverse r + logdet(X'V-inverse X) + const.

        The closed-form gradient reads the per-effect decomposition, which only
        from_dataframe builds, and on the SMW path it also needs the residual
        embedding: without either, the autograd graph is the only route. When it
        does apply, the forward runs under no_grad and the returned loss is a
        fresh leaf, so that Optimizer's loss.backward() stays valid while the
        parameter gradients come from the ghost loss instead.
        """
        beta = (self.beta.detach() if self._profiling else self.beta).to(self.dtype)
        r = self._y - self._X @ beta
        const = (self.n - self.p) * math.log(2 * math.pi)

        # dense fallback, evaluated by the Variance only when the structured
        # forward is off or unavailable (low-level constructor)
        def dense_V():
            G, R = self.varmeth()
            if self._Z is None and self.variance.random_blocks:
                raise RuntimeError(
                    "the dense forward needs the incidence, which the factored "
                    "path did not materialize. Rebuild the model with "
                    "structured_forward=False (or SMW=False) at construction "
                    "rather than toggling it after the model was built."
                )
            return R if self._Z is None else self._Z @ G @ self._Z.T + R

        def factor():
            if self.SMW:
                if not self.structured_forward and self._Z is None and self.variance.random_blocks:
                    raise RuntimeError(
                        "the dense SMW forward needs the incidence, which the "
                        "factored path did not materialize. Rebuild the model "
                        "with structured_forward=False (or SMW=False) at "
                        "construction rather than toggling it after the model "
                        "was built."
                    )
                solve = self.variance.capacitance(
                    self._X, self._Z, r, getattr(self, "residual", None),
                    self.varmeth_inv, self.structured_forward,
                )
            else:
                solve = self.variance.direct_solve(
                    self._X, r, dense_V, self.structured_forward,
                )
            if self._profiling:
                self.beta.data += solve.profile().to(self.beta.dtype)
            return solve

        if self.analytic_backward:
            with torch.no_grad():
                solve = factor()
                loss = (solve.logdet_V + solve.quad + solve.k_reml + const).detach()

            # closed-form gradient, injected through a ghost loss: solve.grains()
            # returns tr(A dV/dtheta) already contracted into (tensor, grain)
            # pairs, the tensor carrying the parameter graph and the grain being
            # a constant. beta is the only parameter outside that mechanism,
            # and has no gradient when profiled out.
            if torch.is_grad_enabled():
                ghost = torch.zeros((), dtype=self.dtype, device=self.device)
                for tensor, grain in solve.grains():
                    ghost = ghost + (grain * tensor).sum()
                ghost.backward()
                if not self._profiling:
                    self.beta.grad = solve.beta_grain().to(self.beta.dtype)

            loss = loss.requires_grad_(True)
        else:
            solve = factor()
            loss = solve.logdet_V + solve.quad + solve.k_reml + const

        if not return_everything:
            return loss
        return loss, solve.logdet_V, solve.quad, solve.k_reml, const, solve.L

    def HMME(self):
        """
        Henderson's mixed model equations: BLUE of beta, BLUP of u, and the
        associated prediction error variances (PEV). LH is factored once; its
        inverse gives Var(beta_hat) (top-left block) and the PEV of u_hat
        (bottom-right block). If Random/Residual objects are attached (high-level
        build), each effect's slice is dispatched to them; otherwise (low-level
        constructor) the raw results are stored flat on the model.
        """

        with torch.no_grad():
            embed = self.variance.embed
            rblk = self.variance.random_blocks
            has_z = self._Z is not None or bool(rblk)

            if embed is not None:
                # structured path: Rinv acts by contraction on the lifted grid
                # and is never formed. Operands are lifted, contracted, and the
                # cross-products read back through the zero padding.
                resid = self.residual

                if resid.R_is_diagonal:
                    # fully diagonal residual: Rinv is a per-cell scale, so all
                    # products run through the factored incidence facing and the
                    # dense Z is never needed.
                    Sinv, _ = resid.build_Sinv()
                    kd, _ = resid.build_Kinv_diag()
                    w = (Sinv[embed.r_i, embed.r_i] * kd[embed.l_i])[:, None]

                    RiX = w * self._X
                    Riy = w * self._y
                    XtRiX = self._X.T @ RiX
                    XtRiy = self._X.T @ Riy

                    if has_z:
                        # Rinv = diag(w) is symmetric, so X'Rinv Z = (Z'Rinv X)'
                        XtRiZ = self.variance.ZtM(RiX).T
                        ZtRiZ = self.variance.ZtWZ(w.reshape(-1))
                        ZtRiy = self.variance.ZtM(Riy)
                        inv_logdets = [b.comp.varmeth_inv()()
                                       for b in rblk]
                        Ginv = torch.block_diag(*[gi for gi, _ in inv_logdets])

                else:
                    apply, _ = self.variance.Rinv_apply(resid)

                    RiX = apply(embed.Xg)
                    Riy = apply(self.variance.lift(self._y))
                    XtRiX = embed.Xg.T @ RiX
                    XtRiy = embed.Xg.T @ Riy

                    if self._Z is not None:
                        RiZ = apply(embed.Zg)
                        XtRiZ = embed.Xg.T @ RiZ
                        ZtRiZ = embed.Zg.T @ RiZ
                        ZtRiy = embed.Zg.T @ Riy
                        inv_logdets = [b.comp.varmeth_inv()()
                                       for b in rblk]
                        Ginv = torch.block_diag(*[gi for gi, _ in inv_logdets])

            else:
                if callable(self.varmeth_inv):
                    Ginv, Rinv, _, _ = self.varmeth_inv()
                else:
                    G, R = self.varmeth()
                    Ginv = None if G is None else torch.linalg.inv(G)
                    Rinv = torch.linalg.inv(R)

                XtRiX = self._X.T @ Rinv @ self._X
                XtRiy = self._X.T @ Rinv @ self._y

                if self._Z is not None:
                    XtRiZ = self._X.T @ Rinv @ self._Z
                    ZtRiZ = self._Z.T @ Rinv @ self._Z
                    ZtRiy = self._Z.T @ Rinv @ self._y

            if has_z:
                LH = torch.cat([
                        torch.cat([XtRiX, XtRiZ], dim=1),
                        torch.cat([XtRiZ.T, ZtRiZ + Ginv], dim=1),
                    ],
                    dim=0,
                )
                RH = torch.cat([XtRiy, ZtRiy], dim=0)
            else:
                LH = XtRiX
                RH = XtRiy
            
            # Factor LH once (symmetric PD): reuse for the solve and the inverse.
            LH = 0.5 * (LH + LH.T)
            Lchol = torch.linalg.cholesky(LH)
                
            sol = torch.cholesky_solve(RH, Lchol)
            C = torch.cholesky_inverse(Lchol)          # C = LH^{-1}
            
            p = self.p
            self.beta.data.copy_(sol[:p])
            self.EEV = C[:p, :p].clone()
            PEV = C[p:, p:].clone()          # (q, q), empty (0, 0) without random vector

            if has_z:
                self.uhat.data.copy_(sol[p:])

            # Fixed effects: labelled table if high-level, raw beta + EEV otherwise.
            self.format_fixed()

            beta = self.beta.to(self.dtype)

            if not has_z:
                y_hat = self._X @ beta
            elif self._Z is not None:
                uhat = self.uhat.to(self.dtype)
                y_hat = self._X @ beta + self._Z @ uhat
            else:
                uhat = self.uhat.to(self.dtype)
                y_hat = self._X @ beta + self.variance.Zv(uhat)

            residuals = (self._y - y_hat).flatten()

            random = getattr(self, "random", None)
            residual = getattr(self, "residual", None)

            if random is not None:
                offset = 0
                for rand in random:
                    size = rand.k * rand.c * rand.L
                    idx = slice(offset, offset + size)
                    rand.format_pred(self.uhat[idx], PEV[idx, idx])
                    offset += size
            else:
                self.PEV = PEV
                
            if residual is not None:
                residual.format_residuals(residuals, self.w_grid)
            else:
                self.residuals = residuals

            self.compute_AIC(REML = True)

    def penalized(self, beta, uhat, tau, random):
        """
        -2 l_P at (beta_L, u_L, tau), with the Newton system LH delta = RH on
        (beta_L, u_L, tau), or (beta_L, tau) when random is False. Also returns
        logdet R_L, logdet G_L and eta. Differentiable in the variance parameters.
        """
        ic, lo, up, has_lo, has_up = self._threshold_index
        n, p, kappa = self.n, self.X_L.shape[1], len(tau)
        dt, dev = self._y.dtype, self.device

        eta = self._X_L @ beta
        if random:
            Z = self._Z if self._Z is not None else self.variance.Zv(torch.eye(self.q, dtype=dt, device=dev))
            eta = eta + Z @ uhat

        # With only categorical observations, R_L is the identity and e is zero.
        # Keep the existing residual graph for calls with no random effects.
        diagonal_latent = all(name in self.categorical for name in self.response)
        if diagonal_latent:
            logdet_R = gaussian_quad = eta.new_zeros(())
            if torch.is_grad_enabled():
                # Keep the explicit zero gradients of the masked residual parameters.
                for param in self.residual.varparams:
                    logdet_R = logdet_R + param["tensor"].reshape(-1)[:0].sum(dtype=dt)
            Rie = torch.zeros_like(eta)
        else:
            L_R = torch.linalg.cholesky(self.latent.residual)
            Rinv = torch.cholesky_inverse(L_R)
            logdet_R = 2.0 * torch.sum(torch.log(torch.diagonal(L_R)))
            e = (self._y - eta).index_fill(0, self._categorical_rows, 0.0)
            Rie = Rinv @ e
            gaussian_quad = torch.sum(e * Rie)

        # categorical observations: P = Phi(a) - Phi(b), a = eta - tau_{k-1}, b = eta - tau_k
        inf = torch.tensor(torch.inf, dtype=dt, device=dev)
        a = torch.where(has_lo, eta[ic, 0] - tau[lo], inf)
        b = torch.where(has_up, eta[ic, 0] - tau[up], -inf)
        P = torch.where(
            b > 0,
            torch.special.ndtr(-b) - torch.special.ndtr(-a),
            torch.special.ndtr(a) - torch.special.ndtr(b),
        ).clamp_min(torch.finfo(dt).tiny)   # far in the tails, P underflows to 0
        phi_a = torch.exp(-0.5 * a ** 2) / math.sqrt(2 * math.pi)
        phi_b = torch.exp(-0.5 * b ** 2) / math.sqrt(2 * math.pi)
        a_phi_a = torch.where(has_lo, a * phi_a, 0.0)
        b_phi_b = torch.where(has_up, b * phi_b, 0.0)

        d_eta = (phi_a - phi_b) / P                    # dlogP / deta
        d_lo = -phi_a / P                              # dlogP / dtau_{k-1}
        d_up = phi_b / P                               # dlogP / dtau_k
        N_c = ((a_phi_a - b_phi_b) / P + d_eta ** 2).clamp_min(0.0)   # >= 0 in theory, rounding aside
        B_lo = -a_phi_a / P + d_eta * d_lo
        B_up = b_phi_b / P + d_eta * d_up

        v = Rie.index_add(0, ic, d_eta[:, None])
        if diagonal_latent:
            N = eta.new_zeros(n).index_copy(0, ic, N_c).masked_fill(self.separated_obs, 0.0)
        else:
            N = Rinv.index_put((ic, ic), N_c)
            sep = torch.where(self.separated_obs)[0]
            N = N.index_put((sep, sep), torch.zeros(len(sep), dtype=dt, device=dev))
        B = (torch.zeros(n, kappa, dtype=dt, device=dev)
             .index_put((ic, lo), B_lo, accumulate=True)
             .index_put((ic, up), B_up, accumulate=True))
        T = (torch.zeros(kappa, kappa, dtype=dt, device=dev)
             .index_put((lo, lo), a_phi_a / P + d_lo ** 2, accumulate=True)
             .index_put((up, up), -b_phi_b / P + d_up ** 2, accumulate=True)
             .index_put((lo, up), d_lo * d_up, accumulate=True)
             .index_put((up, lo), d_lo * d_up, accumulate=True))
        g = (torch.zeros(kappa, dtype=dt, device=dev)
             .index_add(0, lo, d_lo)
             .index_add(0, up, d_up))

        f = -2.0 * torch.sum(torch.log(P)) + gaussian_quad
        W = torch.cat([self._X_L, Z], dim=1) if random else self._X_L
        WtNW = W.T @ (N[:, None] * W) if diagonal_latent else (W.T @ N) @ W
        Wtv = W.T @ v

        if random:
            inv_logdets = [rand.varmeth_inv()() for rand in self.latent.random]
            Ginv = torch.block_diag(*[gi for gi, _ in inv_logdets])
            logdet_G = sum(ld for _, ld in inv_logdets)
            Giu = Ginv @ uhat
            f = f + torch.sum(uhat * Giu)
            WtNW = WtNW + torch.block_diag(torch.zeros(p, p, dtype=dt, device=dev), Ginv)
            Wtv = Wtv - torch.cat([torch.zeros(p, 1, dtype=dt, device=dev), Giu])
        else:
            logdet_G = 0.0

        WtB = W.T @ B
        LH = torch.cat([
            torch.cat([WtNW, WtB], dim=1),
            torch.cat([WtB.T, T], dim=1),
        ], dim=0)
        RH = torch.cat([Wtv, g[:, None]], dim=0)

        return f, LH, RH, logdet_R, logdet_G, eta

    def resolution(self, L):
        """
        Digits of -2 l_P that survive the numerical evaluation, from the Cholesky
        factor L of the Newton system: the REML digit budget (machine, roundoff,
        conditioning), without the absolute ceiling.
        """
        dt = L.dtype
        diag = torch.diagonal(L).abs()
        return min(
            -math.log10(torch.finfo(dt).eps)
            - math.log10(math.sqrt(L.shape[0]))
            - 2.0 * math.log10(float(diag.max() / diag.min().clamp_min(torch.finfo(dt).tiny))),
            MAX_DIGITS,
        )

    def Newton(self, random: bool = True, n_iter: int = 100, terminate: bool = False, location: bool = True):
        """
        Penalized mode of (beta_L, u_L, tau) at fixed G_L, R_L, with step-halving.
        random=False: fixed-only (OLS counterpart, init + DL preliminary step).
        location=False: u_L only, at fixed (beta_L, tau) (see marginal).
        Stores self.beta_L, self.uhat_L, self.tau, self.neg2logP.
        terminate=True: EEV / PEV from the generalized MME, latent tables, AIC.
        """
        random = random and self.q > 0
        location = location or not random
        p, q = self.X_L.shape[1], (self.q if random else 0)
        dt, dev = self._y.dtype, self.device

        with torch.no_grad():

            if self.tau is None:
                # thresholds from the marginal frequencies: tau_k = Phi^-1(P(y <= k))
                cat = self.latent.categorical_obs
                ic = torch.where(cat & ~self.separated_obs)[0]
                self._categorical_rows = torch.where(cat)[0]
                resp_all = self.w_grid // self.residual.L
                resp = resp_all[ic]
                k = self._y[ic, 0].long()
                offset = torch.zeros_like(k)
                K = torch.zeros_like(k)
                taus = []
                self._n_thresholds = []
                self._threshold_slots = []
                for name in self.categorical:
                    r = self.response.index(name)
                    obs = resp == r
                    # the separated observations may take an extreme category
                    # away: its threshold is then not estimated, and the levels
                    # left are shifted to start at 1
                    K_full = int(self._y[resp_all == r, 0].max())
                    lo, hi = int(k[obs].min()), int(k[obs].max())
                    k[obs] = k[obs] - lo + 1
                    K_r = hi - lo + 1
                    self._threshold_slots.append((K_full - 1, list(range(lo - 1, hi - 1))))
                    offset[obs] = sum(self._n_thresholds)
                    K[obs] = K_r
                    counts = torch.bincount(k[obs], minlength=K_r + 1)[1:].to(dt)
                    taus.append(torch.special.ndtri(counts.cumsum(0)[:-1] / counts.sum()))
                    self._n_thresholds.append(K_r - 1)
                kappa = sum(self._n_thresholds)
                self._threshold_index = (
                    ic,
                    (offset + k - 2).clamp(min=0),          # tau_{k-1}, absent when k = 1
                    (offset + k - 1).clamp(max=kappa - 1),  # tau_k, absent when k = K
                    k > 1,
                    k < K,
                )
                self.tau = torch.cat([torch.zeros(0, dtype=dt, device=dev), *taus])   # empty without categorical response
                self.beta_L = torch.zeros(p, 1, dtype=dt, device=dev)
                self.uhat_L = torch.zeros(self.q, 1, dtype=dt, device=dev)

            f, LH, RH, _, _, eta = self.penalized(self.beta_L, self.uhat_L, self.tau, random)

            # stop once -2l_P no longer moves beyond its numerical resolution (the
            # REML digit budget, without the absolute ceiling), then take one last
            # full step: -2l_P is stationary at the mode, so its resolution only
            # pins the mode to sqrt(eps), and the quadratic step brings it to eps
            self.newton_converged = False
            for _ in range(n_iter):
                if location:
                    L = torch.linalg.cholesky(0.5 * (LH + LH.T))
                    delta = torch.cholesky_solve(RH, L)
                else:
                    H = LH[p:p + q, p:p + q]
                    L = torch.linalg.cholesky(0.5 * (H + H.T))
                    delta = torch.zeros_like(RH)
                    delta[p:p + q] = torch.cholesky_solve(RH[p:p + q], L)
                polish = self.newton_converged
                for _ in range(30):
                    beta = self.beta_L + delta[:p]
                    uhat = self.uhat_L + delta[p:p + q] if random else self.uhat_L
                    tau = self.tau + delta[p + q:, 0]
                    new = self.penalized(beta, uhat, tau, random)
                    if polish or new[0] <= f:
                        break
                    delta = delta / 2
                else:
                    self.newton_converged = True   # no step decreases -2l_P: numerical optimum
                    break

                converged = f - new[0] <= abs(new[0]) * 10.0 ** -self.resolution(L)

                self.beta_L, self.uhat_L, self.tau = beta, uhat, tau
                f, LH, RH, _, _, eta = new
                if polish:
                    break
                self.newton_converged = bool(converged)

            self.neg2logP = float(f)

            if not terminate:
                return

            C = torch.cholesky_inverse(torch.linalg.cholesky(0.5 * (LH + LH.T)))
            self.C_L = C
            se = torch.sqrt(torch.diagonal(C))

            fitted = dict(zip(self.latent_terms, zip(self.beta_L.flatten().tolist(), se[:p].tolist())))
            estimates = pd.DataFrame(
                [
                    (resp, term, *fitted.get((resp, term), (np.nan, np.nan)))   # NaN: separated
                    for resp in self.response
                    for term in self.fixed_names
                    if not (resp in self.categorical and term == "Intercept")
                ],
                columns = ["response", "term", "estimate", "SE"],
            )
            estimates["t"] = estimates["estimate"] / estimates["SE"]

            if self.latent.passthrough:
                self.estimates = estimates
                # padded with NaN for the separated terms, aligned with estimates
                idx = torch.as_tensor(
                    [i for i, key in enumerate(zip(estimates["response"], estimates["term"])) if key in fitted],
                    dtype=torch.long, device=dev,
                )
                self.EEV = torch.full((len(estimates), len(estimates)), torch.nan, dtype=dt, device=dev)
                self.EEV[idx[:, None], idx] = C[:p, :p]
                residuals = (self._y - eta).flatten().masked_fill(self.latent.categorical_obs, torch.nan)
                self.residual.format_residuals(residuals, self.w_grid)
            else:
                self.latent._estimates = estimates

            offset = p
            for rand in (self.latent.random if random else []):
                size = rand.k * rand.c * rand.L
                idx = slice(offset, offset + size)
                rand.format_pred(self.uhat_L[offset - p: offset - p + size], C[idx, idx].clone())
                offset += size

            self.format_thresholds()

            if self.latent.laplace:
                # the restricted likelihood sits at the joint mode, which
                # Laplace_loss restores: the reported solution is kept aside
                solution = (self.beta_L, self.uhat_L, self.tau)
                self.neg2loglik = float(self.Laplace_loss())
                self.beta_L, self.uhat_L, self.tau = solution
                self.AIC_meth = "Laplace"
                self.df_beta = p + len(self.tau)
                # the residual counts on the Gaussian responses only: the categorical ones are fixed
                def n_left(d):
                    match self.residual.left_hand:
                        case "iid":
                            return 1
                        case "diag":
                            return d
                        case "full":
                            return d * (d + 1) // 2
                        case "fa":
                            q = self.residual.n_axes
                            return d * q + d - q * (q - 1) // 2
                d_G = len(self.response) - len(self.categorical)
                df_res = 0 if d_G == 0 else self.residual.n_params - n_left(self.residual.d) + n_left(d_G)
                self.df_var = sum(c.n_params for c in self.random) + df_res
                self.n_params = self.df_beta + self.df_var
                self.AIC = self.neg2loglik + 2 * self.n_params

    def marginal(self, n_iter: int = 100):
        """
        (beta_L, tau) maximizing the Laplace marginal likelihood at fixed
        variances, p_v = l_P - 1/2 logdet H_uu with u_L at its conditional mode
        (Lee & Nelder): the joint mode of l_P alone attenuates the location
        parameters of categorical responses. Newton steps on (beta_L, tau) with
        the exact gradient of p_v and the Schur complement of the Newton system,
        step-halving on -2 p_v, stopped at its numerical resolution plus one last
        step. Identical to the joint mode for Gaussian responses.
        """
        if not self.q:
            self.Newton()
            self.marginal_converged = self.newton_converged
            return

        p, q = self.X_L.shape[1], self.q
        rows = torch.cat([torch.arange(p), torch.arange(p + q, p + q + len(self.tau))]).to(self.device)

        def evaluate(beta, tau):
            """-2 p_v at (beta, tau), its ascent direction and the Schur complement."""
            self.beta_L, self.tau = beta, tau
            self.Newton(location = False)

            # u through one differentiable Newton step: the derivative of the
            # conditional mode in (beta, tau) (implicit function theorem)
            b = beta.clone().requires_grad_(True)
            t = tau.clone().requires_grad_(True)
            with torch.enable_grad():
                _, LH, RH, _, _, _ = self.penalized(b, self.uhat_L, t, True)
                uhat = self.uhat_L + torch.linalg.solve(LH[p:p + q, p:p + q], RH[p:p + q])
                f, LH, RH, _, _, _ = self.penalized(b, uhat, t, True)
                L = torch.linalg.cholesky(0.5 * (LH[p:p + q, p:p + q] + LH[p:p + q, p:p + q].T))
                logdet = 2.0 * torch.sum(torch.log(torch.diagonal(L)))
                g_b, g_t = torch.autograd.grad(logdet, (b, t), allow_unused = True)
            g_b = torch.zeros_like(beta) if g_b is None else g_b   # no latent fixed effect left
            g_t = torch.zeros_like(tau) if g_t is None else g_t

            LH, RH, L = LH.detach(), RH.detach(), L.detach()
            B = LH[rows][:, p:p + q]
            S = LH[rows][:, rows] - B @ torch.cholesky_solve(B.T, L)
            ascent = RH[rows] - 0.5 * torch.cat([g_b, g_t[:, None]])
            return float(f + logdet), S, ascent

        with torch.no_grad():
            obj, S, ascent = evaluate(self.beta_L, self.tau)

            self.marginal_converged = False
            for _ in range(n_iter):
                L = torch.linalg.cholesky(0.5 * (S + S.T))
                delta = torch.cholesky_solve(ascent, L)
                polish = self.marginal_converged
                start = (self.beta_L, self.uhat_L, self.tau)
                for _ in range(30):
                    new = evaluate(start[0] + delta[:p], start[2] + delta[p:, 0])
                    if polish or new[0] <= obj:
                        break
                    self.uhat_L = start[1]
                    delta = delta / 2
                else:
                    self.beta_L, self.uhat_L, self.tau = start
                    self.marginal_converged = True   # no step decreases -2 p_v: numerical optimum
                    break

                converged = obj - new[0] <= abs(new[0]) * 10.0 ** -self.resolution(L)
                obj, S, ascent = new
                if polish:
                    break
                self.marginal_converged = bool(converged)

    def Laplace(self, n_epoch: int = 10_000, criterion: float = None):
        """
        Laplace approximation of the restricted likelihood, substituting REML():
        the variance parameters are driven by opti_REML on Laplace_loss.
        """
        self.opti_REML.set_loss(self.Laplace_loss)   # beta is unused by Laplace_loss, and stays put
        self.opti_REML.run(
            n_epoch = n_epoch,
            criterion = criterion,
        )
        # the Laplace loss is only meaningful at a converged Newton mode
        self.opti_REML.converged = self.opti_REML.converged and self.newton_converged

        for rand in self.random:
            rand.format_variance()
        self.residual.format_variance()

    def Laplace_loss(self, return_everything: bool = False):
        """
        -2 l_REML ~ -2 l_P + logdet R_L + logdet G_L + logdet C + const, at the
        Newton mode (warm start). The gradient follows the mode through one
        differentiable Newton step, since N, B, T in logdet C depend on it.
        """
        random = self.q > 0
        self.Newton(random = random)

        # mode + one Newton step taken in the graph: its value is the mode (RH = 0
        # there), its derivative is dmode/dtheta = LH^-1 dRH/dtheta (implicit
        # function theorem), so that the gradient also follows the mode
        p, q = self.X_L.shape[1], (self.q if random else 0)
        _, LH, RH, _, _, _ = self.penalized(self.beta_L, self.uhat_L, self.tau, random)
        delta = torch.linalg.solve(LH, RH)
        beta = self.beta_L + delta[:p]
        uhat = self.uhat_L + delta[p:p + q] if random else self.uhat_L
        tau = self.tau + delta[p + q:, 0]

        f, LH, _, logdet_R, logdet_G, _ = self.penalized(beta, uhat, tau, random)
        L = torch.linalg.cholesky(0.5 * (LH + LH.T))
        logdet_C = 2.0 * torch.sum(torch.log(torch.diagonal(L)))

        n_G = int((~self.latent.categorical_obs).sum())
        const = (n_G - self.X_L.shape[1] - len(self.tau)) * math.log(2 * math.pi)

        loss = f + logdet_R + logdet_G + logdet_C + const
        if not return_everything:
            return loss
        return loss, logdet_R + logdet_G, f, logdet_C, const, L

    def DL(self):
        """
        Dempster-Lerner conversion, after REML + HMME on the naive Gaussian model:
        per categorical response, a fixed-only Newton gives the scale factor c and
        the latent share h2_L, G_O is rescaled to G_L = D G_O D on copies of the
        random effects (model.latent.random), then a last Newton gives the
        latent estimates and predictions.
        """
        if any(rand.left_hand == "fa" for rand in self.random):
            raise NotImplementedError("DL does not support left_hand='fa'")

        self.Newton(random = False)

        with torch.no_grad():
            resp = self.w_grid // self.residual.L
            eta = self._X_L @ self.beta_L

            G, _ = self.varmeth()
            if G is None:
                ZGZ = torch.zeros(self.n, dtype=self._y.dtype, device=self.device)
            else:
                Z = self._Z if self._Z is not None else self.variance.Zv(
                    torch.eye(self.q, dtype=self._y.dtype, device=self.device))
                ZGZ = torch.sum((Z @ G) * Z, dim=1)    # diag(Z G_O Z')

            d = np.ones(len(self.response))
            offset = 0
            for name, n_thr in zip(self.categorical, self._n_thresholds):
                r = self.response.index(name)
                obs = (resp == r) & ~self.separated_obs
                tau = self.tau[offset: offset + n_thr]
                offset += n_thr
                dens = torch.sum(torch.exp(-0.5 * (tau[None, :] - eta[obs]) ** 2), dim=1) / math.sqrt(2 * math.pi)
                c = float(torch.mean(dens ** 2)) ** -0.5
                h2 = c ** 2 * float(torch.mean(ZGZ[obs]))
                d[r] = c / math.sqrt(1.0 - h2)

        latent = []
        for rand in self.random:
            lat = copy.copy(rand)
            lat.scale = rand.scale * d
            lat.uhat = rand.uhat.clone()
            lat.format_variance()
            latent.append(lat)
        self.latent._random = latent

        self.Newton(terminate = True)

    def format_thresholds(self):
        """model.latent.thresholds from self.tau and the tau block of C_L, labelled with the user's levels."""
        kappa = len(self.tau)
        tau = self.tau.tolist()
        se = torch.sqrt(torch.diagonal(self.C_L)[self.C_L.shape[0] - kappa:]).tolist()

        # NaN for the threshold of an extreme category taken away by separation
        rows = []
        offset = 0
        for name, (n_full, slots) in zip(self.categorical, self._threshold_slots):
            base = self.categorical_base[name]
            for j in range(n_full):
                i = offset + slots.index(j) if j in slots else None
                rows.append((name, base + j, np.nan if i is None else tau[i], np.nan if i is None else se[i]))
            offset += len(slots)

        self.latent.thresholds = pd.DataFrame(
            rows, columns=["response", "threshold", "estimate", "SE"]
        )

    def format_fixed(self):
        """
        Format the fixed-effect estimates.

        High-level build (fixed_names + response stored on the model): a long
        DataFrame in self.estimates, kept in the native order of beta
        (response-outer, term-inner) so that row i aligns with row/col i of the
        estimation error variance matrix self.EEV. Columns are
        [response | term | estimate | SE = sqrt(diag(EEV)) | t = estimate / SE ]

        Low-level fallback: self.estimates is not built; the raw beta vector
        (self.beta) and self.EEV are the only outputs.
        """
        fixed_names = getattr(self, "fixed_names", None)
        response = getattr(self, "response", None)
        if fixed_names is None or response is None:
            return  # fallback: raw beta + EEV only

        beta = self.beta.detach().flatten().tolist()
        p_fixed = len(fixed_names)

        se = torch.sqrt(torch.diag(self.EEV)).detach().flatten().tolist()
        rows = [
            (
                resp,
                term,
                beta[r * p_fixed + t],
                se[r * p_fixed + t],
                beta[r * p_fixed + t] / se[r * p_fixed + t],
            )
            for r, resp in enumerate(response)
            for t, term in enumerate(fixed_names)
        ]
        self.estimates = pd.DataFrame(
            rows, columns=["response", "term", "estimate", "SE", "t"]
        )

    def compute_AIC(self, REML = True):
        """
        -2logL at convergence, then parameter counts -> AIC.
        The likelihood is always available; the parameter count is not on the
        low-level constructor (independent parameters cannot be inferred from
        `params`), so AIC is only computed on a high-level build.
        """
        with torch.no_grad():
            if REML:
                self.neg2loglik = float(self.REML_loss().detach())
                self.AIC_meth = "REML"
            else:
                self.neg2loglik = float(self.ML_loss().detach())
                self.AIC_meth = "ML"

        residual = getattr(self, "residual", None)
        if residual is None:
            return

        randoms = getattr(self, "random", [])
        self.df_beta = len(self.beta)
        self.df_var = sum(c.n_params for c in randoms) + residual.n_params
        self.n_params = self.df_beta + self.df_var
        self.AIC = self.neg2loglik + 2 * self.n_params