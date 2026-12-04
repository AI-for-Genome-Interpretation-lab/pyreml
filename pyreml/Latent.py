import torch

class Latent():

    def __init__(self, mm):
        self.mm = mm
        self.laplace = None
        self.thresholds = None
        self._random = None
        self._estimates = None

    @property
    def passthrough(self):
        """The latent scale is the fitted one: no categorical response, or fitted with Laplace."""
        return self.laplace or not self.mm.categorical

    @property
    def random(self):
        return self.mm.random if self.passthrough else self._random

    @property
    def estimates(self):
        return self.mm.estimates if self.passthrough else self._estimates

    @property
    def categorical_obs(self):
        """Boolean mask of the categorical observations, in the stacking order of y."""
        resp = self.mm.w_grid // self.mm.residual.L
        cat = [self.mm.response.index(c) for c in self.mm.categorical]
        return torch.isin(resp, torch.as_tensor(cat, dtype=resp.dtype, device=resp.device))

    @property
    def residual(self):
        """R_L: R_O between Gaussian observations, 1 on the diagonal of categorical ones, 0 elsewhere."""
        _, R = self.mm.varmeth()
        cat = torch.where(self.categorical_obs)[0]
        R = R.clone()
        R[cat, :] = 0
        R[:, cat] = 0
        R[cat, cat] = 1
        return R
