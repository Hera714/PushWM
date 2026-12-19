"""Inject eight visual candidates once, sharing the original first-generation noise."""
import numpy as np

from . import ground_proposal as gp


def translated(mu, eps, chol):
    """Return one center, three small perturbations and four full perturbations."""
    n = len(mu)
    gp.require(mu.shape == (n, 3, 2) and eps.shape == (n, 8, 3, 2)
               and mu.dtype == eps.dtype == np.float32 and n > 0
               and np.isfinite(mu).all() and np.isfinite(eps).all(), "invalid proposal inputs")
    gp.require(chol.shape == (6, 6) and np.isfinite(chol).all()
               and np.array_equal(chol, np.tril(chol)) and (np.diag(chol) > 0).all(),
               "invalid residual covariance factor")
    delta = (eps.reshape(n, 8, 6) @ chol.astype(np.float32).T).reshape(n, 8, 3, 2)
    delta[:, 0] = 0.
    delta[:, 1:4] *= np.float32(.45)
    return np.clip(mu[:, None] + delta, -.70, .70)


class OnlineProposal:
    """Load the visual policy, PCA projection and noise covariance on CPU."""
    def __init__(self, path):
        import torch
        from . import dino_baseline as dino

        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["meta"]
        gp.require(meta["version"] == gp.VERSION and meta["input"] == "goal_xy"
                   and meta.get("encoder_sha256", dino.SHA) == dino.SHA
                   and meta["action_scale"] == gp.ACTION_SCALE,
                   "Expected a goal_xy visual proposal checkpoint")
        self.chol = state["cholesky"].numpy()
        with torch.random.fork_rng(devices=[]):
            self.policy = gp.architecture()
        self.policy.load_state_dict(state["arms"]["V"], strict=True)
        self.policy.requires_grad_(False).eval()
        self.center, self.scale = state["center"], state["scale"]

    def __call__(self, current, target, prop, target_prop, eps):
        """The scorer's ctx.target_prop is already 10D. Use the original
        permitted 4D target sensor values with the same normalizer instead.
        """
        import torch
        from . import dino_baseline as dino
        n = len(eps)
        with torch.inference_mode():
            pair = torch.as_tensor(np.stack((prop, target_prop), axis=1), dtype=torch.float32)
            gp.require(pair.shape == (n, 2, 4) and torch.isfinite(pair).all(), "bad pusher observations")
            pair = dino._normalize(pair, torch.zeros(1, 2))[0]
            gp.require(current.shape == target.shape == (n, 196, 384), "bad visual observations")
            z = torch.stack((current, target), dim=1).float().cpu()
            latent = gp.feature(z, self.center, self.scale)
            x, p = gp.pair_input(latent, gp.mask_goal(pair, "goal_xy"))
            mu = (self.policy(x, p) * gp.ACTION_SCALE).numpy()
        return translated(mu, eps, self.chol)
