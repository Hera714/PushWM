"""Perturb the first four action segments for the visual proposal training set."""
import numpy as np


SEED = 171736
KINDS = ("early_small", "early_large", "early_oblique", "delayed_return",
         "split_return", "cross", "slalom", "balanced")


def kind_for(i, seed=SEED):
    """Shuffle each block of eight independently, including the first audit block."""
    block, index = divmod(i, len(KINDS))
    return int(np.random.default_rng([seed, block, 0]).permutation(len(KINDS))[index])


def _bounded(delta, actions):
    # Preserve zero sum even near the original controller limits. Uniformly
    # scale a perturbation to fit, trying its mirror if the first barely fits.
    lower = -.70 - actions.min(1)
    upper = .70 - actions.max(1)

    def scale(d):
        capacity = np.where(d > 0, upper, -lower)
        return min(1., float(np.min(capacity[d != 0] / np.abs(d[d != 0]))))

    factor = scale(delta)
    if factor < .25 and scale(-delta) > factor:
        factor, delta = scale(-delta), -delta
    if factor < 1e-4:
        # Saturated controls: deterministically transfer along the axis with
        # most shared slack. Do not discard the source or consult its outcome.
        slack = np.minimum(upper[:, None], -lower[None, :])
        slack[np.arange(4), np.arange(4)] = -1.
        a, b, axis = np.unravel_index(slack.argmax(), slack.shape)
        amount = min(float(slack[a, b, axis]), .10)
        delta = np.zeros_like(delta)
        delta[a, axis], delta[b, axis] = amount, -amount
        return delta, True
    return delta * factor, factor < 1.


def perturb(reference, i, seed=SEED):
    """Use only the stored float32 controls and index. Preserve the final 5."""
    if (reference.shape != (25, 2) or reference.dtype != np.float32
            or not np.isfinite(reference).all() or np.abs(reference).max() > .70):
        raise ValueError("Expected 25 bounded float32 control pairs")
    kind = kind_for(i, seed)
    rng = np.random.default_rng([seed, i, 1])
    a = reference.astype(np.float64).reshape(5, 5, 2)
    forward = a[:2].mean((0, 1))
    if np.linalg.norm(forward) < 1e-7:
        forward = np.array([1., 0.])
    forward /= np.linalg.norm(forward)
    lateral = np.array([-forward[1], forward[0]]) * rng.choice([-1., 1.])
    v = lateral * (rng.uniform(.035, .065) if kind == 0 else rng.uniform(.085, .155))
    zero = np.zeros(2)
    if kind in (0, 1, 2):
        if kind == 2:
            v += rng.uniform(-.115, .115) * forward
        delta = [v, -v, zero, zero]
    elif kind == 3:
        delta = [v, zero, -v, zero]
    elif kind == 4:
        delta = [v, -v/3, -v/3, -v/3]
    elif kind == 5:
        w = rng.uniform(.04, .12) * forward * rng.choice([-1., 1.])
        delta = [v, w, -v, -w]
    elif kind == 6:
        delta = [v, -v, -v, v]
    else:
        delta = rng.normal(size=(4, 2))
        delta -= delta.mean(0)
        delta *= rng.uniform(.075, .155) / np.linalg.norm(delta, axis=1).max()
    delta, limited = _bounded(np.asarray(delta), a[:4])
    a[:4] += delta[:, None, :]
    actions = a.reshape(25, 2).astype(np.float32)
    if (np.array_equal(actions, reference) or not np.array_equal(actions[-5:], reference[-5:])
            or np.abs(actions).max() > .70
            or np.abs((actions.astype(float) - reference).sum(0)).max() > 1e-6):
        raise ValueError(f"Invalid counterfactual controls for source {i}")
    return actions, kind, limited
