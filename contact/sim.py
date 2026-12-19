"""Reproducible contacts for DINO-WM Push-T (upstream 0a9492f).

Only the evaluator may use the reference trajectory to produce the goal.
The renderer and physics are the original environment's. All controls are
relative, in environment units, and every step advances the physics by 0.1 s.
"""
import operator
import os

import numpy as np


_SPLITS = {"train": 1, "dev": 2, "heldout": 3, "shift": 4}


def build_task(index, split):
    """Draw one fresh reachable task without filtering on simulator outcomes.

    Return requested reset state, environment seed and 25 *reference* controls.
    No task depends on the order of generation or the number of workers.
    The shift split moves the initial centre of mass outside the training
    disk and makes the approach more oblique.
    """
    index = operator.index(index)
    if split not in _SPLITS or not 0 <= index < 100_000_000:
        raise ValueError("Expected train/dev/heldout/shift and 0 <= index < 10^8")
    seed = _SPLITS[split] * 100_000_000 + index
    rng = np.random.default_rng(seed)
    shifted = split == "shift"
    theta, bearing = rng.uniform(0, 2 * np.pi, 2)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s], [s, c]])
    radius = rng.uniform(58, 76) if shifted else 46 * np.sqrt(rng.random())
    centre = 256 + radius * np.array([np.cos(bearing), np.sin(bearing)])
    # PushTEnv.add_tee sets scale=30 internally. Origin is on the cap's top
    # edge, while Pymunk's centre of gravity is at (0,45) in local coordinates.
    origin = centre - rotation @ [0, 45]
    side = rng.choice([-1, 1])
    face = rng.integers(3)
    if face == 0:  # Broad face of the crossbar, usually off centre.
        hit = [side * rng.uniform(8, 48), 0]
        normal = np.array([0, 1])
    elif face == 1:  # Narrow end of either arm.
        hit = [60 * side, rng.uniform(7, 23)]
        normal = np.array([-side, 0])
    else:  # Lateral face of the stem. Keep clear of the underside of the cap.
        hit = [15 * side, rng.uniform(71, 108)]
        normal = np.array([-side, 0])
    tangent = np.array([-normal[1], normal[0]])
    gap = rng.uniform(16, 35)
    offset = rng.choice([-1, 1]) * (rng.uniform(17, 23) if shifted else rng.uniform(0, 16))
    start = origin + rotation @ (hit - (15 + gap) * normal + offset * tangent)
    requested = np.array([*start, *origin, theta, 0., 0.])

    # Five segments of 0.5 s. A unit relative action moves the pusher ~192 px
    # over the first five controls (starting from rest), ~203 px subsequently.
    # Withdraw obliquely so the endpoint alone does not specify the push.
    push = rng.uniform(.105, .165)
    turn = rng.uniform(-.115, .115)
    local = np.array([
        ((gap + 3.) * normal - offset * tangent) / 192.4124,
        push * normal + rng.uniform(-.04, .04) * tangent,
        push * normal + .5 * turn * tangent,
        rng.uniform(.075, .15) * normal + turn * tangent,
        -rng.uniform(.07, .16) * normal + rng.choice([-1, 1]) * rng.uniform(.07, .18) * tangent,
    ])
    actions = np.repeat(local @ rotation.T, 5, axis=0).astype(np.float32)
    return {"requested": requested, "seed": seed, "actions": actions}


def _checked(array, shape):
    value = np.asarray(array)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected finite input of shape {shape}")
    return value


class Sim:
    """One RGB environment plus an independent labels-only replay environment.

    The returned state order is [ax, ay, bx, by, angle, avx, avy]. Reset
    includes the upstream settling substep, so controller predictions must
    start from the returned state. 'contacts' counts raw contact points
    over the latest control interval, not the rounded average in Gym info.
    'contact_trace' contains one such count per control of the last fast replay.
    """

    def __init__(self):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        from env.pusht.pusht_wrapper import PushTWrapper

        self._rgb = PushTWrapper(with_velocity=True, with_target=True)
        self._labels = PushTWrapper(with_velocity=True, with_target=True)
        self.contacts = 0
        self.contact_trace = np.empty(0, dtype=np.int32)

    def reset(self, requested_state7, seed):
        obs, state = self._rgb.prepare(int(seed), _checked(requested_state7, (7,)))
        self.contacts = 0
        return obs["visual"], state

    def step(self, action2):
        obs, _, _, info = self._rgb.step(_checked(action2, (2,)))
        self.contacts = self._rgb.n_contact_points
        return obs["visual"], info["state"]

    def rollout_fast(self, requested_state7, actions, seed):
        """Replay from reset without RGB, Shapely intersections or reward code.

        Matches default PushTEnv.reset/step. Preserve action dtype and arithmetic
        order even for float32 controls (NumPy scalar promotion affects contact).
        The active RGB episode is untouched.
        """
        actions = np.asarray(actions)
        if actions.ndim != 2 or actions.shape[1] != 2 or not np.isfinite(actions).all():
            raise ValueError("Expected finite actions with shape (T, 2)")
        env = self._labels
        env.seed(int(seed))
        env._setup()
        env._set_state(_checked(requested_state7, (7,)))
        states = np.empty((len(actions) + 1, 7), dtype=np.float32)
        states[0] = env._get_obs()
        self.contact_trace = np.empty(len(actions), dtype=np.int32)
        dt = 1.0 / env.sim_hz
        steps = range(env.sim_hz // env.control_hz)
        agent, advance = env.agent, env.space.step
        kp, kv = env.k_p, env.k_v
        for t, delta in enumerate(actions * env.action_scale):
            env.n_contact_points = 0
            tx, ty = agent.position + delta
            for _ in steps:
                x, y = agent.position
                vx, vy = agent.velocity
                ax = kp * (tx - x) + kv * (0 - vx)
                ay = kp * (ty - y) + kv * (0 - vy)
                agent.velocity = vx + ax * dt, vy + ay * dt
                advance(dt)
            self.contact_trace[t] = env.n_contact_points
            states[t + 1] = env._get_obs()
        self.contacts = int(self.contact_trace[-1]) if len(actions) else 0
        return states

    def close(self):
        self._rgb.close()
        self._labels.close()
