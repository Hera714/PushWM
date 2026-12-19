"""Synthesize randomized Push-T rollouts and label first physical contact.

The read-only post_solve callback records the T-side surface point in
the instantaneous local frame. Ongoing and ambiguous contacts only carry
event labels. Every recorded state is compared to an independent replay.
"""
import numpy as np

from .sim import Sim, build_task


VAL_START = 12825
SUBSTEPS = 250
WIDTH = 50
N = SUBSTEPS // WIDTH
TOTAL = 13500
OUTLINE = np.array([[-60, 0], [60, 0], [60, 30], [15, 30], [15, 120],
                    [-15, 120], [-15, 30], [-60, 30]], dtype=float)


def outline_distance(point):
    """Euclidean distance to the boundary of the union of both rectangles."""
    edge = np.roll(OUTLINE, -1, axis=0) - OUTLINE
    d = np.asarray(point)[..., None, :] - OUTLINE
    t = ((d * edge).sum(-1) / (edge * edge).sum(-1)).clip(0, 1)
    return np.linalg.norm(d - t[..., None] * edge, axis=-1).min(-1)


class _Log:
    def __init__(self, env):
        self.agent = env.agent
        self.block = env.block
        self.tick = 0
        self.error = None
        self.counts = np.zeros(SUBSTEPS, dtype=np.uint8)
        self.walls = np.zeros_like(self.counts)
        self.first = np.full(N, -1, dtype=np.int16)
        self.fresh = np.zeros(N, dtype=bool)
        self.local = np.zeros((N, 2))
        self.world = np.zeros((N, 2))
        self.pose = np.zeros((N, 3))
        self.agent_xy = np.zeros((N, 2))
        self.agent_world = np.zeros((N, 2))

    def post_solve(self, arbiter, space, data):
        # Do not let cffi swallow exceptions inside a callback.
        try:
            a, b = (shape.body for shape in arbiter.shapes)
            points = arbiter.contact_point_set.points
            if a is self.agent and b is self.block:
                block_first = False
            elif b is self.agent and a is self.block:
                block_first = True
            else:
                if a is not space.static_body and b is not space.static_body:
                    raise ValueError("Unexpected third body in Push-T")
                self.walls[self.tick] += len(points)
                return
            self.counts[self.tick] += len(points)
            j = self.tick // WIDTH
            if self.first[j] != -1 or not points:
                return
            p = points[0]
            world = p.point_a if block_first else p.point_b
            self.first[j] = self.tick + 1
            self.fresh[j] = arbiter.is_first_contact
            self.world[j] = world
            self.pose[j] = (*self.block.position, self.block.angle)
            self.local[j] = self.block.world_to_local(world)
            self.agent_xy[j] = self.agent.position
            self.agent_world[j] = p.point_b if block_first else p.point_a
        except Exception as exc:
            self.error = exc

    def after_step(self):
        if self.error is not None:
            raise RuntimeError("Pymunk contact capture failed") from self.error
        j = self.tick // WIDTH
        if self.first[j] == self.tick + 1:
            pose = np.array([*self.block.position, self.block.angle])
            if np.max(np.abs(pose - self.pose[j])) > 1e-8:
                raise ValueError("Block pose changed between post_solve and substep end")
        self.tick += 1

    def labels(self):
        if self.tick != SUBSTEPS:
            raise ValueError("Incomplete collision trace")
        counts = self.counts.reshape(N, WIDTH)
        contact = (counts > 0).any(1)
        if not np.array_equal(contact, self.first > 0):
            raise ValueError("Missing first contact")
        # Require a fresh onset. Also exclude contact spanning the window
        # boundary even when the active polygon changes there. Two simultaneous
        # surface points anywhere in the window make the whole window BCE-only.
        carries = np.r_[False, counts[:-1, -1] > 0] & (counts[:, 0] > 0)
        continuing = contact & (~self.fresh | carries)
        multiple = (counts > 1).any(1)
        error = outline_distance(self.local)
        c, s = np.cos(self.pose[:, 2]), np.sin(self.pose[:, 2])
        u, v = self.local.T
        back = self.pose[:, :2] + np.column_stack((u*c - v*s, u*s + v*c))
        if (not np.isfinite(error).all() or not np.isfinite(back).all()
                or np.max(np.abs(back - self.world)) > 1e-6):
            raise ValueError("Invalid body-local transform")
        radius = np.linalg.norm(self.agent_xy - self.agent_world, axis=1)
        if not (np.abs(radius[contact] - 15.) < 1e-4).all():
            raise ValueError("Contact point assigned to wrong shape")
        mask = contact & ~continuing & ~multiple & (error < 1e-3)
        return dict(contact=contact, point_mask=mask,
                    point=np.where(mask[:, None], self.local, 0.).astype(np.float32),
                    continuing=continuing, multiple=multiple,
                    first_substep=self.first, counts=self.counts, wall_counts=self.walls,
                    first_local=self.local.astype(np.float32), first_world=self.world.astype(np.float32),
                    first_pose=self.pose.astype(np.float32), first_agent=self.agent_xy.astype(np.float32),
                    first_agent_world=self.agent_world.astype(np.float32),
                    outline_error=error.astype(np.float32))


def collect(sim, i, actions, expected, seed):
    """Replay DINO-WM's exact PD arithmetic and render only frames 0:25:5."""
    task = build_task(int(i), "train")
    if seed != task["seed"] or actions.shape != (25, 2) or expected.shape != (26, 7):
        raise ValueError(f"Bad metadata for source {i}")
    initial, state = sim.reset(task["requested"], seed)
    env = sim._rgb
    if env.n_contact_points or env.sim_hz != 100 or env.control_hz != 10 or not env.relative:
        raise ValueError("Unexpected reset overlap or controller configuration")
    frames, observations = [initial], [state]
    log = _Log(env)
    handler = env.collision_handeler
    previous = handler.post_solve
    handler.post_solve = log.post_solve
    agent, advance = env.agent, env.space.step
    kp, kv, dt = env.k_p, env.k_v, 1. / env.sim_hz
    try:
        for t, delta in enumerate(actions * env.action_scale):
            tx, ty = agent.position + delta
            for _ in range(10):
                x, y = agent.position
                vx, vy = agent.velocity
                ax = kp * (tx - x) + kv * (0 - vx)
                ay = kp * (ty - y) + kv * (0 - vy)
                agent.velocity = vx + ax * dt, vy + ay * dt
                advance(dt)
                log.after_step()
            observations.append(env._get_obs())
            if (t + 1) % 5 == 0:
                frames.append(env._render_frame("rgb_array"))
    finally:
        handler.post_solve = previous
    states = np.stack(observations)
    if not np.array_equal(states, expected):
        raise ValueError(f"State mismatch for {i}: max={np.max(np.abs(states-expected))}")
    return dict(ids=np.int64(i), seeds=np.int64(seed), is_val=np.bool_(i >= VAL_START),
                rgb=np.stack(frames), states=states, actions=actions, **log.labels())


def training_actions(i):
    """Noisy Push-T controls shared by the original and perturbed branch."""
    task = build_task(int(i), "train")
    rng = np.random.default_rng(1426000 + i)
    a = task["actions"].astype(float)
    if i % 4:
        # Vary approach, bend, release and speed. Keep missed contacts too.
        knots = rng.normal(0., [.035, .075, .12][i % 4-1], size=(6, 2))
        interp = np.stack([np.interp(np.arange(25), np.linspace(0, 24, 6), k) for k in knots.T], 1)
        a = a * rng.uniform(.55, 1.4) + interp + rng.normal(0., .014, size=a.shape)
    if i >= 6000:
        knots = rng.normal(0., .13, (5, 2)).repeat(5, axis=0)
        a = a * rng.uniform(.65, 1.95) + knots + rng.normal(0., .035, size=a.shape)
        # Wider trajectories, with outliers capped to reduce wall contact.
        a *= min(1., 175./max(1., np.linalg.norm(a.cumsum(0)*40.,axis=1).max()))
        a = np.clip(a, -.70, .70).astype(np.float32)
    else:
        a = np.clip(a, -.32, .32).astype(np.float32)
    return a


def _native_check(sim, requested, record):
    rgb, x = sim.reset(requested, record["seeds"])
    frames, states, counts = [rgb], [x], []
    for t, action in enumerate(record["actions"], 1):
        rgb, x = sim.step(action)
        if t % 5 == 0:
            frames.append(rgb)
        states.append(x)
        counts.append(sim.contacts)
    np.testing.assert_array_equal(frames, record["rgb"])
    np.testing.assert_array_equal(states, record["states"])
    raw = record["counts"].astype(int) + record["wall_counts"]
    np.testing.assert_array_equal(raw.reshape(25, 10).sum(1), counts)


_sim = None


def sample(i, twin=False):
    """Sample a full trajectory. Each worker owns a pair of simulation instances."""
    global _sim
    if not 0 <= i < (VAL_START if twin else TOTAL):
        raise ValueError("Training source outside allowed split")
    if _sim is None:
        _sim = Sim()
    task = build_task(i, "train")
    seed, start = task["seed"], task["requested"]
    actions = training_actions(i)
    if twin:
        from .ground_twins import perturb
        reference = actions
        actions, _, _ = perturb(reference, i)
    expected = _sim.rollout_fast(start, actions, seed)
    row = collect(_sim, i, actions, expected, seed)
    if i < 8 or i == TOTAL-1:
        _native_check(_sim, start, row)
    keep = ("ids", "seeds", "is_val", "rgb", "states", "actions", "contact",
            "point_mask", "point", "continuing", "multiple")
    result = {k: row[k] for k in keep}
    if twin:
        result["reference_actions"] = reference
    return result
