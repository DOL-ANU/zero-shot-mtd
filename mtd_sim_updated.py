"""
mtd_sim.py - First working version of the knowledge-aware MTD simulator.

Implements (numbers refer to the paper):
  * topology generator (enterprise / random / scale-free) with host attributes
  * attacker-knowledge model k_v(t)            (Eq. 1)
  * exposure e_v = rho_v * k_v, surface A(G)   (Eqs. 2-3)
  * actions: no-op + (IP shuffle | port hop | service migration) on a host
  * movement cost C(a_t) = kappa_m * (1 + delta_v)   (Eq. 4)
  * reward r_t = -A(G_{t+1}) - L_t             (Eq. 5, alpha = mu = 1)
  * noisy alerts y_v(t)                        (Eq. 9)
  * minimum reconfiguration interval -> action mask
  * three scripted attackers: random, greedy, staged
  * four baselines: static, periodic, random, threshold
  * evaluate(): mean +/- std over seeds, plus cost-budget satisfaction rate

v2 changes: compromised hosts are cleaned up after RECOVERY_STEPS (so breaches are
not permanent), lower exploit probability, shorter episodes, a greedy attacker that
prefers hosts it does not yet know, and a cost-budget check.

Run:  python mtd_sim.py
Needs: numpy, networkx  (gymnasium is optional; a tiny fallback is used if missing)
"""
import json
import numpy as np
import networkx as nx

try:
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:  # fallback so the file runs without gymnasium
    gym = None
    spaces = None

    class _Base:
        pass

# ----------------------------------------------------------------------------
# Constants (modeling assumptions: change them and report a sweep in the paper)
# ----------------------------------------------------------------------------
MTD_TYPES = ["ip_shuffle", "port_hop", "service_migration"]
ETA = {"ip_shuffle": 0.9, "port_hop": 0.7, "service_migration": 0.95}    # invalidation prob.
KAPPA = {"ip_shuffle": 0.2, "port_hop": 0.1, "service_migration": 0.6}   # base cost
ZETA = 0.5            # scan success probability
PHI_TP, PHI_FP = 0.7, 0.05   # alert detection / false-positive probability
MIN_INTERVAL = 5      # steps before a host may be reconfigured again
SCANS_PER_STEP = 3    # hosts the attacker scans each step
P_EXPLOIT = 0.1       # base exploit success when attacker knows the host
RECOVERY_STEPS = 20   # steps until a compromised host is cleaned (incident response)
HORIZON = 100         # default episode length
BUDGET_D = 0.01       # per-host, per-step movement-cost budget d (Eq. 7); sweep this


# ----------------------------------------------------------------------------
# Topology generator
# ----------------------------------------------------------------------------
def _enterprise_graph(n, rng):
    """Tiered layout: public -> office -> server -> admin zones."""
    sizes = np.maximum(1, np.round(np.array([0.1, 0.5, 0.3, 0.1]) * n)).astype(int)
    sizes[1] += n - sizes.sum()          # fix rounding so total == n
    zone_names = ["public", "office", "server", "admin"]
    g, start, zones = nx.Graph(), 0, []
    for z, s in enumerate(sizes):
        nodes = list(range(start, start + s))
        zones.append(nodes)
        for v in nodes:
            g.add_node(v, zone=zone_names[z])
        for i in range(len(nodes) - 1):          # connect inside the zone
            g.add_edge(nodes[i], nodes[i + 1])
        for v in nodes:                           # a few extra intra-zone links
            if len(nodes) > 2 and rng.random() < 0.3:
                g.add_edge(v, int(rng.choice(nodes)))
        start += s
    for z in range(3):                            # link adjacent tiers
        for _ in range(max(1, len(zones[z + 1]) // 2)):
            g.add_edge(int(rng.choice(zones[z])), int(rng.choice(zones[z + 1])))
    g.remove_edges_from(nx.selfloop_edges(g))
    return g


ZONE_CRITICALITY = {"public": 0.2, "office": 0.3, "server": 0.8, "admin": 1.0}


def make_graph(kind, n, seed):
    """Return a connected attributed graph. Every graph is fully determined by (kind, n, seed)."""
    rng = np.random.default_rng(seed)
    if kind == "enterprise":
        g = _enterprise_graph(n, rng)
    elif kind == "random":
        g = nx.erdos_renyi_graph(n, min(1.0, 3.0 / max(n - 1, 1)) * 1.5, seed=seed)
    elif kind == "scale_free":
        g = nx.barabasi_albert_graph(n, 2, seed=seed)
    else:
        raise ValueError(kind)
    # make connected by linking components
    comps = [list(c) for c in nx.connected_components(g)]
    for a, b in zip(comps[:-1], comps[1:]):
        g.add_edge(a[0], b[0])
    g = nx.convert_node_labels_to_integers(g)
    for v in g.nodes:
        zone = g.nodes[v].get("zone")
        g.nodes[v]["rho"] = float(rng.beta(2, 3))      # normalized vulnerability (stand-in for CVSS/10)
        g.nodes[v]["c"] = ZONE_CRITICALITY[zone] if zone else float(rng.uniform(0.1, 1.0))
        g.nodes[v]["delta"] = float(rng.uniform(0, 1)) # share of services depending on host
        g.nodes[v]["kev"] = bool(rng.random() < 0.1)   # listed as exploited (raises exploit prob.)
    g.graph["meta"] = {"kind": kind, "n": n, "seed": seed}
    return g


def make_manifest(path, splits):
    """splits: {name: [(kind, n, seed), ...]} -> reproducible manifest file."""
    with open(path, "w") as f:
        json.dump(splits, f, indent=1)


# ----------------------------------------------------------------------------
# Attackers: choose which hosts to scan this step
# ----------------------------------------------------------------------------
def attacker_scan_targets(kind, env, rng):
    n = env.n
    if kind == "random":
        return rng.choice(n, size=min(SCANS_PER_STEP, n), replace=False)
    if kind == "greedy":     # most vulnerable hosts first, preferring hosts it does not yet know
        score = env.rho + 2.0 * (env.k == 0) + 0.01 * rng.random(n)
        return np.argsort(-score)[:SCANS_PER_STEP]
    if kind == "staged":     # prefers hosts next to compromised ones, weighted by criticality
        score = env.c * env.rho + 0.01 * rng.random(n)
        for v in np.where(env.z == 1)[0]:
            for u in env.g.neighbors(v):
                score[u] += 1.0
        return np.argsort(-score)[:SCANS_PER_STEP]
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
class MTDEnv(_Base):
    """Action index: 0 = no-op; 1 + m*n + v = apply MTD type m to host v."""

    def __init__(self, graph, attacker="greedy", horizon=HORIZON, seed=0):
        self.g = graph
        self.n = graph.number_of_nodes()
        self.attacker = attacker
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        self.rho = np.array([graph.nodes[v]["rho"] for v in range(self.n)])
        self.c = np.array([graph.nodes[v]["c"] for v in range(self.n)])
        self.delta = np.array([graph.nodes[v]["delta"] for v in range(self.n)])
        self.p_exp = np.array([min(1.0, P_EXPLOIT * (2.0 if graph.nodes[v]["kev"] else 1.0))
                               for v in range(self.n)])
        self.edge_index = np.array(list(graph.edges)).T if graph.number_of_edges() else np.zeros((2, 0), int)
        self.n_actions = 1 + len(MTD_TYPES) * self.n
        if spaces is not None:
            self.action_space = spaces.Discrete(self.n_actions)

    # --- helpers ---------------------------------------------------------
    def action_mask(self):
        mask = np.ones(self.n_actions, dtype=bool)
        too_recent = self.tau < MIN_INTERVAL
        for m in range(len(MTD_TYPES)):
            mask[1 + m * self.n: 1 + (m + 1) * self.n] = ~too_recent
        return mask

    def decode(self, a):
        if a == 0:
            return None
        a -= 1
        return MTD_TYPES[a // self.n], a % self.n

    def surface(self):
        return float(np.sum(self.c * self.rho * self.k))      # Eqs. (2)-(3)

    def _observe(self):
        p = np.where(self.z == 1, PHI_TP, PHI_FP)              # Eq. (9)
        self.alert = (self.rng.random(self.n) < p).astype(np.float32)
        feats = np.stack([self.rho, self.c, np.minimum(self.tau, 50) / 50.0, self.alert], axis=1)
        return {"x": feats.astype(np.float32), "edge_index": self.edge_index}

    # --- gym API ---------------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.k = np.zeros(self.n, dtype=np.int8)       # attacker knowledge (hidden)
        self.z = np.zeros(self.n, dtype=np.int8)       # compromised (hidden)
        self.tau = np.full(self.n, MIN_INTERVAL)       # steps since last reconfiguration
        self.z_age = np.zeros(self.n, dtype=int)       # steps since host was compromised
        self.t = 0
        return self._observe(), {"action_mask": self.action_mask()}

    def step(self, action):
        cost = 0.0
        # 1) defender acts first
        mv = self.decode(int(action))
        if mv is not None:
            m, v = mv
            cost = KAPPA[m] * (1 + self.delta[v])                        # Eq. (4)
            self.tau[v] = 0
            if self.rng.random() < ETA[m]:
                self.k[v] = 0                                            # knowledge made stale (Eq. 1)
        # 2) attacker scans; success restores knowledge (Eq. 1)
        for v in attacker_scan_targets(self.attacker, self, self.rng):
            if self.rng.random() < ZETA:
                self.k[v] = 1
        # 3) exploitation only possible where the attacker holds valid knowledge
        newly = 0.0
        for v in np.where((self.k == 1) & (self.z == 0))[0]:
            if self.rng.random() < self.rho[v] * self.p_exp[v]:
                self.z[v] = 1
                newly += self.c[v]
        # 4) incident response: compromised hosts are cleaned after RECOVERY_STEPS
        self.z_age[self.z == 1] += 1
        cleaned = (self.z == 1) & (self.z_age >= RECOVERY_STEPS)
        self.z[cleaned] = 0
        self.z_age[cleaned] = 0
        self.tau += 1
        self.t += 1
        reward = -self.surface() - newly                                 # Eq. (5)
        done = self.t >= self.horizon
        info = {"cost": cost, "surface": self.surface(), "newly_compromised": newly,
                "stale_fraction": float(np.mean(1 - self.k)),
                "compromised": int(self.z.sum()), "action_mask": self.action_mask()}
        return self._observe(), reward, done, False, info


# ----------------------------------------------------------------------------
# Baselines: policy(obs, info, env, rng) -> action index
# ----------------------------------------------------------------------------
def static_policy(obs, info, env, rng):
    return 0


def make_periodic(period=10):
    def pol(obs, info, env, rng):
        if env.t % period != 0:
            return 0
        valid = np.where(info["action_mask"][1:])[0]
        return 0 if len(valid) == 0 else int(1 + rng.choice(valid))
    return pol


def make_random(p=0.2):
    def pol(obs, info, env, rng):
        valid = np.where(info["action_mask"][1:])[0]
        if len(valid) == 0 or rng.random() > p:
            return 0
        return int(1 + rng.choice(valid))
    return pol


def make_threshold(alert_thr=1):
    """Reconfigure the most valuable recently-alerting host; uses only observable data."""
    def pol(obs, info, env, rng):
        x = obs["x"]
        alerts, mask = x[:, 3], info["action_mask"]
        best, best_v = -1.0, None
        for v in range(env.n):
            if alerts[v] >= alert_thr and mask[1 + 0 * env.n + v]:
                val = x[v, 0] * x[v, 1]        # rho * c
                if val > best:
                    best, best_v = val, v
        if best_v is None:
            return 0
        return 1 + 0 * env.n + best_v          # IP shuffle on that host
    return pol


BASELINES = {"static": static_policy, "periodic": make_periodic(),
             "random": make_random(), "threshold": make_threshold()}


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def run_episode(env, policy, seed):
    rng = np.random.default_rng(seed + 10_000)
    obs, info = env.reset(seed=seed)
    ret, cost, stale, surf, comp, done = 0.0, 0.0, [], [], [], False
    while not done:
        a = policy(obs, info, env, rng)
        obs, r, done, _, info = env.step(a)
        ret += r
        cost += info["cost"]
        stale.append(info["stale_fraction"])
        surf.append(info["surface"])
        comp.append(info["compromised"] / env.n)
    steps = env.horizon
    return {"return": ret, "cost_per_host_step": cost / env.n / steps,
            "stale": float(np.mean(stale)), "surface": float(np.mean(surf)),
            "compromised_frac": float(np.mean(comp))}


def evaluate(policy, graphs, attacker, seeds, horizon=HORIZON, budget=BUDGET_D):
    rows = []
    for g in graphs:
        for s in seeds:
            rows.append(run_episode(MTDEnv(g, attacker, horizon, seed=s), policy, s))
    out = {}
    for key in rows[0]:
        vals = np.array([r[key] for r in rows], dtype=float)
        out[key] = (vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0)
    # fraction of episodes that respect the cost budget (constraint-satisfaction rate)
    out["budget_ok"] = (float(np.mean([r["cost_per_host_step"] <= budget for r in rows])), 0.0)
    return out


if __name__ == "__main__":
    # small demo split: graph seeds are disjoint across splits
    train_specs = [(k, n, 1000 + i) for i, (k, n) in enumerate(
        [(k, n) for k in ["enterprise", "random", "scale_free"] for n in (10, 20, 30, 40)])]
    test_specs = [(k, n, 5000 + i) for i, (k, n) in enumerate(
        [(k, n) for k in ["enterprise", "random", "scale_free"] for n in (15, 25, 35)])]
    make_manifest("manifest.json", {"train": train_specs, "test": test_specs})
    test_graphs = [make_graph(*s) for s in test_specs]
    seeds = range(5)

    for attacker in ["random", "greedy", "staged"]:
        print(f"\nAttacker: {attacker}  ({len(test_graphs)} test graphs x {len(list(seeds))} seeds)")
        print(f"{'policy':<10}{'return':>16}{'cost/host/step':>17}{'stale frac':>15}{'compr. frac':>15}{'budget ok':>11}")
        for name, pol in BASELINES.items():
            r = evaluate(pol, test_graphs, attacker, seeds)
            print(f"{name:<10}" + "".join(f"{r[k][0]:>9.3f}+/-{r[k][1]:>5.3f}"
                                           for k in ["return", "cost_per_host_step", "stale", "compromised_frac"])
                  + f"{r['budget_ok'][0]:>10.0%}")