"""
gnn_agent.py - Topology-agnostic GNN policy trained with Lagrangian PPO (paper Section IV).

Components (paper equation numbers):
  * shared per-node GRU memory                         (Eq. 13)
  * GraphSAGE message passing (mean aggregation)       (Eq. 14)
  * entity-level action head + no-op head + masking    (Eqs. 16-17)
  * two critics V_r, V_c on the graph readout
  * PPO clipped objective with combined advantage A_r - lambda * A_c   (Eq. 18)
  * dual ascent on the Lagrange multiplier lambda      (Eq. 19)

Written in plain PyTorch (no PyTorch Geometric needed). Needs: torch, numpy, networkx,
and mtd_sim.py in the same folder.

    pip install torch numpy networkx
    python gnn_agent.py                      # small demo run
    python gnn_agent.py --iters 300 --episodes 16 --budget 0.01

NOTE: written without being able to run PyTorch in my environment (syntax-checked only).
If it errors, paste the traceback and it can be fixed quickly.

Simplifications versus the paper (state them in your write-up):
  * GraphSAGE only (GAT is not implemented yet).
  * Reward is divided by |V| during training so that different network sizes have a
    similar scale. Evaluation reports the raw, unscaled return.
  * Cost is normalised as C(a_t) / (|V| * d), so the constraint becomes mean cost <= 1.
    This is the same constraint as Eq. 7 in rescaled units, and uses the undiscounted
    per-step average instead of a discounted sum.
  * No per-topology retrained upper bound yet (needed for S-bar and T-bar).
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from mtd_sim import MTDEnv, make_graph, evaluate, BASELINES, BUDGET_D

ATTACKERS = ["random", "greedy", "staged"]
NEG = -1e9


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def to_edge_index(ei_np):
    """Undirected edge list (2, E) -> both directions as a LongTensor."""
    ei = torch.as_tensor(np.asarray(ei_np), dtype=torch.long).reshape(2, -1)
    return torch.cat([ei, ei.flip(0)], dim=1)


class SAGELayer(nn.Module):
    """h_v' = relu(W1 h_v + W2 mean_{u in N(v)} h_u)   (Eq. 14)"""

    def __init__(self, d):
        super().__init__()
        self.w_self = nn.Linear(d, d)
        self.w_neigh = nn.Linear(d, d, bias=False)

    def forward(self, h, ei):
        n = h.shape[0]
        src, dst = ei[0], ei[1]
        agg = torch.zeros_like(h).index_add_(0, dst, h[src])
        deg = torch.bincount(dst, minlength=n).clamp(min=1).unsqueeze(1).to(h.dtype)
        return torch.relu(self.w_self(h) + self.w_neigh(agg / deg))


class MTDPolicy(nn.Module):
    def __init__(self, in_dim=4, mem_dim=64, hid=128, layers=3, n_types=3, use_memory=True):
        super().__init__()
        self.mem_dim, self.hid, self.n_types, self.use_memory = mem_dim, hid, n_types, use_memory
        self.gru = nn.GRUCell(in_dim, mem_dim)                    # shared across hosts (Eq. 13)
        self.proj = nn.Linear(mem_dim, hid)
        self.sage = nn.ModuleList([SAGELayer(hid) for _ in range(layers)])
        g_dim = 2 * hid                                           # mean ++ max readout
        self.node_head = nn.Sequential(nn.Linear(hid + g_dim, hid), nn.ReLU(),
                                       nn.Linear(hid, n_types))   # f_m (Eq. 16)
        self.noop_head = nn.Sequential(nn.Linear(g_dim, 64), nn.ReLU(), nn.Linear(64, 1))  # f_noop
        self.v_r = nn.Sequential(nn.Linear(g_dim, 64), nn.ReLU(), nn.Linear(64, 1))
        self.v_c = nn.Sequential(nn.Linear(g_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def init_memory(self, n):
        return torch.zeros(n, self.mem_dim)

    def step(self, x, mem, ei, mask):
        """x: (n, 4); mem: (n, mem_dim); ei: (2, E); mask: (1 + 3n,) bool.
        Returns masked logits (1 + 3n,), reward value, cost value, new memory."""
        n = x.shape[0]
        mem_in = mem if self.use_memory else torch.zeros_like(mem)
        new_mem = self.gru(x, mem_in)
        h = torch.relu(self.proj(new_mem))
        for layer in self.sage:
            h = layer(h, ei)
        g = torch.cat([h.mean(0), h.max(0).values])               # graph readout g_t
        node_in = torch.cat([h, g.unsqueeze(0).expand(n, -1)], dim=1)
        node_logits = self.node_head(node_in)                     # (n, 3)
        flat = node_logits.t().reshape(-1)                        # index m*n + v
        logits = torch.cat([self.noop_head(g), flat])             # [no-op, (m, v) ...]
        logits = logits.masked_fill(~mask, NEG)                   # Eq. 17
        return logits, self.v_r(g).squeeze(), self.v_c(g).squeeze(), new_mem


# ----------------------------------------------------------------------------
# Rollouts
# ----------------------------------------------------------------------------
def rollout(policy, env, seed, budget):
    obs, info = env.reset(seed=seed)
    n = env.n
    ei = to_edge_index(env.edge_index)
    mem = policy.init_memory(n)
    ep = {"x": [], "mask": [], "a": [], "logp": [], "vr": [], "vc": [],
          "r": [], "r_raw": [], "c": [], "ei": ei}
    done = False
    while not done:
        x = torch.as_tensor(obs["x"])
        mask = torch.as_tensor(info["action_mask"], dtype=torch.bool)
        with torch.no_grad():
            logits, vr, vc, mem = policy.step(x, mem, ei, mask)
            dist = Categorical(logits=logits)
            a = dist.sample()
            logp = dist.log_prob(a)
        obs, r, done, _, info = env.step(int(a))
        ep["x"].append(x); ep["mask"].append(mask); ep["a"].append(a)
        ep["logp"].append(logp); ep["vr"].append(float(vr)); ep["vc"].append(float(vc))
        ep["r_raw"].append(float(r))
        ep["r"].append(float(r) / n)                              # size-normalised reward
        ep["c"].append(info["cost"] / n / budget)                 # cost in units of the budget
    return ep


def gae(rew, val, gamma, lam):
    T = len(rew)
    adv, last = np.zeros(T), 0.0
    for t in reversed(range(T)):
        nxt = val[t + 1] if t + 1 < T else 0.0
        delta = rew[t] + gamma * nxt - val[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + np.array(val)


def replay(policy, ep):
    """Re-run an episode with gradients (recurrent memory needs the whole sequence)."""
    mem = policy.init_memory(ep["x"][0].shape[0])
    logits, vrs, vcs = [], [], []
    for t in range(len(ep["x"])):
        lg, vr, vc, mem = policy.step(ep["x"][t], mem, ep["ei"], ep["mask"][t])
        logits.append(lg); vrs.append(vr); vcs.append(vc)
    return torch.stack(logits), torch.stack(vrs), torch.stack(vcs)


# ----------------------------------------------------------------------------
# Lagrangian PPO
# ----------------------------------------------------------------------------
def ppo_update(policy, opt, eps, lam, args):
    # advantages for reward and cost, combined as A = A_r - lambda * A_c
    for ep in eps:
        ep["adv_r"], ep["ret_r"] = gae(ep["r"], ep["vr"], args.gamma, args.gae_lambda)
        ep["adv_c"], ep["ret_c"] = gae(ep["c"], ep["vc"], args.gamma, args.gae_lambda)
        ep["adv"] = ep["adv_r"] - lam * ep["adv_c"]
    all_adv = np.concatenate([ep["adv"] for ep in eps])
    mu, sd = all_adv.mean(), all_adv.std() + 1e-8
    for ep in eps:
        ep["adv"] = (ep["adv"] - mu) / sd

    for _ in range(args.epochs):
        opt.zero_grad()
        for ep in eps:
            logits, vr, vc = replay(policy, ep)
            dist = Categorical(logits=logits)
            a = torch.stack(ep["a"])
            logp = dist.log_prob(a)
            logp_old = torch.stack(ep["logp"])
            xi = torch.exp(logp - logp_old)                         # probability ratio
            adv = torch.as_tensor(ep["adv"], dtype=torch.float32)
            pg = -torch.min(xi * adv, torch.clamp(xi, 1 - args.clip, 1 + args.clip) * adv).mean()
            lv = ((vr - torch.as_tensor(ep["ret_r"], dtype=torch.float32)) ** 2).mean() \
                + ((vc - torch.as_tensor(ep["ret_c"], dtype=torch.float32)) ** 2).mean()
            ent = dist.entropy().mean()
            loss = (pg + 0.5 * lv - args.ent_coef * ent) / len(eps)
            loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        opt.step()


def make_specs(kinds, n_range, count, seed_base, rng):
    return [(str(rng.choice(kinds)), int(rng.integers(n_range[0], n_range[1] + 1)), seed_base + i)
            for i in range(count)]


def train(args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    policy = MTDPolicy(use_memory=not args.no_memory)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    lam = 0.0
    train_specs = make_specs(["enterprise", "random"], (10, 40), args.train_graphs, 1000, rng)
    cache = {}
    for it in range(1, args.iters + 1):
        eps = []
        for _ in range(args.episodes):
            spec = train_specs[int(rng.integers(len(train_specs)))]
            if spec not in cache:
                cache[spec] = make_graph(*spec)
            env = MTDEnv(cache[spec], str(rng.choice(ATTACKERS)), seed=int(rng.integers(1_000_000)))
            eps.append(rollout(policy, env, int(rng.integers(1_000_000)), args.budget))
        ppo_update(policy, opt, eps, lam, args)
        jc = float(np.mean([np.mean(ep["c"]) for ep in eps]))       # 1.0 == exactly at budget
        lam = max(0.0, lam + args.lr_lambda * (jc - 1.0))            # dual ascent (Eq. 19)
        if it % args.log_every == 0 or it == 1:
            ret = np.mean([np.sum(ep["r_raw"]) for ep in eps])
            print(f"iter {it:4d} | raw return {ret:9.1f} | cost/budget {jc:5.2f} | lambda {lam:5.3f}")
    torch.save(policy.state_dict(), "gnn_policy.pt")
    return policy


# ----------------------------------------------------------------------------
# Zero-shot evaluation (frozen policy, graphs never seen in training)
# ----------------------------------------------------------------------------
def gnn_policy_fn(model):
    state = {"mem": None, "ei": None}

    def pol(obs, info, env, rng):
        if env.t == 0 or state["mem"] is None:                      # new episode
            state["mem"] = model.init_memory(env.n)
            state["ei"] = to_edge_index(env.edge_index)
        x = torch.as_tensor(obs["x"])
        mask = torch.as_tensor(info["action_mask"], dtype=torch.bool)
        with torch.no_grad():
            logits, _, _, state["mem"] = model.step(x, state["mem"], state["ei"], mask)
        return int(torch.argmax(logits))
    return pol


def zero_shot_eval(policy, args):
    policy.eval()
    rng = np.random.default_rng(12345)
    splits = {  # graph seeds are disjoint from training (1000+)
        "test (same family, 10-40 hosts)": [make_graph(*s) for s in make_specs(["enterprise", "random"], (10, 40), 8, 5000, rng)],
        "size (60-100 hosts)":             [make_graph(*s) for s in make_specs(["enterprise", "random"], (60, 100), 4, 7000, rng)],
        "ood (scale-free, 60-100 hosts)":  [make_graph(*s) for s in make_specs(["scale_free"], (60, 100), 4, 9000, rng)],
    }
    pols = dict(BASELINES)
    pols["gnn_ppo"] = gnn_policy_fn(policy)
    seeds = range(args.eval_seeds)
    for split, graphs in splits.items():
        for att in ATTACKERS:
            print(f"\n[{split}] attacker={att}  ({len(graphs)} graphs x {args.eval_seeds} seeds)")
            print(f"{'policy':<10}{'return':>20}{'cost/host/step':>17}{'budget ok':>11}")
            for name, pol in pols.items():
                r = evaluate(pol, graphs, att, seeds, horizon=100, budget=args.budget)
                print(f"{name:<10}{r['return'][0]:>11.1f} +/-{r['return'][1]:>6.1f}"
                      f"{r['cost_per_host_step'][0]:>17.4f}{r['budget_ok'][0]:>10.0%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--episodes", type=int, default=8, help="episodes (topologies) per PPO iteration")
    p.add_argument("--train_graphs", type=int, default=60, help="paper design: 800")
    p.add_argument("--budget", type=float, default=BUDGET_D, help="per-host per-step cost budget d")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr_lambda", type=float, default=0.05)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--no_memory", action="store_true", help="ablation: remove recurrent memory")
    p.add_argument("--eval_seeds", type=int, default=3)
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    model = train(args)
    zero_shot_eval(model, args)
