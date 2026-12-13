# Zero-Shot Moving Target Defense

## Project goal

This project explores whether a topology-aware Graph Neural Network (GNN) policy can choose moving-target defense (MTD) actions on computer networks it did not see during training. The simulator models an attacker that scans hosts, learns network information, and may compromise vulnerable hosts. A defender can apply actions such as IP shuffling, port hopping, and service migration, each with a different movement cost and chance of invalidating attacker knowledge.

The research question is whether a learned policy can reduce attacker exposure on unseen network topologies while respecting a movement-cost budget.

## Work completed so far

- Built a reproducible network generator for enterprise, random, and scale-free graphs, with synthetic host vulnerability and criticality attributes.
- Implemented attacker knowledge, probabilistic scanning and compromise, noisy alerts, MTD actions, movement costs, action masks, and time-based incident recovery.
- Added four reference policies: static, periodic, random, and alert-threshold.
- Added a GNN policy using GraphSAGE message passing, per-host recurrent memory, and constrained PPO training. The updated training script also includes behavior-cloning initialization and validation checkpoints.
- Evaluated baseline policies on unseen graph seeds, larger graphs, and scale-free graphs. Results are written to `baseline_results.csv` and can be plotted with `plot_results.py`.
- Built a short visual demonstration of network state before and after attacker and defender actions.

This is a simulation prototype. Vulnerability and criticality values are synthetic, and the environment does not model a deployed network.

## Setup

Python 3.10 or newer is recommended. Install the packages for the simulator, visual demo, and GNN:

```bash
python -m pip install numpy networkx matplotlib torch
```

On Windows, use `py` instead of `python` if that is the configured Python launcher. If PyTorch installation fails, select the appropriate command for the system at [pytorch.org](https://pytorch.org/get-started/locally/).

The optional flat PPO experiment in `train_ppo.py` additionally requires:

```bash
python -m pip install gymnasium stable-baselines3
```

## Run the project

### Interactive simulator demonstration

```bash
python demo.py
```

This runs a fixed 20-host example and prints discovery, compromise, attack-surface, stale-knowledge, and movement-cost information. The final graph colors compromised hosts red, attacker-known hosts gold, and other hosts gray. Its defender is a scripted IP-shuffle schedule, not the trained GNN.

### Baseline evaluation and plot

```bash
python compare_policies.py
python plot_results.py
```

The baseline evaluation uses three attacker behaviors (`random`, `greedy`, and `staged`), three test groups (unseen same-size, larger, and scale-free graphs), two graphs per group, and three episode seeds. It reports means and standard deviations over those runs. It overwrites `baseline_results.csv`; the plot command reads that file and writes `baseline_results.png`.

The movement budget is currently `0.01` cost per host per step. `budget_ok` is the fraction of evaluated episodes that meet that limit. Read security metrics together with cost and budget compliance.

### Evaluate a saved GNN checkpoint

```bash
python gnn_agent_fixed.py --eval_only gnn_policy.pt --eval_seeds 3
```

### Train the GNN

A short command to confirm the training and evaluation pipeline runs:

```bash
python gnn_agent_fixed.py --iters 1 --episodes 1 --train_graphs 2 --eval_seeds 1 --log_every 1
```

This one-iteration run is only a smoke test and does not establish policy performance. A longer, still modest experiment is:

```bash
python gnn_agent_fixed.py --iters 20 --episodes 4 --train_graphs 20 --eval_seeds 3 --log_every 5
```

The updated script has substantial default settings (400 iterations and 16 episodes per iteration), so use explicit settings for a short run. It saves `best.pt`, `last.pt`, and the selected output checkpoint (`gnn_policy.pt` by default).

## Results so far

In the checked-in baseline evaluation, the alert-threshold policy produced the lowest mean attack surface among the four baselines in each tested attacker/topology-split combination. It also spent more movement cost: it exceeded the `0.01` budget in the same-size split and met it in only about half the scale-free cases. This illustrates the security-cost tradeoff; it does not show that the threshold policy is best under every constraint.

The saved GNN runs do not yet establish a consistent improvement over baselines. Its behavior and budget use vary across training seeds, and at least one saved run selected no actions, matching the static policy. Treat GNN results as preliminary until a controlled multi-seed evaluation demonstrates consistent gains under the same test graphs, attackers, horizon, and budget.

## Future improvements

1. Run more independent GNN training seeds and report mean, variation, and budget compliance alongside baseline metrics.
2. Tune the constrained training so the learned policy acts when useful while meeting the movement budget.
3. Add ablations for graph message passing, recurrent memory, and the behavior-cloning initialization.
4. Expand the evaluation set and keep graph seeds disjoint across training, validation, and testing.
5. Add confidence intervals and clearer plots for attack surface, compromise, and movement cost.
6. Compare simulator assumptions with the report and document parameter sensitivity, including scan, exploit, recovery, and movement-cost settings.

## Main files

- `mtd_sim.py` — active simulator, policies, and evaluation metrics.
- `demo.py` — visual walkthrough.
- `compare_policies.py` and `plot_results.py` — baseline experiments and plot generation.
- `gnn_agent_fixed.py` — updated GNN training and evaluation script.
- `gnn_agent.py` — earlier GNN implementation.
- `mtd_sim_updated.py` — alternate simulator version; current experiment scripts import `mtd_sim.py`.
- `train_ppo.py` — optional flat PPO comparison, separate from the GNN experiments.
