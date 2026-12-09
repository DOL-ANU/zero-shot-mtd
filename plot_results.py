"""Create report-ready plots from baseline_results.csv."""
import csv
import os
from collections import defaultdict

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


rows = []
with open("baseline_results.csv", newline="") as f:
    rows.extend(csv.DictReader(f))

if not rows:
    raise SystemExit("baseline_results.csv is empty; run compare_policies.py first")

groups = defaultdict(list)
for row in rows:
    groups[(row["attacker"], row["split"])].append(row)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

for (attacker, split), group in groups.items():
    policies = [r["policy"] for r in group]
    surfaces = [float(r["attack_surface"]) for r in group]
    costs = [float(r["cost_per_host_step"]) for r in group]
    axes[0].plot(costs, surfaces, marker="o", label=f"{attacker} / {split}")

axes[0].set_xlabel("Movement cost per host per step")
axes[0].set_ylabel("Mean attack surface")
axes[0].set_title("Security versus movement cost")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=6, ncol=2, loc="best")

staged = [
    r for r in rows
    if r["attacker"] == "staged" and r["split"] == "unseen same-size graphs"
]
policies = [r["policy"] for r in staged]
surfaces = [float(r["attack_surface"]) for r in staged]
axes[1].bar(policies, surfaces, color=["#777777", "#4c78a8", "#f2a541", "#e45756"])
axes[1].set_ylabel("Mean attack surface")
axes[1].set_title("Baseline comparison: staged attacker")
axes[1].tick_params(axis="x", rotation=25)
axes[1].grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig("baseline_results.png", dpi=200)
print("Saved baseline_results.png")
