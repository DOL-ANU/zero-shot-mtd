import csv
from mtd_sim import make_graph, evaluate, BASELINES


test_splits = {
    "unseen same-size graphs": [
        make_graph("enterprise", 20, seed=5000),
        make_graph("random", 20, seed=5001),
    ],

    "larger unseen graphs": [
        make_graph("enterprise", 40, seed=6000),
        make_graph("random", 40, seed=6001),
    ],

    "unseen scale-free graphs": [
        make_graph("scale_free", 20, seed=7000),
        make_graph("scale_free", 40, seed=7001),
    ],
}

seeds = range(3)
attackers = ["random", "greedy", "staged"]

results_file = open("baseline_results.csv", "w", newline="")

writer = csv.writer(results_file)

writer.writerow([
    "split",
    "attacker",
    "policy",
    "return",
    "return_std",
    "attack_surface",
    "attack_surface_std",
    "compromised",
    "compromised_std",
    "stale_knowledge",
    "stale_knowledge_std",
    "cost_per_host",
    "cost_per_host_std",
    "cost_per_host_step",
    "cost_per_host_step_std",
    "budget_ok"
])

for attacker in attackers:
    for split_name, test_graphs in test_splits.items():
        print("=" * 60)
        print(f"{split_name} | attacker={attacker}")
        print("=" * 60)

        for name, policy in BASELINES.items():
            result = evaluate(
                policy=policy,
                graphs=test_graphs,
                attacker=attacker,
                seeds=seeds,
                horizon=30,
                budget=0.01
            )
            writer.writerow([
                split_name,
                attacker,
                name,
                result["return"][0], result["return"][1],
                result["surface"][0], result["surface"][1],
                result["compromised"][0], result["compromised"][1],
                result["stale"][0], result["stale"][1],
                result["cost_per_host"][0], result["cost_per_host"][1],
                result["cost_per_host_step"][0], result["cost_per_host_step"][1],
                result["budget_ok"][0]
            ])

            print(f"{name}")
            print(f"  Return:          {result['return'][0]:.2f} +/- {result['return'][1]:.2f}")
            print(f"  Attack surface:  {result['surface'][0]:.3f} +/- {result['surface'][1]:.3f}")
            print(f"  Compromised:     {result['compromised'][0]:.2f} +/- {result['compromised'][1]:.2f}")
            print(f"  Stale knowledge: {result['stale'][0]:.3f} +/- {result['stale'][1]:.3f}")
            print(f"  Cost/host/step:  {result['cost_per_host_step'][0]:.4f} +/- {result['cost_per_host_step'][1]:.4f}")
            print(f"  Budget satisfied: {result['budget_ok'][0]:.0%}")
            print()

results_file.close()
print("Saved results to baseline_results.csv")
