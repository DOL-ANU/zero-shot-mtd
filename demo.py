import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from mtd_sim import make_graph, MTDEnv


# Create one 20-host enterprise network
graph = make_graph(
    kind="enterprise",
    n=20,
    seed=123
)

# Create the simulation environment
env = MTDEnv(
    graph=graph,
    attacker="staged",
    horizon=30,
    seed=1
)

obs, info = env.reset(seed=1)

print("Created enterprise network")
print(f"Hosts: {env.n}")
print(f"Edges: {graph.number_of_edges()}")
print(f"Initial attack surface: {env.surface():.3f}")
print()

# Draw the initial topology
plt.figure(figsize=(10, 7))

positions = nx.spring_layout(graph, seed=123)

nx.draw_networkx_edges(
    graph,
    positions,
    alpha=0.4
)

nx.draw_networkx_nodes(
    graph,
    positions,
    node_color="lightgray",
    node_size=600
)

nx.draw_networkx_labels(
    graph,
    positions,
    font_size=8
)

plt.title("Initial 20-Host Enterprise Network")
plt.axis("off")
plt.tight_layout()
plt.show()

# Run the attacker for 10 steps without applying MTD
print("Running attacker without active MTD defense")
print()

for step in range(10):
    previous_knowledge = env.k.copy()
    previous_compromised = env.z.copy()

    # Action 0 means no defender action
    obs, reward, done, truncated, info = env.step(0)

    newly_known = np.where(
        (env.k == 1) & (previous_knowledge == 0)
    )[0]

    newly_compromised = np.where(
        (env.z == 1) & (previous_compromised == 0)
    )[0]

    print(f"Step {step + 1}")
    print(f"  Newly discovered hosts: {newly_known.tolist()}")
    print(f"  Newly compromised hosts: {newly_compromised.tolist()}")
    print(f"  Total compromised: {info['compromised']}")
    print(f"  Attack surface: {info['surface']:.3f}")
    print(f"  Stale knowledge fraction: {info['stale_fraction']:.3f}")
    print()