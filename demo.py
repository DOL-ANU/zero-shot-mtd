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

# Run the attacker for 10 steps while applying MTD actions
print("Running attacker without active MTD defense")
print()

for step in range(10):
    previous_knowledge = env.k.copy()
    previous_compromised = env.z.copy()

    # Apply an IP shuffle every 3 steps
    action = 0
    action_name = "No defender action"
    target_host = None

    if step % 3 == 0:
        valid_actions = np.where(info["action_mask"])[0]
        valid_mtd_actions = valid_actions[valid_actions != 0]

        if len(valid_mtd_actions) > 0:
            action = int(valid_mtd_actions[0])

            decoded_action = env.decode(action)
            movement_type, target_host = decoded_action

            action_name = f"{movement_type} on host {target_host}"

    obs, reward, done, truncated, info = env.step(action)

    newly_known = np.where(
        (env.k == 1) & (previous_knowledge == 0)
    )[0]

    newly_compromised = np.where(
        (env.z == 1) & (previous_compromised == 0)
    )[0]

    print(f"Step {step + 1}")
    print(f"  Defender action: {action_name}")
    print(f"  Newly discovered hosts: {newly_known.tolist()}")
    print(f"  Newly compromised hosts: {newly_compromised.tolist()}")
    print(f"  Total compromised: {info['compromised']}")
    print(f"  Attack surface: {info['surface']:.3f}")
    print(f"  Stale knowledge fraction: {info['stale_fraction']:.3f}")
    print(f"  Movement cost: {info['cost']:.3f}")
    print()

    # Draw the final network state
final_colors = []

for host in graph.nodes:
    if env.z[host] == 1:
        # Red = compromised
        final_colors.append("red")
    elif env.k[host] == 1:
        # Yellow = known to the attacker
        final_colors.append("gold")
    else:
        # Light gray = unknown and not compromised
        final_colors.append("lightgray")

plt.figure(figsize=(10, 7))

nx.draw_networkx_edges(
    graph,
    positions,
    alpha=0.4
)

nx.draw_networkx_nodes(
    graph,
    positions,
    node_color=final_colors,
    node_size=600
)

nx.draw_networkx_labels(
    graph,
    positions,
    font_size=8
)

plt.title("Final Network State After Attacker and MTD Actions")
plt.axis("off")
plt.tight_layout()
plt.show()