"""Compare baseline Q-learning with symmetry-aware Q-learning.

Metric: OPTIMALITY SCORE = how often the agent's greedy move is a perfect-play
(minimax-optimal) move, measured over every reachable Tic-Tac-Toe position.
We also report the score on "critical" positions, where some legal moves are
mistakes, because those are the positions that actually separate good from bad play.

Usage:
    python compare.py --episodes 30000 --seeds 3
    python compare.py --episodes 30000 --seeds 3 --opponent mixed
"""

import argparse
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agent import QLearningAgent
from environment import TicTacToe
from minimax import optimal_actions, reachable_states
from symmetry import SymmetricQLearningAgent

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

AGENTS = {
    "baseline": QLearningAgent,
    "symmetric": SymmetricQLearningAgent,
}


def build_eval_set():
    items = []
    for board, player in reachable_states():
        legal = [i for i, v in enumerate(board) if v == 0]
        optimal = set(optimal_actions(board, player))
        critical = len(optimal) < len(legal)
        items.append((board, player, legal, optimal, critical))
    return items


def optimality_score(agent, items):
    """Return (score on all positions, score on critical positions)."""
    total = crit_total = 0.0
    n = crit_n = 0
    for board, player, legal, optimal, critical in items:
        values = [agent.q_value(board, a, player) for a in legal]
        best = max(values)
        greedy = {a for a, v in zip(legal, values) if abs(v - best) < 1e-12}
        # Expected chance of picking an optimal move when ties are broken randomly.
        p = len(greedy & optimal) / len(greedy)
        total += p
        n += 1
        if critical:
            crit_total += p
            crit_n += 1
    return total / n, crit_total / max(1, crit_n)


def opponent_move(mode, state, legal, player):
    if mode == "mixed" and random.random() < 0.5:
        return random.choice(optimal_actions(tuple(state), player))
    return random.choice(legal)


def train_agent(agent, episodes, opponent, eval_items, eval_every):
    env = TicTacToe()
    history = []
    for episode in range(1, episodes + 1):
        env.reset()
        learner = 1 if episode % 2 else -1
        current = 1
        transitions = []
        done = False
        result = 0

        while not done:
            state = env.state()
            legal = env.legal_actions()
            if current == learner:
                action = agent.choose_action(state, legal, player=learner, explore=True)
                next_state, done, result = env.step(action, current)
                transitions.append((state, action, next_state))
            else:
                action = opponent_move(opponent, state, legal, current)
                _, done, result = env.step(action, current)
            current *= -1

        reward = 1.0 if result == learner else (-1.0 if result == -learner else 0.0)
        for index in range(len(transitions) - 1, -1, -1):
            state, action, next_state = transitions[index]
            is_last = index == len(transitions) - 1
            if is_last:
                bootstrap, next_legal, step_reward = next_state, [], reward
            else:
                bootstrap = transitions[index + 1][0]
                next_legal = [a for a, v in enumerate(bootstrap) if v == 0]
                step_reward = 0.0
            agent.update(state, action, step_reward, bootstrap, next_legal,
                         player=learner, done=is_last)
        agent.decay_epsilon()

        if episode % eval_every == 0 or episode == episodes:
            score, critical = optimality_score(agent, eval_items)
            history.append((episode, score, critical, len(agent.q)))
    return history


def average(histories):
    """Average a list of per-seed histories with identical checkpoints."""
    rows = []
    for step in zip(*histories):
        episode = step[0][0]
        rows.append((
            episode,
            sum(h[1] for h in step) / len(step),
            sum(h[2] for h in step) / len(step),
            sum(h[3] for h in step) / len(step),
        ))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--opponent", choices=["random", "mixed"], default="random",
                        help="mixed = half of the opponent's moves are minimax-optimal")
    parser.add_argument("--epsilon-decay", type=float, default=0.9997)
    args = parser.parse_args()

    eval_items = build_eval_set()
    critical_count = sum(1 for item in eval_items if item[4])
    print(f"Evaluation set: {len(eval_items)} positions ({critical_count} critical)")

    results = {name: [] for name in AGENTS}
    last_agents = {}
    for seed in range(args.seeds):
        for name, cls in AGENTS.items():
            random.seed(seed)
            agent = cls(seed=seed, epsilon_decay=args.epsilon_decay)
            history = train_agent(agent, args.episodes, args.opponent,
                                  eval_items, args.eval_every)
            results[name].append(history)
            last_agents[name] = agent
            print(f"seed {seed} | {name:<9} | optimality {history[-1][1]:.3f} | "
                  f"critical {history[-1][2]:.3f} | Q-table {history[-1][3]} entries")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    last_agents["baseline"].save(MODEL_DIR / "q_table_baseline.pkl")
    last_agents["symmetric"].save(MODEL_DIR / "q_table_sym.pkl")

    averaged = {name: average(h) for name, h in results.items()}

    csv_path = OUTPUT_DIR / "compare_log.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "episode", "optimality", "optimality_critical", "q_table_size"])
        for name, rows in averaged.items():
            for row in rows:
                writer.writerow([name, *row])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    titles = ["Optimality score (all positions)",
              "Optimality score (critical positions)",
              "Q-table size (entries)"]
    for name, rows in averaged.items():
        xs = [r[0] for r in rows]
        for ax, idx in zip(axes, (1, 2, 3)):
            ax.plot(xs, [r[idx] for r in rows], label=name)
    for ax, title in zip(axes, titles):
        ax.set_title(title)
        ax.set_xlabel("Training episode")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(0, 1)
    fig.suptitle(f"Baseline vs symmetry-aware Q-learning "
                 f"(opponent: {args.opponent}, mean of {args.seeds} seeds)")
    fig.tight_layout()
    graph_path = OUTPUT_DIR / "compare_progress.png"
    fig.savefig(graph_path, dpi=160)
    plt.close(fig)

    print("\nFinal (mean over seeds)")
    print(f"{'agent':<10} {'optimality':>11} {'critical':>9} {'Q entries':>10}")
    for name, rows in averaged.items():
        _, score, critical, size = rows[-1]
        print(f"{name:<10} {score:>11.3f} {critical:>9.3f} {size:>10.0f}")
    print(f"\nSaved graph: {graph_path}")
    print(f"Saved log:   {csv_path}")
    print(f"Saved models in: {MODEL_DIR}")


if __name__ == "__main__":
    main()