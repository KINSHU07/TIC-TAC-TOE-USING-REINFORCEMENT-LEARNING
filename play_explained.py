"""Play Tic-Tac-Toe in the terminal against the agent; it explains every move.

Usage:
    python play_explained.py                       # symmetry-aware agent from compare.py
    python play_explained.py --agent base          # baseline agent from train.py
    python play_explained.py --model path/to.pkl --agent sym
"""

import argparse
from pathlib import Path

from agent import QLearningAgent
from environment import TicTacToe
from explain import explain_move
from symmetry import SymmetricQLearningAgent

ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS = {
    "sym": ROOT / "models" / "q_table_sym.pkl",
    "base": ROOT / "models" / "q_table.pkl",
}
MARK = {1: "X", -1: "O"}


def render(board):
    rows = []
    for r in range(3):
        rows.append(" | ".join(MARK.get(int(board[3 * r + c]), str(3 * r + c))
                               for c in range(3)))
    return "\n---------\n".join(rows)


def load_agent(kind, model_path):
    path = Path(model_path) if model_path else DEFAULT_MODELS[kind]
    if not path.exists():
        hint = "python compare.py" if kind == "sym" else "python train.py"
        raise SystemExit(f"Model not found: {path}\nCreate it first with: {hint}")
    cls = SymmetricQLearningAgent if kind == "sym" else QLearningAgent
    return cls.load(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["sym", "base"], default="sym")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    agent = load_agent(args.agent, args.model)

    choice = ""
    while choice not in ("X", "O"):
        choice = input("Play as X (moves first) or O? ").strip().upper()
    human = 1 if choice == "X" else -1
    ai = -human

    env = TicTacToe()
    current = 1
    print("\nEnter a cell number (0-8) to move.\n")

    while not env.done:
        print(render(env.board), "\n")
        legal = env.legal_actions()
        if current == human:
            raw = input(f"Your move ({MARK[human]}): ").strip()
            if not raw.isdigit() or int(raw) not in legal:
                print("Invalid move, try again.\n")
                continue
            env.step(int(raw), human)
        else:
            info = explain_move(agent, env.state(), legal, ai)
            env.step(info["action"], ai)
            print(info["text"], "\n")
        current *= -1

    print(render(env.board), "\n")
    if env.winner == human:
        print("You win!")
    elif env.winner == ai:
        print("The agent wins!")
    else:
        print("It's a draw.")


if __name__ == "__main__":
    main()