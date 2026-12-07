"""Perfect-play (minimax) tools for Tic-Tac-Toe.

Used for two things:
  1. As a reference to measure how often the RL agent plays optimally.
  2. As an optional strong opponent.

Boards are tuples of length 9: 0 = empty, 1 = X, -1 = O (same as environment.py).
"""

import random
from functools import lru_cache

from environment import WIN_LINES


def winner(board):
    """Return 1 if X has three in a row, -1 if O has, otherwise 0."""
    for a, b, c in WIN_LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    return 0


def player_to_move(board):
    """X (1) always moves first, so equal counts means it is X's turn."""
    x = sum(1 for v in board if v == 1)
    o = sum(1 for v in board if v == -1)
    return 1 if x == o else -1


@lru_cache(maxsize=None)
def value(board, player):
    """Game value for `player` to move under perfect play: 1 win, 0 draw, -1 loss."""
    w = winner(board)
    if w != 0:
        return 1 if w == player else -1
    moves = [i for i, v in enumerate(board) if v == 0]
    if not moves:
        return 0
    best = -2
    for m in moves:
        nxt = board[:m] + (player,) + board[m + 1:]
        best = max(best, -value(nxt, -player))
    return best


def optimal_actions(board, player):
    """All moves that keep the best achievable result for `player`."""
    moves = [i for i, v in enumerate(board) if v == 0]
    scores = {}
    for m in moves:
        nxt = board[:m] + (player,) + board[m + 1:]
        scores[m] = -value(nxt, -player)
    best = max(scores.values())
    return [m for m, s in scores.items() if s == best]


def reachable_states():
    """Every non-terminal position reachable in a real game, as (board, player_to_move)."""
    start = (0,) * 9
    seen = {start}
    stack = [start]
    out = []
    while stack:
        board = stack.pop()
        if winner(board) != 0 or 0 not in board:
            continue
        player = player_to_move(board)
        out.append((board, player))
        for i, v in enumerate(board):
            if v == 0:
                nxt = board[:i] + (player,) + board[i + 1:]
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
    return out


class MinimaxPlayer:
    """Drop-in opponent with the same choose_action interface as the RL agent.

    mistake_prob: chance of playing a random legal move instead of an optimal one.
    """

    def __init__(self, mistake_prob=0.0, seed=None):
        self.mistake_prob = mistake_prob
        self.rng = random.Random(seed)

    def choose_action(self, state, legal_actions, player=1, explore=False):
        if self.mistake_prob > 0 and self.rng.random() < self.mistake_prob:
            return self.rng.choice(legal_actions)
        return self.rng.choice(optimal_actions(tuple(state), player))