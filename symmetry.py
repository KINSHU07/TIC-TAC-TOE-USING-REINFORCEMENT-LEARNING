"""Symmetry-aware Q-learning.

A Tic-Tac-Toe board has 8 symmetries (4 rotations x mirror). Positions that are
rotations/mirrors of each other are strategically identical, so the agent can
share one Q-value between them. This shrinks the Q-table by up to ~8x and
makes learning faster because every experience updates all equivalent positions.
"""

from functools import lru_cache

from agent import QLearningAgent

# new_board[i] = old_board[PERM[i]]
_ROTATE = (6, 3, 0, 7, 4, 1, 8, 5, 2)   # 90 degree rotation
_MIRROR = (2, 1, 0, 5, 4, 3, 8, 7, 6)   # left-right mirror


def _compose(p, q):
    """Apply p first, then q."""
    return tuple(p[q[i]] for i in range(9))


def _build_transforms():
    identity = tuple(range(9))
    group = {identity}
    frontier = [identity]
    while frontier:
        current = frontier.pop()
        for gen in (_ROTATE, _MIRROR):
            nxt = _compose(current, gen)
            if nxt not in group:
                group.add(nxt)
                frontier.append(nxt)
    transforms = []
    for perm in sorted(group):
        inverse = [0] * 9
        for new_index, old_index in enumerate(perm):
            inverse[old_index] = new_index
        transforms.append((perm, tuple(inverse)))
    return transforms


TRANSFORMS = _build_transforms()
assert len(TRANSFORMS) == 8


@lru_cache(maxsize=None)
def canonical(board, action):
    """Smallest (board, action) pair over all 8 symmetries of the position."""
    best = None
    for perm, inverse in TRANSFORMS:
        new_board = tuple(board[p] for p in perm)
        candidate = (new_board, inverse[action])
        if best is None or candidate < best:
            best = candidate
    return best


class SymmetricQLearningAgent(QLearningAgent):
    """Same learning rule as QLearningAgent, but states are merged by symmetry."""

    def _canon_key(self, state, action, player):
        return canonical(self._key(state, player), int(action))

    def q_value(self, state, action, player=1):
        return self.q.get(self._canon_key(state, action, player), 0.0)

    def update(self, state, action, reward, next_state, next_legal,
               player=1, done=False):
        key = self._canon_key(state, action, player)
        old = self.q.get(key, 0.0)
        if done or not next_legal:
            target = reward
        else:
            target = reward + self.gamma * max(
                self.q_value(next_state, a, player) for a in next_legal
            )
        self.q[key] = old + self.alpha * (target - old)