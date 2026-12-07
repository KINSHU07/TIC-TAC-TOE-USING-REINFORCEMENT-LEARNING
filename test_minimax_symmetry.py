"""Tests for minimax.py and symmetry.py. Put this file in the tests/ folder."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import QLearningAgent
from minimax import optimal_actions, reachable_states, value
from symmetry import TRANSFORMS, SymmetricQLearningAgent, canonical


def test_empty_board_is_a_draw():
    assert value((0,) * 9, 1) == 0


def test_minimax_takes_immediate_win():
    board = (1, 1, 0,
             -1, -1, 0,
             0, 0, 0)  # X to move; cell 2 wins
    assert optimal_actions(board, 1) == [2]


def test_minimax_blocks_opponent_win():
    board = (1, 1, 0,
             0, -1, 0,
             0, 0, 0)  # O to move; must block at 2
    assert optimal_actions(board, -1) == [2]


def test_reachable_state_count():
    # 4520 non-terminal positions are reachable in Tic-Tac-Toe.
    assert len(reachable_states()) == 4520


def test_eight_symmetries():
    assert len(TRANSFORMS) == 8


def test_rotated_positions_share_a_canonical_form():
    assert canonical((1, 0, 0, 0, 0, 0, 0, 0, 0), 4) == \
           canonical((0, 0, 1, 0, 0, 0, 0, 0, 0), 4)
    assert canonical((1, 0, 0, 0, 0, 0, 0, 0, 0), 1) == \
           canonical((0, 0, 1, 0, 0, 0, 0, 0, 0), 1)


def test_symmetric_agent_shares_learning():
    corner = (1, 0, 0, 0, 0, 0, 0, 0, 0)
    other_corner = (0, 0, 1, 0, 0, 0, 0, 0, 0)

    sym = SymmetricQLearningAgent()
    sym.update(corner, 4, 1.0, corner, [], player=1, done=True)
    assert sym.q_value(other_corner, 4, player=1) > 0

    base = QLearningAgent()
    base.update(corner, 4, 1.0, corner, [], player=1, done=True)
    assert base.q_value(other_corner, 4, player=1) == 0