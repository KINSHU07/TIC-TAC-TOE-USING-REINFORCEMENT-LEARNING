"""Explainable moves: turn the agent's Q-values into a plain-language reason."""

from environment import WIN_LINES
from minimax import optimal_actions

CELL_NAMES = [
    "top-left", "top-middle", "top-right",
    "middle-left", "center", "middle-right",
    "bottom-left", "bottom-middle", "bottom-right",
]
MARK = {1: "X", -1: "O"}


def _completes_line(board, action, player):
    b = list(board)
    b[action] = player
    return any(b[x] == b[y] == b[z] == player for x, y, z in WIN_LINES)


def _threats_created(board, action, player):
    """Number of lines that become 'two of mine + one empty' after this move."""
    b = list(board)
    b[action] = player
    count = 0
    for line in WIN_LINES:
        if action not in line:
            continue
        vals = [b[i] for i in line]
        if vals.count(player) == 2 and vals.count(0) == 1:
            count += 1
    return count


def format_q_board(board, q_values):
    """3x3 text grid: Q-value for empty cells, the mark for occupied cells."""
    rows = []
    for r in range(3):
        cells = []
        for c in range(3):
            i = 3 * r + c
            if board[i] != 0:
                cells.append(f"  {MARK[board[i]]}  ")
            else:
                cells.append(f"{q_values[i]:+.2f}")
        rows.append(" | ".join(cells))
    return "\n-------------------------\n".join(rows)


def explain_move(agent, state, legal, player, action=None):
    """Return a dict with the chosen action, its reasons and a printable text."""
    state = tuple(state)
    q = {a: agent.q_value(state, a, player) for a in legal}
    if action is None:
        action = agent.choose_action(state, legal, player=player)

    reasons = []
    opponent = -player

    if _completes_line(state, action, player):
        reasons.append("completes three in a row, so it wins immediately")
    elif _completes_line(state, action, opponent):
        reasons.append(f"blocks {MARK[opponent]}'s immediate winning move")
    else:
        threats = _threats_created(state, action, player)
        if threats >= 2:
            reasons.append("creates a fork: two winning threats at once")
        elif threats == 1:
            reasons.append("creates a winning threat the opponent must answer")

    if action == 4:
        reasons.append("takes the center, which sits on four winning lines")
    elif action in (0, 2, 6, 8):
        reasons.append("takes a corner, which sits on three winning lines")
    elif not reasons:
        reasons.append("takes an edge square, a lower-value position")

    others = sorted((v for a, v in q.items() if a != action), reverse=True)
    if others:
        margin = q[action] - others[0]
        confidence = f"Q = {q[action]:+.2f}, ahead of the next-best move by {margin:.2f}"
    else:
        confidence = f"Q = {q[action]:+.2f} (only legal move)"

    best = optimal_actions(state, player)
    if action in best:
        verdict = "optimal (matches perfect play)"
    else:
        names = ", ".join(CELL_NAMES[a] for a in best)
        verdict = f"not optimal, perfect play would choose: {names}"

    lines = [f"{MARK[player]} plays {CELL_NAMES[action]} (cell {action}).", "Why:"]
    lines += [f"  - {r}" for r in reasons]
    lines += [f"Confidence: {confidence}", f"Minimax check: {verdict}",
              "Q-values the agent saw:", format_q_board(state, q)]

    return {
        "action": action,
        "q_values": q,
        "reasons": reasons,
        "optimal": action in best,
        "text": "\n".join(lines),
    }