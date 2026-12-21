import os
import sys
import webview


def get_base_dir() -> str:
    """Returns PyInstaller bundle dir when frozen, otherwise this script's folder."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


BASE_DIR = get_base_dir()

if getattr(sys, "frozen", False):
    brainPath = os.path.join(BASE_DIR, "BRAIN")
else:
    brainPath = os.path.abspath(os.path.join(BASE_DIR, "..", "BRAIN"))

if brainPath not in sys.path:
    sys.path.insert(0, brainPath)

import atariU_interface
import mcts

# Only 19x19 ships a supervised [0, 1] checkpoint; 9x9 & 13x13 use calibrated V1_self_play_0 ([-1, +1])
RESCALE_VALUE_BOARDS = {19}


class AtariUAPI:
    def initGame(self, boardSize, komiValue):
        boardSize = int(boardSize)
        komiValue = float(komiValue)

        atariU_interface.BOARD_SIZE = boardSize
        atariU_interface.KOMI = komiValue
        atariU_interface.BOARD = atariU_interface.boards.Board(boardSize)
        atariU_interface.lastBOARD = atariU_interface.boards.Board(boardSize)
        atariU_interface.lastLastBOARD = atariU_interface.boards.Board(boardSize)
        atariU_interface.historical_moves = []
        mcts.setBoardSize(boardSize)
        return 1

    def _predict_for_mcts(self, x_input, cpp_board_size):
        policy_probs, val = atariU_interface.network_predictor(x_input, cpp_board_size)
        if cpp_board_size in RESCALE_VALUE_BOARDS:
            val = max(-1.0, min(1.0, 2.0 * val - 1.0))
        return (policy_probs, val)

    def reqMove(self, row, col, isHuman, color):
        row, col, isHuman, color = int(row), int(col), int(isHuman), int(color)

        if isHuman == 1:
            playColor = "b" if color == 1 else "w"
            try:
                # Human resignation
                if row == -3 and col == -3:
                    currentBoard = atariU_interface.board_to_list(atariU_interface.BOARD)
                    return [row, col, currentBoard, [], 0]

                # Human pass
                if row == -1 and col == -1:
                    atariU_interface.historical_moves.append([row, col, color])
                    atariU_interface.update_the_boards()
                    currentBoard = atariU_interface.board_to_list(atariU_interface.BOARD)
                    return [row, col, currentBoard, [], 0]

                opp_color = 1 if color == 2 else 2
                opp_color_before = atariU_interface.count_color(board=atariU_interface.BOARD, color=opp_color)

                # Test move on a copy so Ko faults never corrupt captured stones
                candidate = atariU_interface.BOARD.copy()
                candidate.play(row, col, playColor)

                if atariU_interface.board_to_list(candidate) == atariU_interface.board_to_list(atariU_interface.lastLastBOARD):
                    return [-2, -2, [], [], 0]

                atariU_interface.BOARD = candidate
                opp_color_after = atariU_interface.count_color(board=atariU_interface.BOARD, color=opp_color)

                atariU_interface.historical_moves.append([row, col, color])
                atariU_interface.update_the_boards()

                currentBoard = atariU_interface.board_to_list(atariU_interface.BOARD)
                return [row, col, currentBoard, [], int(opp_color_before - opp_color_after)]
            except Exception:
                return [-2, -2, [], [], 0]

        else:
            (moveRow, moveCol), puct_scores, child_visits = atariU_interface.runMCTS(
                board=atariU_interface.board_to_list(atariU_interface.BOARD),
                AI_Color=color,
                lastLastBoard=atariU_interface.board_to_list(atariU_interface.lastLastBOARD),
                historical_moves=atariU_interface.historical_moves,
                predictor_function=self._predict_for_mcts,
                allow_resign=False,
                add_noise=False,
            )

            # Resignation
            if moveRow == -3 and moveCol == -3:
                return [-3, -3, [], [], 0]

            # Legitimate pass move
            if moveRow == -1 and moveCol == -1:
                atariU_interface.historical_moves.append([moveRow, moveCol, color])
                atariU_interface.update_the_boards()
                currentBoard = atariU_interface.board_to_list(atariU_interface.BOARD)
                return [moveRow, moveCol, currentBoard, puct_scores, 0]

            # Standard coordinate move (with fallback to highest-visited legal move)
            playColor = "b" if color == 1 else "w"
            opp_color = 1 if color == 2 else 2
            board_size = atariU_interface.BOARD_SIZE

            candidates = []
            if 0 <= moveRow < board_size and 0 <= moveCol < board_size:
                candidates.append((moveRow, moveCol))
            ranked = sorted(range(len(child_visits)), key=lambda idx: child_visits[idx], reverse=True)
            for idx in ranked:
                if child_visits[idx] <= 0:
                    break
                if idx == board_size * board_size:
                    continue
                rc = (idx // board_size, idx % board_size)
                if rc not in candidates:
                    candidates.append(rc)

            for r, c in candidates:
                try:
                    opp_color_before = atariU_interface.count_color(board=atariU_interface.BOARD, color=opp_color)
                    candidate = atariU_interface.BOARD.copy()
                    candidate.play(r, c, playColor)
                    if atariU_interface.board_to_list(candidate) == atariU_interface.board_to_list(atariU_interface.lastLastBOARD):
                        continue
                    atariU_interface.BOARD = candidate
                    opp_color_after = atariU_interface.count_color(board=atariU_interface.BOARD, color=opp_color)
                    atariU_interface.historical_moves.append([r, c, color])
                    atariU_interface.update_the_boards()
                    currentBoard = atariU_interface.board_to_list(atariU_interface.BOARD)
                    return [r, c, currentBoard, puct_scores, int(opp_color_before - opp_color_after)]
                except Exception:
                    continue

            # Final fallback: pass cleanly rather than returning error
            atariU_interface.historical_moves.append([-1, -1, color])
            atariU_interface.update_the_boards()
            currentBoard = atariU_interface.board_to_list(atariU_interface.BOARD)
            return [-1, -1, currentBoard, puct_scores, 0]

    def getScore(self):
        try:
            return float(atariU_interface.get_score())
        except Exception:
            return 0.0


def resolve_ui_url() -> str:
    """Uses built dist/index.html when present (required for bundling), else Vite dev server."""
    dist_index = os.path.join(BASE_DIR, "dist", "index.html")
    if os.path.exists(dist_index):
        return dist_index
    return "http://localhost:5173"


if __name__ == "__main__":
    apiInstance = AtariUAPI()
    engineWindow = webview.create_window(
        title="AtariU",
        url=resolve_ui_url(),
        js_api=apiInstance,
        width=1200,
        height=850,
    )
    webview.start()
