# GTP v2 (Go Text Protocol) wrapper for AtariU
# Works with the existing 5-argument mcts.runMCTS binary without modifying mcts.cpp.
import sys
from pathlib import Path

# CRITICAL FOR GTP:
# External Go tools read ONLY stdout for protocol replies. Any stray print() or
# library message on stdout corrupts the match. Reserve real stdout for GTP and
# redirect all normal Python print() calls to stderr before importing heavy libraries.
GTP_OUT = sys.stdout
sys.stdout = sys.stderr

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import argparse
import traceback
import torch
from sgfmill import ascii_boards, boards

import mcts
from atariU_architectures import AtariU_V0

# Standard Go column letters intentionally skip 'I' to avoid confusion with '1' or 'l'
GTP_COLS = "ABCDEFGHJKLMNOPQRST"

DEFAULT_MODELS = {
    9: BASE_DIR / "models_9x9" / "AtariU_9x9_V0_2_augmented_epochs.pt",
    13: BASE_DIR / "models_13x13" / "AtariU_13x13_V0_1_self_play.pt",
    19: BASE_DIR / "models_19x19" / "AtariU_19x19_V0_1_self_play.pt",
}


def log(msg: str) -> None:
    """Writes diagnostic messages strictly to stderr so GTP stdout stays clean."""
    sys.stderr.write(f"[AtariU-GTP] {msg}\n")
    sys.stderr.flush()


class AtariUGTPEngine:
    def __init__(
        self,
        model_paths: dict[int, Path],
        override_model_path: Path | None = None,
        engine_name: str = "AtariU",
        engine_version: str = "0.1",
        allow_resign: bool = True,
        rescale_value: bool = False,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_paths = model_paths
        self.override_model_path = override_model_path
        self.engine_name = engine_name
        self.engine_version = engine_version
        self.allow_resign = allow_resign
        self.rescale_value = rescale_value

        self.loaded_models: dict[int, torch.nn.Module] = {}
        self.board_size = 9
        self.komi = 7.5

        self.board = boards.Board(self.board_size)
        self.last_board = boards.Board(self.board_size)
        self.last_last_board = boards.Board(self.board_size)
        self.historical_moves: list[list[int]] = []

        self.commands = {
            "protocol_version": self.cmd_protocol_version,
            "name": self.cmd_name,
            "version": self.cmd_version,
            "known_command": self.cmd_known_command,
            "list_commands": self.cmd_list_commands,
            "quit": self.cmd_quit,
            "boardsize": self.cmd_boardsize,
            "clear_board": self.cmd_clear_board,
            "komi": self.cmd_komi,
            "play": self.cmd_play,
            "genmove": self.cmd_genmove,
            "undo": self.cmd_undo,
            "showboard": self.cmd_showboard,
            "final_score": self.cmd_final_score,
            "time_settings": self.cmd_noop,
            "time_left": self.cmd_noop,
            "kgs-time_settings": self.cmd_noop,
        }
        self.should_quit = False

        log(
            f"Initialized on device={self.device} | "
            f"allow_resign={self.allow_resign} | rescale_value={self.rescale_value}"
        )

    # -------------------- Model & Inference Helpers --------------------

    def get_model(self, size: int) -> torch.nn.Module:
        """Lazy-loads and caches the PyTorch model for the requested board size."""
        if size in self.loaded_models:
            return self.loaded_models[size]

        path = self.override_model_path if self.override_model_path is not None else self.model_paths.get(size)
        if path is None or not path.exists():
            raise FileNotFoundError(f"Checkpoint not found for {size}x{size}: {path}")

        log(f"Loading {size}x{size} checkpoint: {path}")
        model = AtariU_V0(input_shape=17, BOARD_SIZE=size).to(self.device)
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()

        self.loaded_models[size] = model
        return model

    def predict(self, x_input: list, cpp_board_size: int) -> tuple[list[float], float]:
        """Direct PyTorch predictor callback passed to mcts.runMCTS."""
        try:
            if cpp_board_size != self.board_size:
                raise RuntimeError(
                    f"C++ MCTS returned board_size={cpp_board_size}, expected {self.board_size}"
                )
            model = self.get_model(self.board_size)
            input_tensor = (
                torch.tensor(x_input, dtype=torch.float32)
                .reshape(1, 17, self.board_size, self.board_size)
                .to(self.device)
            )
            with torch.inference_mode():
                policy_logits, value_logit = model(input_tensor)
            policy_probs = torch.softmax(policy_logits, dim=1).squeeze(0).tolist()
            val = float(value_logit.item())
            if self.rescale_value:
                # Maps supervised [0, 1] value output linearly to [-1, +1] for zero-sum MCTS
                val = max(-1.0, min(1.0, 2.0 * val - 1.0))
            return (policy_probs, val)
        except Exception as exc:
            log(f"Inference error: {exc}\n{traceback.format_exc()}")
            return ([0.0] * (self.board_size * self.board_size + 1), 0.0)

    # -------------------- Board & Coordinate Helpers --------------------

    def reset_board_state(self) -> None:
        self.board = boards.Board(self.board_size)
        self.last_board = boards.Board(self.board_size)
        self.last_last_board = boards.Board(self.board_size)
        self.historical_moves = []
        if hasattr(mcts, "setBoardSize"):
            mcts.setBoardSize(self.board_size)

    def board_to_list(self, board_obj: boards.Board) -> list[int]:
        flat = []
        for r in range(self.board_size):
            for c in range(self.board_size):
                cell = board_obj.get(r, c)
                if cell is None:
                    flat.append(0)
                elif cell == "w":
                    flat.append(2)
                else:
                    flat.append(1)
        return flat

    @staticmethod
    def parse_color(color_str: str) -> int:
        c = color_str.strip().lower()
        if c in ("b", "black"):
            return 1
        if c in ("w", "white"):
            return 2
        raise ValueError(f"invalid color: {color_str}")

    def parse_vertex(self, vertex_str: str) -> tuple[int, int] | str:
        """Converts GTP vertex (e.g. 'D4', 'pass', 'resign') to (row, col) or special string."""
        v = vertex_str.strip().upper()
        if v == "PASS":
            return (-1, -1)
        if v == "RESIGN":
            return "resign"
        if len(v) < 2 or v[0] not in GTP_COLS[: self.board_size]:
            raise ValueError(f"invalid vertex: {vertex_str}")
        col = GTP_COLS.index(v[0])
        try:
            row = int(v[1:]) - 1
        except ValueError as exc:
            raise ValueError(f"invalid vertex: {vertex_str}") from exc
        if not (0 <= row < self.board_size and 0 <= col < self.board_size):
            raise ValueError(f"vertex out of range: {vertex_str}")
        return (row, col)

    def coord_to_gtp(self, row: int, col: int) -> str:
        if row == -1 and col == -1:
            return "pass"
        return f"{GTP_COLS[col]}{row + 1}"

    def try_apply_move(self, row: int, col: int, color: int, enforce_ko: bool = True) -> bool:
        """Attempts to play (row, col) or pass (-1, -1) on self.board and updates history."""
        if row == -1 and col == -1:
            self.historical_moves.append([-1, -1, color])
            self.last_last_board = self.last_board.copy()
            self.last_board = self.board.copy()
            return True

        if not (0 <= row < self.board_size and 0 <= col < self.board_size):
            return False

        play_char = "b" if color == 1 else "w"
        candidate = self.board.copy()
        try:
            candidate.play(row, col, play_char)
        except ValueError:
            return False

        if enforce_ko and self.board_to_list(candidate) == self.board_to_list(self.last_last_board):
            return False

        self.board = candidate
        self.historical_moves.append([row, col, color])
        self.last_last_board = self.last_board.copy()
        self.last_board = self.board.copy()
        return True

    # -------------------- GTP Command Handlers --------------------

    def cmd_protocol_version(self, args: list[str]) -> str:
        return "2"

    def cmd_name(self, args: list[str]) -> str:
        return self.engine_name

    def cmd_version(self, args: list[str]) -> str:
        return self.engine_version

    def cmd_known_command(self, args: list[str]) -> str:
        if not args:
            return "false"
        return "true" if args[0].lower() in self.commands else "false"

    def cmd_list_commands(self, args: list[str]) -> str:
        return "\n".join(sorted(self.commands.keys()))

    def cmd_quit(self, args: list[str]) -> str:
        self.should_quit = True
        return ""

    def cmd_noop(self, args: list[str]) -> str:
        return ""

    def cmd_boardsize(self, args: list[str]) -> str:
        if len(args) != 1:
            raise ValueError("boardsize requires 1 argument")
        size = int(args[0])
        if size not in (9, 13, 19):
            raise ValueError(f"unsupported boardsize {size} (supported: 9, 13, 19)")
        self.board_size = size
        self.reset_board_state()
        # Validate checkpoint loads cleanly right away
        self.get_model(size)
        return ""

    def cmd_clear_board(self, args: list[str]) -> str:
        self.reset_board_state()
        return ""

    def cmd_komi(self, args: list[str]) -> str:
        if len(args) != 1:
            raise ValueError("komi requires 1 argument")
        self.komi = float(args[0])
        return ""

    def cmd_play(self, args: list[str]) -> str:
        if len(args) != 2:
            raise ValueError("play requires 2 arguments: <color> <vertex>")
        color = self.parse_color(args[0])
        parsed = self.parse_vertex(args[1])
        if parsed == "resign":
            return ""
        row, col = parsed
        # External referee owns Ko rules, so accept valid sgfmill moves without rejecting superko quirks
        if not self.try_apply_move(row, col, color, enforce_ko=False):
            raise ValueError(f"illegal move: {args[0]} {args[1]}")
        return ""

    def cmd_genmove(self, args: list[str]) -> str:
        if len(args) != 1:
            raise ValueError("genmove requires 1 argument: <color>")
        color = self.parse_color(args[0])

        # Ensure the model for current board size is loaded before MCTS calls predict()
        self.get_model(self.board_size)

        ((move_row, move_col), _puct_scores, child_visits) = mcts.runMCTS(
            board=self.board_to_list(self.board),
            AI_Color=color,
            lastLastBoard=self.board_to_list(self.last_last_board),
            historical_moves=self.historical_moves,
            predictor_function=self.predict,
        )

        # Resignation signal from mcts.cpp
        resign_suppressed = False
        if move_row == -3 or move_col == -3:
            if self.allow_resign:
                return "resign"
            resign_suppressed = True

        # Error signal from mcts.cpp -> fall back to highest-visited legal move or pass
        if move_row == -2 or move_col == -2:
            resign_suppressed = True

        # If MCTS returned a normal move (not suppressed resignation), try it directly
        if not resign_suppressed:
            if move_row == -1 and move_col == -1:
                self.try_apply_move(-1, -1, color, enforce_ko=False)
                return "pass"
            if self.try_apply_move(move_row, move_col, color, enforce_ko=True):
                return self.coord_to_gtp(move_row, move_col)

        # Safety fallback: pick highest-visited legal move from child_visits so we never forfeit
        ranked_indices = sorted(range(len(child_visits)), key=lambda idx: child_visits[idx], reverse=True)
        for idx in ranked_indices:
            if child_visits[idx] <= 0:
                break
            if idx == self.board_size * self.board_size:
                self.try_apply_move(-1, -1, color, enforce_ko=False)
                return "pass"
            r, c = idx // self.board_size, idx % self.board_size
            if self.try_apply_move(r, c, color, enforce_ko=True):
                return self.coord_to_gtp(r, c)

        # Final fallback: pass
        self.try_apply_move(-1, -1, color, enforce_ko=False)
        return "pass"

    def cmd_undo(self, args: list[str]) -> str:
        if not self.historical_moves:
            raise ValueError("cannot undo: no moves played")
        remaining = self.historical_moves[:-1]
        self.reset_board_state()
        for r, c, col in remaining:
            self.try_apply_move(r, c, col, enforce_ko=False)
        return ""

    def cmd_showboard(self, args: list[str]) -> str:
        return "\n" + ascii_boards.render_board(self.board)

    def cmd_final_score(self, args: list[str]) -> str:
        score = float(self.board.area_score()) - self.komi
        if score > 0:
            return f"B+{score:.1f}"
        if score < 0:
            return f"W+{-score:.1f}"
        return "0"

    # -------------------- GTP Protocol Loop --------------------

    @staticmethod
    def write_response(cmd_id: str, ok: bool, payload: str) -> None:
        prefix = "=" if ok else "?"
        if payload:
            out = f"{prefix}{cmd_id} {payload}\n\n"
        else:
            out = f"{prefix}{cmd_id}\n\n"
        GTP_OUT.write(out)
        GTP_OUT.flush()

    def handle_line(self, raw_line: str) -> None:
        # Strip comments (# ...) and control characters per GTP v2 spec
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            return

        tokens = line.split()
        cmd_id = ""
        if tokens[0].isdigit():
            cmd_id = tokens[0]
            tokens = tokens[1:]
            if not tokens:
                return

        cmd_name = tokens[0].lower()
        cmd_args = tokens[1:]

        handler = self.commands.get(cmd_name)
        if handler is None:
            self.write_response(cmd_id, False, "unknown command")
            return

        try:
            result = handler(cmd_args)
            self.write_response(cmd_id, True, result)
        except Exception as exc:
            self.write_response(cmd_id, False, str(exc))

    def run(self) -> None:
        for raw_line in sys.stdin:
            self.handle_line(raw_line)
            if self.should_quit:
                break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GTP v2 interface for AtariU Go engine")
    parser.add_argument("--model", type=str, default=None, help="Explicit .pt checkpoint path to use for the active board size")
    parser.add_argument("--model-9x9", type=str, default=str(DEFAULT_MODELS[9]), help="Default 9x9 checkpoint path")
    parser.add_argument("--model-13x13", type=str, default=str(DEFAULT_MODELS[13]), help="Default 13x13 checkpoint path")
    parser.add_argument("--model-19x19", type=str, default=str(DEFAULT_MODELS[19]), help="Default 19x19 checkpoint path")
    parser.add_argument("--name", type=str, default=None, help="Custom engine name reported by GTP 'name'")
    parser.add_argument("--no-resign", action="store_true", help="Prevent engine from resigning (plays highest-visited move instead)")
    parser.add_argument(
        "--rescale-value",
        action="store_true",
        help="Maps supervised [0, 1] value outputs to [-1, +1] via 2*v - 1",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    override_path = Path(cli.model).resolve() if cli.model else None
    model_map = {
        9: Path(cli.model_9x9).resolve(),
        13: Path(cli.model_13x13).resolve(),
        19: Path(cli.model_19x19).resolve(),
    }
    display_name = cli.name
    if display_name is None:
        display_name = f"AtariU ({override_path.stem})" if override_path else "AtariU"

    engine = AtariUGTPEngine(
        model_paths=model_map,
        override_model_path=override_path,
        engine_name=display_name,
        allow_resign=not cli.no_resign,
        rescale_value=cli.rescale_value,
    )
    engine.run()
