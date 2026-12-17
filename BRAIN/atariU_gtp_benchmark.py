# Automated multi-board GTP benchmark runner for AtariU
# Sweeps all .pt checkpoints across models_9x9, models_13x13, and models_19x19
# against any external GTP v2 opponent (e.g. GNU Go 3.8 or KataGo) in one run.
import csv
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import torch
from sgfmill import sgf
from tqdm import tqdm

from atariU_architectures import AtariU_V0

try:
    import winsound
except ImportError:
    winsound = None

BASE_DIR = Path(__file__).resolve().parent
GTP_SCRIPT = BASE_DIR / "atariU_gtp.py"
GTP_COLS = "ABCDEFGHJKLMNOPQRST"

# ===================== GLOBAL CONFIGURATION =====================
BOARD_SIZES = [9, 13, 19]

OPPONENT_CMD = [
    "wsl", "gnugo",
    "--mode", "gtp",
    "--chinese-rules",
    "--level", "10",
    "--quiet",
]
OPPONENT_LABEL = "GNU_Go_L10"

# Even numbers keep Black/White sides strictly balanced for every model
GAMES_PER_MODEL = {9: 4, 13: 4, 19: 2}
KOMI_MAP = {9: 6.5, 13: 7.5, 19: 7.5}
MAX_MOVES_MAP = {9: 160, 13: 300, 19: 500}

ALLOW_ATARIU_RESIGN = False     # False passes --no-resign to atariU_gtp.py
RESCALE_SUPERVISED_VALUE = True # Passes --rescale-value (2*v - 1) ONLY for supervised models
SKIP_EXACT_DUPLICATES = True    # Skips identical cloned .pt files within a folder
SAVE_SGF = True                 # Saves playable .sgf game logs to outputs/gtp_sgf/
# ================================================================


def natural_sort_key(filename: str) -> list:
    parts = re.split(r"(\d+)", filename)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def is_rl_checkpoint(filename: str) -> bool:
    """Returns True for RL-trained checkpoints (*_self_play_<iter>.pt), False for supervised ones."""
    return bool(re.search(r"_self_play_\d+\.pt$", filename))


def gtp_to_sgf_coord(vertex: str, board_size: int) -> tuple[int, int] | None:
    v = vertex.strip().upper()
    if v in ("PASS", "RESIGN"):
        return None
    col = GTP_COLS.index(v[0])
    row = int(v[1:]) - 1
    if 0 <= row < board_size and 0 <= col < board_size:
        return (row, col)
    return None


class GTPProcess:
    """Manages a persistent GTP v2 engine subprocess over stdin/stdout with deadlock-safe stderr draining."""

    def __init__(self, cmd: list[str], name: str):
        self.cmd = cmd
        self.name = name
        self.stderr_tail: deque[str] = deque(maxlen=25)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(BASE_DIR),
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr_tail.append(line.rstrip())

    def send(self, command: str) -> tuple[bool, str]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        if self.proc.poll() is not None:
            tail = "\n".join(self.stderr_tail)
            raise RuntimeError(f"{self.name} exited unexpectedly (code={self.proc.returncode}).\n{tail}")

        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

        # Skip leading blank lines until status line ('=' or '?')
        first_line = ""
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                tail = "\n".join(self.stderr_tail)
                raise RuntimeError(f"{self.name} closed stdout during '{command}'.\n{tail}")
            if line.strip():
                first_line = line.rstrip("\r\n")
                break

        ok = first_line.startswith("=")
        if not (first_line.startswith("=") or first_line.startswith("?")):
            tail = "\n".join(self.stderr_tail)
            raise RuntimeError(f"{self.name} sent invalid GTP header '{first_line}' for '{command}'.\n{tail}")

        # Strip '=' or '?' and optional numeric GTP id
        body = first_line[1:].lstrip()
        payload_lines = [body] if body else []

        # Read remaining lines until GTP double-newline terminator (empty line)
        while True:
            line = self.proc.stdout.readline()
            if line == "" or line.strip() == "":
                break
            payload_lines.append(line.rstrip("\r\n"))

        return ok, "\n".join(payload_lines).strip()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2)
                except Exception:
                    self.proc.kill()


def parse_score_winner(score_str: str) -> tuple[str | None, str]:
    """Parses GTP final_score (e.g. 'B+12.5', 'W+R', '0') into ('B'|'W'|'D'|None, clean_str)."""
    s = score_str.strip().upper()
    if not s:
        return None, "unknown"
    if s.startswith("B+"):
        return "B", s
    if s.startswith("W+"):
        return "W", s
    if s in ("0", "DRAW", "JIGO"):
        return "D", "0"
    return None, s


def save_game_sgf(
    path: Path,
    board_size: int,
    komi: float,
    black_name: str,
    white_name: str,
    result_str: str,
    moves: list[tuple[str, str]],
) -> None:
    game = sgf.Sgf_game(size=board_size)
    root = game.get_root()
    root.set("KM", komi)
    root.set("PB", black_name)
    root.set("PW", white_name)
    root.set("RE", result_str)

    for color_char, vertex in moves:
        node = game.extend_main_sequence()
        coord = gtp_to_sgf_coord(vertex, board_size)
        node.set_move(color_char.lower(), coord)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(game.serialise())


def play_gtp_game(
    atariu: GTPProcess,
    opponent: GTPProcess,
    board_size: int,
    komi: float,
    atariu_color: str,
    max_moves: int,
) -> tuple[str, str, list[tuple[str, str]]]:
    """
    Plays one full game via GTP between AtariU and the external opponent.
    Returns (outcome_for_atariu: 'W'|'L'|'D', result_str, moves_list).
    """
    for eng in (atariu, opponent):
        ok_bs, err_bs = eng.send(f"boardsize {board_size}")
        if not ok_bs:
            raise RuntimeError(f"{eng.name} rejected 'boardsize {board_size}': {err_bs}")
        ok_cb, err_cb = eng.send("clear_board")
        if not ok_cb:
            raise RuntimeError(f"{eng.name} rejected 'clear_board': {err_cb}")
        eng.send(f"komi {komi}")

    engines = {
        atariu_color: atariu,
        ("W" if atariu_color == "B" else "B"): opponent,
    }

    moves: list[tuple[str, str]] = []
    turn = "B"
    pass_count = 0
    winner_color: str | None = None
    result_str = "unknown"

    for _ in range(max_moves):
        active = engines[turn]
        other_color = "W" if turn == "B" else "B"
        other = engines[other_color]

        ok_gen, move = active.send(f"genmove {turn}")
        if not ok_gen or not move:
            winner_color = other_color
            result_str = f"{winner_color}+F"
            break

        move_clean = move.strip()
        move_lower = move_clean.lower()

        if move_lower == "resign":
            winner_color = other_color
            result_str = f"{winner_color}+R"
            break

        moves.append((turn, move_clean))

        if move_lower == "pass":
            pass_count += 1
            other.send(f"play {turn} pass")
            if pass_count >= 2:
                break
        else:
            pass_count = 0
            ok_play, _err_play = other.send(f"play {turn} {move_clean}")
            if not ok_play:
                # Active engine generated a move rejected as illegal by opponent
                winner_color = other_color
                result_str = f"{winner_color}+F"
                break

        turn = other_color

    if winner_color is None:
        # Prefer external opponent's final_score (GNU Go resolves dead stones accurately)
        ok_sc, sc_text = opponent.send("final_score")
        parsed_w, parsed_str = parse_score_winner(sc_text) if ok_sc else (None, "")
        if parsed_w is None:
            ok_sc2, sc_text2 = atariu.send("final_score")
            parsed_w, parsed_str = parse_score_winner(sc_text2) if ok_sc2 else ("D", "0")
        winner_color = parsed_w
        result_str = parsed_str

    if winner_color == "D":
        return "D", result_str, moves
    return ("W" if winner_color == atariu_color else "L"), result_str, moves


def discover_models_for_board(board_size: int) -> tuple[list[Path], list[tuple[str, str]]]:
    """
    Validates every .pt file in models_{N}x{N} on CPU and optionally detects exact clones.
    Returns (valid_unique_paths, skipped_entries[(filename, reason)]).
    """
    model_dir = BASE_DIR / f"models_{board_size}x{board_size}"
    if not model_dir.exists():
        return [], [(str(model_dir.name), "directory not found")]

    candidates = sorted(
        [f for f in os.listdir(model_dir) if f.endswith(".pt")],
        key=natural_sort_key,
    )
    probe = AtariU_V0(input_shape=17, BOARD_SIZE=board_size)
    valid_paths: list[Path] = []
    seen_sds: list[tuple[str, dict]] = []
    skipped: list[tuple[str, str]] = []

    for fname in candidates:
        fpath = model_dir / fname
        try:
            sd = torch.load(fpath, map_location="cpu", weights_only=True)
            probe.load_state_dict(sd)
        except Exception as exc:
            skipped.append((fname, f"load failed: {exc}"))
            continue

        if SKIP_EXACT_DUPLICATES:
            dup_of = None
            for prev_name, prev_sd in seen_sds:
                if all(torch.equal(prev_sd[k], sd[k]) for k in prev_sd):
                    dup_of = prev_name
                    break
            if dup_of is not None:
                skipped.append((fname, f"exact duplicate of {dup_of}"))
                continue
            seen_sds.append((fname, sd))

        valid_paths.append(fpath)

    del probe
    seen_sds.clear()
    return valid_paths, skipped


def write_outputs(records: list[dict], skipped_by_board: dict[int, list[tuple[str, str]]], elapsed_sec: float) -> str:
    out_dir = BASE_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"gtp_benchmark_all_vs_{OPPONENT_LABEL}.csv"
    txt_path = out_dir / f"gtp_benchmark_all_vs_{OPPONENT_LABEL}.txt"

    fieldnames = [
        "board_size", "model_file", "value_scale", "opponent", "games",
        "wins", "losses", "draws", "win_pct",
        "black_wins", "black_games", "white_wins", "white_games",
        "avg_sec_per_game", "results_detail",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    lines = [
        f"================ AtariU MULTI-BOARD GTP BENCHMARK vs {OPPONENT_LABEL} ================",
        f"Board Sizes: {BOARD_SIZES} | Allow Resign: {ALLOW_ATARIU_RESIGN} | "
        f"Rescale Supervised: {RESCALE_SUPERVISED_VALUE} | Elapsed: {elapsed_sec / 60:.1f} min",
        "",
    ]

    for size in BOARD_SIZES:
        sub = [r for r in records if r["board_size"] == size]
        lines.append(f"--- {size}x{size} LEADERBOARD (Komi {KOMI_MAP.get(size, 7.5)}) ---")
        if sub:
            sub_sorted = sorted(sub, key=lambda r: (r["win_pct"], r["wins"]), reverse=True)
            name_w = max(len(r["model_file"]) for r in sub_sorted) + 2
            header = (
                f"{'Rank':<6}{'Model File':<{name_w}}{'Scale':<7}{'W-L-D':<10}{'Win %':<9}"
                f"{'Black':<9}{'White':<9}{'Sec/G':>7}  Results"
            )
            lines.append(header)
            lines.append("-" * len(header))
            for rank, r in enumerate(sub_sorted, start=1):
                wld = f"{r['wins']}-{r['losses']}-{r['draws']}"
                b_str = f"{r['black_wins']}/{r['black_games']}"
                w_str = f"{r['white_wins']}/{r['white_games']}"
                lines.append(
                    f"{rank:<6}{r['model_file']:<{name_w}}{r['value_scale']:<7}{wld:<10}{r['win_pct']:<9.1f}"
                    f"{b_str:<9}{w_str:<9}{r['avg_sec_per_game']:>7.1f}  {r['results_detail']}"
                )
        else:
            lines.append("  (No completed models)")

        for skipped_name, reason in skipped_by_board.get(size, []):
            lines.append(f"  [SKIPPED] {skipped_name}: {reason}")
        lines.append("")

    report = "\n".join(lines)
    txt_path.write_text(report, encoding="utf-8")
    return report


def verify_opponent_binary() -> None:
    exe = OPPONENT_CMD[0]
    if not Path(exe).exists() and shutil.which(exe) is None:
        raise FileNotFoundError(
            f"External GTP opponent not found: '{exe}'.\n"
            "Update OPPONENT_CMD at the top of atariU_gtp_benchmark.py to point to your gnugo.exe (or KataGo) binary."
        )


def main() -> None:
    if not GTP_SCRIPT.exists():
        raise FileNotFoundError(f"Missing {GTP_SCRIPT}. Save atariU_gtp.py in BRAIN/ first.")
    verify_opponent_binary()

    # Pre-scan all board folders up front so you see the exact workload before it starts
    plan: dict[int, list[Path]] = {}
    skipped_by_board: dict[int, list[tuple[str, str]]] = {}
    total_games = 0

    print(f"Scanning models for board sizes {BOARD_SIZES} against {OPPONENT_LABEL}...")
    for size in BOARD_SIZES:
        valid_paths, skipped = discover_models_for_board(size)
        plan[size] = valid_paths
        skipped_by_board[size] = skipped
        gpm = GAMES_PER_MODEL.get(size, 2)
        total_games += len(valid_paths) * gpm
        print(f"  {size}x{size}: {len(valid_paths)} unique models x {gpm} games = {len(valid_paths) * gpm} games (skipped {len(skipped)})")
        for s_name, reason in skipped:
            print(f"    - skipped {s_name} ({reason})")

    if total_games == 0:
        raise RuntimeError("No valid models found across the configured BOARD_SIZES.")

    print(f"\nTotal scheduled games: {total_games}\n")

    records: list[dict] = []
    start_all = time.time()
    pbar = tqdm(total=total_games, desc="All-Boards GTP Benchmark", unit="game")

    # Keep one external opponent process running across the whole sweep
    opponent = GTPProcess(OPPONENT_CMD, name=OPPONENT_LABEL)
    try:
        for size in BOARD_SIZES:
            komi = KOMI_MAP.get(size, 7.5)
            max_moves = MAX_MOVES_MAP.get(size, int(size * size * 1.8))
            gpm = GAMES_PER_MODEL.get(size, 2)

            for model_path in plan[size]:
                use_rescale = RESCALE_SUPERVISED_VALUE and (not is_rl_checkpoint(model_path.name))
                value_scale_tag = "2v-1" if use_rescale else "raw"

                atariu_cmd = [sys.executable, str(GTP_SCRIPT), "--model", str(model_path)]
                if not ALLOW_ATARIU_RESIGN:
                    atariu_cmd.append("--no-resign")
                if use_rescale:
                    atariu_cmd.append("--rescale-value")

                atariu = GTPProcess(atariu_cmd, name=model_path.stem)
                wins = losses = draws = 0
                b_wins = b_games = w_wins = w_games = 0
                details: list[str] = []
                t0 = time.time()

                try:
                    for g in range(gpm):
                        atariu_color = "B" if g % 2 == 0 else "W"
                        outcome, res_str, moves = play_gtp_game(
                            atariu=atariu,
                            opponent=opponent,
                            board_size=size,
                            komi=komi,
                            atariu_color=atariu_color,
                            max_moves=max_moves,
                        )
                        if atariu_color == "B":
                            b_games += 1
                        else:
                            w_games += 1

                        if outcome == "W":
                            wins += 1
                            if atariu_color == "B":
                                b_wins += 1
                            else:
                                w_wins += 1
                        elif outcome == "L":
                            losses += 1
                        else:
                            draws += 1

                        details.append(f"{atariu_color}:{res_str}")

                        if SAVE_SGF:
                            sgf_file = (
                                BASE_DIR
                                / "outputs"
                                / "gtp_sgf"
                                / f"{size}x{size}"
                                / f"{model_path.stem}_vs_{OPPONENT_LABEL}_g{g + 1}_{atariu_color}.sgf"
                            )
                            b_name = model_path.stem if atariu_color == "B" else OPPONENT_LABEL
                            w_name = OPPONENT_LABEL if atariu_color == "B" else model_path.stem
                            save_game_sgf(sgf_file, size, komi, b_name, w_name, res_str, moves)

                        pbar.update(1)
                finally:
                    atariu.close()

                elapsed_model = time.time() - t0
                win_pct = 100.0 * (wins + 0.5 * draws) / gpm if gpm > 0 else 0.0
                records.append({
                    "board_size": size,
                    "model_file": model_path.name,
                    "value_scale": value_scale_tag,
                    "opponent": OPPONENT_LABEL,
                    "games": gpm,
                    "wins": wins,
                    "losses": losses,
                    "draws": draws,
                    "win_pct": round(win_pct, 1),
                    "black_wins": b_wins,
                    "black_games": b_games,
                    "white_wins": w_wins,
                    "white_games": w_games,
                    "avg_sec_per_game": round(elapsed_model / gpm, 1),
                    "results_detail": " ".join(details),
                })

                tqdm.write(
                    f"  [{size}x{size}] {model_path.name} [{value_scale_tag}]: "
                    f"{wins}-{losses}-{draws} ({win_pct:.1f}%) | {' '.join(details)}"
                )
                # Flush partial results to disk after every checkpoint
                write_outputs(records, skipped_by_board, time.time() - start_all)
    finally:
        pbar.close()
        opponent.close()

    final_report = write_outputs(records, skipped_by_board, time.time() - start_all)
    print("\n" + final_report)
    print(f"Saved summary to: {BASE_DIR / 'outputs' / f'gtp_benchmark_all_vs_{OPPONENT_LABEL}.txt'}")

    if winsound is not None:
        winsound.Beep(1000, 1000)


if __name__ == "__main__":
    main()
