# Round-robin evaluation arena for all .pt checkpoints in models_{BOARD_SIZE}x{BOARD_SIZE}
import csv
import math
import os
import random
import re
import time
from pathlib import Path

import torch
from sgfmill import boards
from tqdm import tqdm

from atariU_architectures import AtariU_V0
from helper_functions import network_predictor
from mcts import runMCTS

try:
    import winsound
except ImportError:
    winsound = None

# ===================== GLOBAL CONFIGURATION =====================
BOARD_SIZE = 13
KOMI = 7.5
GAMES_PER_PAIR = 4          # Keep even so each model plays half as Black and half as White
EXPLORE_MOVES_MAP = {9: 4, 13: 6, 19: 8}
MAX_MOVES_MAP = {9: 160, 13: 300, 19: 550}
device = "cuda" if torch.cuda.is_available() else "cpu"
# ================================================================


def natural_sort_key(filename: str) -> list:
    """Sorts filenames numerically (e.g., _2.pt before _11.pt)."""
    parts = re.split(r"(\d+)", filename)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def short_model_label(filename: str, board_size: int) -> str:
    """Strips common AtariU_{N}x{N}_ prefix and .pt suffix for cleaner display."""
    name = filename[:-3] if filename.endswith(".pt") else filename
    prefix = f"AtariU_{board_size}x{board_size}_"
    return name[len(prefix):] if name.startswith(prefix) else name


def board_to_list(board: boards.Board, board_size: int) -> list:
    """Converts an sgfmill Board into the flat int list expected by runMCTS."""
    flat = []
    for row in range(board_size):
        for col in range(board_size):
            item = board.get(row, col)
            if item is None:
                flat.append(0)
            elif item == "w":
                flat.append(2)
            else:
                flat.append(1)
    return flat


def select_opening_move(
    default_row: int,
    default_col: int,
    child_visits: list,
    board_size: int,
) -> tuple[int, int]:
    """Samples proportionally to MCTS visits among the top 3 visited moves for opening variety."""
    visited = [(idx, v) for idx, v in enumerate(child_visits) if v > 0]
    if not visited:
        return default_row, default_col

    top_k = sorted(visited, key=lambda x: x[1], reverse=True)[:3]
    indices = [idx for idx, _ in top_k]
    weights = [v for _, v in top_k]
    chosen_idx = random.choices(indices, weights=weights, k=1)[0]

    if chosen_idx == board_size * board_size:
        return -1, -1
    return chosen_idx // board_size, chosen_idx % board_size


def play_match_game(
    model_black: torch.nn.Module,
    model_white: torch.nn.Module,
    board_size: int,
) -> int:
    """Plays one full game between model_black (1) and model_white (2). Returns winner (1 or 2)."""
    board = boards.Board(board_size)
    last_board = boards.Board(board_size)
    last_last_board = boards.Board(board_size)
    historical_moves = []

    explore_moves = EXPLORE_MOVES_MAP.get(board_size, 6)
    max_moves = MAX_MOVES_MAP.get(board_size, int(board_size * board_size * 1.8))

    color = 1  # 1 = Black, 2 = White
    pass_count = 0
    move_cnt = 0
    winner = -1

    while move_cnt < max_moves:
        active_model = model_black if color == 1 else model_white

        def bound_predictor(x_input, cpp_board_size):
            if cpp_board_size != board_size:
                raise RuntimeError(
                    f"MCTS binary returned board_size={cpp_board_size}, "
                    f"but arena BOARD_SIZE={board_size}. "
                    f"Recompile mcts for {board_size}x{board_size} before running."
                )
            return network_predictor(x_input, cpp_board_size, override_model=active_model)

        ((raw_row, raw_col), _puct_scores, child_visits) = runMCTS(
            board=board_to_list(board, board_size),
            AI_Color=color,
            lastLastBoard=board_to_list(last_last_board, board_size),
            historical_moves=historical_moves,
            predictor_function=bound_predictor,
        )

        # Resignation
        if raw_row == -3 or raw_col == -3:
            winner = color ^ 3
            break

        # Invalid/error code from C++ -> treat as pass
        if raw_row == -2 or raw_col == -2:
            move_row, move_col = -1, -1
        elif move_cnt < explore_moves:
            move_row, move_col = select_opening_move(raw_row, raw_col, child_visits, board_size)
        else:
            move_row, move_col = raw_row, raw_col

        play_color = "b" if color == 1 else "w"
        played_on_board = False

        if 0 <= move_row < board_size and 0 <= move_col < board_size:
            try:
                board.play(move_row, move_col, play_color)
                played_on_board = True
            except ValueError:
                # Fallback to raw MCTS greedy move if sampled opening move hits a ko/suicide edge case
                if 0 <= raw_row < board_size and 0 <= raw_col < board_size:
                    try:
                        board.play(raw_row, raw_col, play_color)
                        move_row, move_col = raw_row, raw_col
                        played_on_board = True
                    except ValueError:
                        move_row, move_col = -1, -1
                else:
                    move_row, move_col = -1, -1

        if played_on_board:
            pass_count = 0
        else:
            move_row, move_col = -1, -1
            pass_count += 1

        historical_moves.append([move_row, move_col, color])

        if pass_count >= 2:
            break

        last_last_board = last_board.copy()
        last_board = board.copy()
        color ^= 3
        move_cnt += 1

    if winner == -1:
        score = float(board.area_score()) - KOMI
        winner = 1 if score > 0 else 2

    return winner


def compute_bradley_terry_elo(
    wins: list[list[int]],
    num_models: int,
    reg: float = 0.25,
    max_iter: int = 1000,
    tol: float = 1e-8,
) -> list[float]:
    """
    Computes regularized Maximum Likelihood Elo ratings via the Bradley-Terry MM algorithm.
    Anchors model 0 at 1000.0 Elo so later checkpoints directly show +Delta Elo progress.
    """
    strengths = [1.0] * num_models
    for _ in range(max_iter):
        new_strengths = [1.0] * num_models
        max_change = 0.0
        for i in range(num_models):
            total_wins = sum(wins[i][j] for j in range(num_models) if j != i)
            denom = (2.0 * reg) / (strengths[i] + 1.0)
            for j in range(num_models):
                if i == j:
                    continue
                n_ij = wins[i][j] + wins[j][i]
                if n_ij > 0:
                    denom += n_ij / (strengths[i] + strengths[j])
            new_p = (total_wins + reg) / denom
            new_strengths[i] = new_p
            max_change = max(max_change, abs(new_p - strengths[i]))
        strengths = new_strengths
        if max_change < tol:
            break

    raw_elos = [400.0 * math.log10(p) for p in strengths]
    anchor_shift = 1000.0 - raw_elos[0]
    return [elo + anchor_shift for elo in raw_elos]


def format_report(
    filenames: list[str],
    wins: list[list[int]],
    games_matrix: list[list[int]],
    black_wins: list[int],
    black_games: list[int],
    white_wins: list[int],
    white_games: list[int],
    elos: list[float],
    board_size: int,
    elapsed_sec: float,
) -> str:
    """Builds a clean text report containing the legend, N x N matrices, and ranked leaderboard."""
    n = len(filenames)
    labels = [short_model_label(f, board_size) for f in filenames]
    ids = [f"M{i}" for i in range(n)]
    lines = []

    lines.append(f"================ AtariU {board_size}x{board_size} ARENA RESULTS ================")
    lines.append(f"Models: {n} | Games per pair: {GAMES_PER_PAIR} | Komi: {KOMI} | Elapsed: {elapsed_sec / 60:.1f} min")
    lines.append("")

    # Legend
    lines.append("--- MODEL LEGEND ---")
    for i, fname in enumerate(filenames):
        lines.append(f"  {ids[i]:<4} -> {fname}")
    lines.append("")

    # N x N Head-to-Head Matrix (Row Wins - Row Losses)
    row_width = max(len(f"{ids[i]} ({labels[i]})") for i in range(n)) + 2
    col_width = max(7, max(len(x) for x in ids) + 4)

    lines.append("--- N x N HEAD-TO-HEAD MATRIX (Row Wins - Row Losses vs Column) ---")
    header = " " * row_width + "".join(f"{mid:>{col_width}}" for mid in ids)
    lines.append(header)
    lines.append("-" * len(header))
    for i in range(n):
        row_tag = f"{ids[i]} ({labels[i]})"
        cells = []
        for j in range(n):
            if i == j:
                cells.append(f"{'---':>{col_width}}")
            else:
                cell = f"{wins[i][j]}-{wins[j][i]}"
                cells.append(f"{cell:>{col_width}}")
        lines.append(f"{row_tag:<{row_width}}" + "".join(cells))
    lines.append("")

    # N x N Win-Rate % Matrix
    lines.append("--- N x N WIN RATE % MATRIX (Row Win % vs Column) ---")
    lines.append(header)
    lines.append("-" * len(header))
    for i in range(n):
        row_tag = f"{ids[i]} ({labels[i]})"
        cells = []
        for j in range(n):
            if i == j or games_matrix[i][j] == 0:
                cells.append(f"{'---':>{col_width}}")
            else:
                pct = 100.0 * wins[i][j] / games_matrix[i][j]
                cells.append(f"{pct:>{col_width - 1}.1f}%")
        lines.append(f"{row_tag:<{row_width}}" + "".join(cells))
    lines.append("")

    # Ranked Leaderboard
    lines.append(f"--- LEADERBOARD (Ranked by Bradley-Terry Elo | {ids[0]} anchored at 1000.0) ---")
    ranking = sorted(range(n), key=lambda idx: (elos[idx], sum(wins[idx])), reverse=True)
    name_col = max(len(f) for f in filenames) + 2
    lb_header = f"{'Rank':<6}{'ID':<5}{'Model File':<{name_col}}{'W / G':<11}{'Win %':<9}{'Black %':<10}{'White %':<10}{'Elo':>8}"
    lines.append(lb_header)
    lines.append("-" * len(lb_header))
    for rank, i in enumerate(ranking, start=1):
        tot_w = sum(wins[i])
        tot_g = sum(games_matrix[i])
        win_pct = (100.0 * tot_w / tot_g) if tot_g > 0 else 0.0
        b_pct = (100.0 * black_wins[i] / black_games[i]) if black_games[i] > 0 else 0.0
        w_pct = (100.0 * white_wins[i] / white_games[i]) if white_games[i] > 0 else 0.0
        lines.append(
            f"{rank:<6}{ids[i]:<5}{filenames[i]:<{name_col}}"
            f"{f'{tot_w}/{tot_g}':<11}{win_pct:<9.1f}{b_pct:<10.1f}{w_pct:<10.1f}{elos[i]:>8.1f}"
        )

    return "\n".join(lines)


def save_csv_matrix(
    output_path: Path,
    filenames: list[str],
    wins: list[list[int]],
    games_matrix: list[list[int]],
) -> None:
    """Saves the N x N matrix of wins and win-rates to a CSV file."""
    n = len(filenames)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Row \\ Col (Wins/Games)"] + filenames)
        for i in range(n):
            row = [filenames[i]]
            for j in range(n):
                if i == j:
                    row.append("-")
                else:
                    row.append(f"{wins[i][j]}/{games_matrix[i][j]}")
            writer.writerow(row)


def run_arena() -> None:
    if GAMES_PER_PAIR < 2 or GAMES_PER_PAIR % 2 != 0:
        print(f"[WARNING] GAMES_PER_PAIR={GAMES_PER_PAIR} is not an even number >= 2; Black/White sides will be unbalanced.")

    model_dir = Path(f"models_{BOARD_SIZE}x{BOARD_SIZE}")
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir.resolve()}")

    candidate_files = sorted(
        [f for f in os.listdir(model_dir) if f.endswith(".pt")],
        key=natural_sort_key,
    )
    if len(candidate_files) < 2:
        raise RuntimeError(f"Need at least 2 .pt models in {model_dir}, found {len(candidate_files)}.")

    # Pre-load and validate every checkpoint in CPU RAM so broken files are caught immediately
    filenames = []
    state_dicts = []
    probe_model = AtariU_V0(input_shape=17, BOARD_SIZE=BOARD_SIZE)

    print(f"Device: {device} | Board: {BOARD_SIZE}x{BOARD_SIZE} | Scanning {model_dir}...")
    for fname in candidate_files:
        fpath = model_dir / fname
        try:
            sd = torch.load(fpath, map_location="cpu", weights_only=True)
            probe_model.load_state_dict(sd)
            filenames.append(fname)
            state_dicts.append(sd)
        except Exception as exc:
            print(f"  [SKIP] Could not load {fname}: {exc}")

    del probe_model

    n = len(filenames)
    if n < 2:
        raise RuntimeError(f"Need at least 2 valid .pt models for {BOARD_SIZE}x{BOARD_SIZE}, loaded {n}.")

    total_pairs = n * (n - 1) // 2
    total_games = total_pairs * GAMES_PER_PAIR
    print(f"Loaded {n} valid models -> {total_pairs} matchups x {GAMES_PER_PAIR} games = {total_games} total games.\n")

    # Reuse two GPU model instances across all matchups to keep VRAM usage constant
    model_a = AtariU_V0(input_shape=17, BOARD_SIZE=BOARD_SIZE).to(device=device)
    model_b = AtariU_V0(input_shape=17, BOARD_SIZE=BOARD_SIZE).to(device=device)
    model_a.eval()
    model_b.eval()

    wins = [[0] * n for _ in range(n)]
    games_matrix = [[0] * n for _ in range(n)]
    black_wins = [0] * n
    black_games = [0] * n
    white_wins = [0] * n
    white_games = [0] * n

    start_time = time.time()
    pbar = tqdm(total=total_games, desc=f"Arena {BOARD_SIZE}x{BOARD_SIZE}", unit="game")

    for i in range(n):
        model_a.load_state_dict(state_dicts[i])
        model_a.eval()

        for j in range(i + 1, n):
            model_b.load_state_dict(state_dicts[j])
            model_b.eval()

            for g in range(GAMES_PER_PAIR):
                if g % 2 == 0:
                    # i plays Black, j plays White
                    winner = play_match_game(model_a, model_b, BOARD_SIZE)
                    black_games[i] += 1
                    white_games[j] += 1
                    if winner == 1:
                        wins[i][j] += 1
                        black_wins[i] += 1
                    else:
                        wins[j][i] += 1
                        white_wins[j] += 1
                else:
                    # j plays Black, i plays White
                    winner = play_match_game(model_b, model_a, BOARD_SIZE)
                    black_games[j] += 1
                    white_games[i] += 1
                    if winner == 1:
                        wins[j][i] += 1
                        black_wins[j] += 1
                    else:
                        wins[i][j] += 1
                        white_wins[i] += 1

                games_matrix[i][j] += 1
                games_matrix[j][i] += 1
                pbar.update(1)

            tqdm.write(
                f"  M{i} ({short_model_label(filenames[i], BOARD_SIZE)}) "
                f"{wins[i][j]}-{wins[j][i]} "
                f"M{j} ({short_model_label(filenames[j], BOARD_SIZE)})"
            )

    pbar.close()
    elapsed = time.time() - start_time

    elos = compute_bradley_terry_elo(wins, n)
    report = format_report(
        filenames=filenames,
        wins=wins,
        games_matrix=games_matrix,
        black_wins=black_wins,
        black_games=black_games,
        white_wins=white_wins,
        white_games=white_games,
        elos=elos,
        board_size=BOARD_SIZE,
        elapsed_sec=elapsed,
    )

    print("\n" + report)

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / f"arena_{BOARD_SIZE}x{BOARD_SIZE}_results.txt"
    csv_path = out_dir / f"arena_{BOARD_SIZE}x{BOARD_SIZE}_matrix.csv"

    txt_path.write_text(report, encoding="utf-8")
    save_csv_matrix(csv_path, filenames, wins, games_matrix)
    print(f"\nSaved report to: {txt_path}")
    print(f"Saved CSV matrix to: {csv_path}")

    if winsound is not None:
        winsound.Beep(1000, 1000)


if __name__ == "__main__":
    run_arena()
