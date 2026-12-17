# Generates self-play game chunks and saves them in self_play_data_{BOARD_SIZE}x{BOARD_SIZE}
import os
import sys
import torch
from tqdm import tqdm

from atariU_interface import self_play


def generate_chunk(
    BOARD_SIZE: int,
    model: torch.nn.Module,
    GAMES_PER_CHUNK: int,
    rescale_value: bool = False,
):
    GAMES = GAMES_PER_CHUNK
    SAVE_DIR = f"self_play_data_{BOARD_SIZE}x{BOARD_SIZE}"
    os.makedirs(SAVE_DIR, exist_ok=True)

    existing_nums = [
        int(f.split("_")[1].split(".")[0])
        for f in os.listdir(SAVE_DIR)
        if f.startswith("chunk_") and f.endswith(".pt")
    ]
    chunk_idx = max(existing_nums, default=0) + 1

    states = []
    policies = []   # Normalized MCTS visit counts
    values = []     # Game outcome from side-to-move perspective (+1.0 or -1.0)

    black_wins = 0
    white_wins = 0

    model.eval()
    for x in tqdm(range(GAMES), desc=f"Self-play {BOARD_SIZE}x{BOARD_SIZE} (chunk {chunk_idx:04d})", unit="game"):
        try:
            self_play_list_of_moves = self_play(
                model=model,
                board_size=BOARD_SIZE,
                rescale_value=rescale_value,
            )
        except Exception as e:
            print(f"\n[CHUNK GEN ERROR]: {e}")
            sys.exit(1)

        if not self_play_list_of_moves:
            continue

        # Move 0 is always Black (color=1): outcome +1 means Black won, -1 means White won
        if self_play_list_of_moves[0][2] == 1:
            black_wins += 1
        else:
            white_wins += 1

        for state, policy, value in self_play_list_of_moves:
            states.append(state.to(torch.uint8))
            policies.append(torch.tensor(policy, dtype=torch.float32))
            values.append(value)

        if ((x + 1) % GAMES_PER_CHUNK == 0 or (x + 1) == GAMES) and len(states) > 0:
            chunk_data = {
                "states": torch.stack(states, dim=0),                  # (M, 17, N, N), uint8
                "policies": torch.stack(policies, dim=0),              # (M, N*N + 1), float32
                "values": torch.tensor(values, dtype=torch.float32),   # (M,), float32
            }
            save_path = os.path.join(SAVE_DIR, f"chunk_{chunk_idx:04d}.pt")
            torch.save(chunk_data, save_path)

            total_games = black_wins + white_wins
            avg_moves = len(states) / total_games if total_games > 0 else 0.0
            b_pct = 100.0 * black_wins / total_games if total_games > 0 else 0.0
            print(
                f"        Saved {save_path} | moves={len(states)} (avg {avg_moves:.1f}/game) | "
                f"Black={black_wins}/{total_games} ({b_pct:.1f}%) White={white_wins}/{total_games} | "
                f"rescale_value={rescale_value}"
            )

            states = []
            policies = []
            values = []
            black_wins = 0
            white_wins = 0
            chunk_idx += 1
