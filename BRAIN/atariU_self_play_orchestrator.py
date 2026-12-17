# SELF PLAY ORCHESTRATOR -> Warm-fill, Value-Head Calibration, and Joint RL Loop
import traceback
from pathlib import Path
import torch

from atariU_self_play_chunk_generator import generate_chunk
from atariU_self_play_trainer import calibrate_value_head, train_on_chunks
from atariU_architectures import AtariU_V0

try:
    import winsound
except ImportError:
    winsound = None

BOARD_SIZE = 13

BASE_MODELS = {
    9: "AtariU_9x9_V0_2_augmented_epochs",
    13: "AtariU_13x13_V0_0",
    19: "AtariU_19x19_V0_0",
}
RL_SAVE_PREFIX = f"AtariU_{BOARD_SIZE}x{BOARD_SIZE}_V1_self_play"

WARM_FILL_CHUNKS = 3        
CALIB_EPOCHS = 5          
CALIB_LR = 1e-3

ITERATIONS = 8                  
GAMES_PER_CHUNK = 30           
WINDOW_SIZE = 8
EPOCHS = 2
BATCH_SIZE = 64
LR = 3e-5
VALUE_LOSS_WEIGHT = 0.25
SAVE_EVERY = 2                  # Saves _self_play_2, _self_play_4, _self_play_6

device = "cuda" if torch.cuda.is_available() else "cpu"


def save_model(model: torch.nn.Module, name: str):
    """Saves model state_dict into models_{BOARD_SIZE}x{BOARD_SIZE}/{name}.pt"""
    model_dir = Path(f"models_{BOARD_SIZE}x{BOARD_SIZE}")
    model_dir.mkdir(parents=True, exist_ok=True)
    save_path = model_dir / f"{name}.pt"
    torch.save(model.state_dict(), save_path)
    print(f"        [Saved checkpoint] {save_path}")


def load_model(model: torch.nn.Module, name: str) -> torch.nn.Module:
    """Loads model state_dict from models_{BOARD_SIZE}x{BOARD_SIZE}/{name}.pt"""
    path = Path(f"models_{BOARD_SIZE}x{BOARD_SIZE}") / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {path.resolve()}")
    model.load_state_dict(torch.load(f=path, map_location=device, weights_only=True))
    print(f"Loaded base model: {path}")
    return model


if __name__ == "__main__":
    print(f"Device: {device} | Board: {BOARD_SIZE}x{BOARD_SIZE}")
    model = AtariU_V0(input_shape=17, BOARD_SIZE=BOARD_SIZE).to(device=device)
    model = load_model(model=model, name=BASE_MODELS[BOARD_SIZE])

    # ---------- PHASE 1: Warm-fill buffer using supervised model (rescale_value=True) ----------
    print(f"\n------ PHASE 1: WARM-FILL ({WARM_FILL_CHUNKS} chunks x {GAMES_PER_CHUNK} games) -------")
    for w in range(WARM_FILL_CHUNKS):
        print(f"--- Warm-fill chunk {w + 1}/{WARM_FILL_CHUNKS} ---")
        model.eval()
        generate_chunk(
            BOARD_SIZE=BOARD_SIZE,
            model=model,
            GAMES_PER_CHUNK=GAMES_PER_CHUNK,
            rescale_value=True,     # Supervised baseline outputs [0, 1] -> map to [-1, +1]
        )

    # ---------- PHASE 2: Frozen-trunk Value-Head Calibration ([0, 1] -> [-1, +1]) ----------
    print(f"\n----- PHASE 2: FROZEN-TRUNK VALUE CALIBRATION -----")
    calibrate_value_head(
        model=model,
        BOARD_SIZE=BOARD_SIZE,
        WINDOW_SIZE=WARM_FILL_CHUNKS,
        BATCH_SIZE=BATCH_SIZE,
        device=device,
        EPOCHS=CALIB_EPOCHS,
        LR=CALIB_LR,
    )
    save_model(model=model, name=f"{RL_SAVE_PREFIX}_0")

    # ---------- PHASE 3: Joint Self-Play RL Loop (rescale_value=False from here on) ----------
    print(f"\n----- PHASE 3: JOINT RL ({ITERATIONS} iterations) ------")
    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=LR,
        weight_decay=1e-4,
    )

    for i in range(1, ITERATIONS + 1):
        print(f"\n----------------------- ITERATION {i}/{ITERATIONS} -----------------------------------")
        model.eval()
        try:
            print("        Generating self-play chunk...")
            generate_chunk(
                BOARD_SIZE=BOARD_SIZE,
                model=model,
                GAMES_PER_CHUNK=GAMES_PER_CHUNK,
                rescale_value=False,    # Value head is now calibrated to native [-1, +1]
            )

            print("        Training on sliding window...")
            train_on_chunks(
                model=model,
                EPOCHS=EPOCHS,
                BOARD_SIZE=BOARD_SIZE,
                optimizer=optimizer,
                WINDOW_SIZE=WINDOW_SIZE,
                BATCH_SIZE=BATCH_SIZE,
                device=device,
                VALUE_LOSS_WEIGHT=VALUE_LOSS_WEIGHT,
            )

            if i % SAVE_EVERY == 0 or i == ITERATIONS:
                save_model(model=model, name=f"{RL_SAVE_PREFIX}_{i}")

        except Exception as e:
            print(f"\n[PYTHON FATAL ERROR on Iteration {i}]: {e}")
            traceback.print_exc()
            break

    if winsound is not None:
        winsound.Beep(1000, 1000)
