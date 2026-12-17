# Trains the model on recent self-play chunks (with 8-way dihedral symmetry augmentation)
# Includes one-time frozen-trunk value-head calibration for supervised -> RL transition.
import os
import random
from typing import Tuple

import torch
from tqdm import tqdm

# Loss Functions
loss_function_policy = torch.nn.CrossEntropyLoss()
loss_function_value = torch.nn.MSELoss()


def augment(
    state: torch.Tensor,
    policy_vector: torch.Tensor,
    BOARD_SIZE: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # 0 -> 0 deg, 1 -> 90 deg, 2 -> 180 deg, 3 -> 270 deg
    # 0 -> no mirror, 1 -> mirror
    policy_board = policy_vector[: BOARD_SIZE * BOARD_SIZE]
    pass_value = policy_vector[BOARD_SIZE * BOARD_SIZE :]
    policy_board = torch.reshape(policy_board, shape=(BOARD_SIZE, BOARD_SIZE))

    degree = random.randint(0, 3)
    mirror = random.randint(0, 1)

    if mirror:
        state = torch.flip(state, dims=(1,))
        policy_board = torch.flip(policy_board, dims=(0,))

    state = torch.rot90(state, dims=(1, 2), k=degree)
    policy_board = torch.rot90(policy_board, dims=(0, 1), k=degree)

    policy_board = torch.reshape(policy_board, shape=(BOARD_SIZE * BOARD_SIZE,))
    policy_board = torch.cat((policy_board, pass_value), dim=0)

    return (state, policy_board)


class Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        states: torch.Tensor,
        policies: torch.Tensor,
        values: torch.Tensor,
        BOARD_SIZE: int,
    ):
        self.states = states
        self.policies = policies
        self.values = values
        self.BOARD_SIZE = BOARD_SIZE

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, ind: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state = self.states[ind].to(torch.float32)
        state, policy = augment(state, self.policies[ind], self.BOARD_SIZE)
        return (state, policy, self.values[ind])


def _load_recent_chunks(
    BOARD_SIZE: int,
    WINDOW_SIZE: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Loads the newest WINDOW_SIZE chunk_*.pt files from self_play_data_{N}x{N}."""
    chunk_path = f"self_play_data_{BOARD_SIZE}x{BOARD_SIZE}"
    chunk_files = sorted(
        [f for f in os.listdir(chunk_path) if f.startswith("chunk_") and f.endswith(".pt")],
        reverse=True,
    )[:WINDOW_SIZE]

    if not chunk_files:
        raise FileNotFoundError(f"No chunk_*.pt files found in {chunk_path}")

    states, policies, values = [], [], []
    for f in chunk_files:
        data = torch.load(os.path.join(chunk_path, f), weights_only=True)
        states.append(data["states"])
        policies.append(data["policies"])
        values.append(data["values"])

    return (
        torch.cat(states, dim=0),
        torch.cat(policies, dim=0),
        torch.cat(values, dim=0),
        len(chunk_files),
    )


def calibrate_value_head(
    model: torch.nn.Module,
    BOARD_SIZE: int,
    WINDOW_SIZE: int,
    BATCH_SIZE: int,
    device: str = "cpu",
    EPOCHS: int = 5,
    LR: float = 1e-3,
):
    """
    Freezes the pretrained 19-block ResNet trunk and policy_head, locks their BatchNorm stats,
    and trains ONLY model.value_head on {-1, +1} self-play outcomes. Smoothly shifts Tanh
    from supervised [0, +1] to RL [-1, +1] without shocking pretrained policy filters.
    """
    states, policies, values, num_chunks = _load_recent_chunks(BOARD_SIZE, WINDOW_SIZE)
    dataset = Dataset(states=states, policies=policies, values=values, BOARD_SIZE=BOARD_SIZE)
    use_pin = str(device).startswith("cuda")
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=use_pin,
        drop_last=True,
    )

    print(
        f"        [Value Calibration] Loaded {len(states)} positions from {num_chunks} chunks "
        f"(target mean={values.mean().item():+.3f})"
    )

    # Freeze everything except value_head
    for p in model.parameters():
        p.requires_grad = False
    for p in model.value_head.parameters():
        p.requires_grad = True

    # Lock BatchNorm running stats in trunk & policy_head; allow value_head to adapt
    model.eval()
    model.value_head.train()

    val_optimizer = torch.optim.AdamW(model.value_head.parameters(), lr=LR, weight_decay=1e-4)

    for epoch in range(EPOCHS):
        val_loss_sum = 0.0
        pred_sum = 0.0
        pred_min = float("inf")
        pred_max = float("-inf")
        batches = 0

        for batch_state, _batch_policy, batch_value in dataloader:
            batch_state = batch_state.to(device=device)
            batch_value = batch_value.to(device=device)

            _, value_pred = model(batch_state)
            v_flat = value_pred.view(-1)
            loss_value = loss_function_value(v_flat, batch_value)

            val_optimizer.zero_grad()
            loss_value.backward()
            torch.nn.utils.clip_grad_norm_(model.value_head.parameters(), max_norm=1.0)
            val_optimizer.step()

            val_loss_sum += loss_value.item()
            pred_sum += v_flat.mean().item()
            pred_min = min(pred_min, v_flat.min().item())
            pred_max = max(pred_max, v_flat.max().item())
            batches += 1

        if batches > 0:
            print(
                f"        [Calib Epoch {epoch + 1}/{EPOCHS}] "
                f"val_mse={val_loss_sum / batches:.4f} | "
                f"mean_pred={pred_sum / batches:+.3f} | "
                f"range=[{pred_min:+.2f}, {pred_max:+.2f}]"
            )

    # Unfreeze all parameters cleanly before joint RL begins
    for p in model.parameters():
        p.requires_grad = True
    model.eval()


def train_on_chunks(
    model: torch.nn.Module,
    EPOCHS: int,
    BOARD_SIZE: int,
    optimizer: torch.optim.Optimizer,
    WINDOW_SIZE: int,
    BATCH_SIZE: int,
    device: str = "cpu",
    VALUE_LOSS_WEIGHT: float = 0.25,
):
    states, policies, values, num_chunks = _load_recent_chunks(BOARD_SIZE, WINDOW_SIZE)
    dataset = Dataset(states=states, policies=policies, values=values, BOARD_SIZE=BOARD_SIZE)
    use_pin = str(device).startswith("cuda")
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=use_pin,
        drop_last=True,
    )

    print(
        f"        [Train] Loaded {len(states)} positions from {num_chunks} chunks "
        f"(target mean={values.mean().item():+.3f}, val_weight={VALUE_LOSS_WEIGHT})"
    )

    model.train()
    for epoch in range(EPOCHS):
        pol_loss_sum = 0.0
        val_loss_sum = 0.0
        net_loss_sum = 0.0
        pred_sum = 0.0
        batches = 0

        for batch_state, batch_policy, batch_value in tqdm(
            dataloader, desc=f"Train Epoch {epoch + 1}/{EPOCHS}", leave=False
        ):
            batch_state = batch_state.to(device=device)
            batch_policy = batch_policy.to(device=device)
            batch_value = batch_value.to(device=device)

            # Forward Pass
            policy_logits, value_logit = model(batch_state)
            v_flat = value_logit.view(-1)

            # Combined Loss (CrossEntropy over MCTS visit distribution + weighted Value MSE)
            loss_policy = loss_function_policy(policy_logits, batch_policy)
            loss_value = loss_function_value(v_flat, batch_value)
            net_loss = loss_policy + VALUE_LOSS_WEIGHT * loss_value

            optimizer.zero_grad()
            net_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            pol_loss_sum += loss_policy.item()
            val_loss_sum += loss_value.item()
            net_loss_sum += net_loss.item()
            pred_sum += v_flat.mean().item()
            batches += 1

        if batches > 0:
            print(
                f"        [Epoch {epoch + 1}/{EPOCHS}] "
                f"pol_loss={pol_loss_sum / batches:.4f} | "
                f"val_mse={val_loss_sum / batches:.4f} | "
                f"net_loss={net_loss_sum / batches:.4f} | "
                f"mean_val_pred={pred_sum / batches:+.3f}"
            )

    model.eval()
