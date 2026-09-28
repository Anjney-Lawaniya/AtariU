import torch
import random
import sgfmill
from sgfmill import boards
from tqdm.auto import tqdm
import tarfile
import glob
import os
import matplotlib.pyplot as plt
from typing import Tuple

from atariU_architectures import AtariU_9x9_V0
model_9x9 = AtariU_9x9_V0(input_shape=17)

# 1 for black
# 2 for white
# 0 implies empty
# -------------------------------
# sgf uses 'None' for empty

# Unzips any compatible file in the datasets folder and send it to appropriate location
def extract(BOARD_SIZE: int):
    """Unzips any compatible file in the datasets folder and send it to appropriate location"""
    for file in glob.glob(f"datasets_{BOARD_SIZE}x{BOARD_SIZE}/*.tar.bz2", recursive=True):
        path = "train"
        part = file.rsplit('.', 2)[0].rsplit('_', 1)[-1]
        if(int(part) >= 9):
            path = "test"
        print(file, path)
        tar = tarfile.open(file, "r:bz2")  
        tar.extractall(f"datasets_{BOARD_SIZE}x{BOARD_SIZE}/{path}")
        tar.close()
        if os.path.exists(file):
            os.remove(file)



# Calculate accuracy (a classification metric)
def accuracy_fn(y_true, y_pred):
    """Calculates accuracy between truth labels and predictions.

    Args:
        y_true (torch.Tensor): Truth labels for predictions.
        y_pred (torch.Tensor): Predictions to be compared to predictions.

    Returns:
        [torch.float]: Accuracy value between y_true and y_pred, e.g. 78.45
    """
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc



def split_and_append(board: sgfmill.boards,
                    history_list: list,
                    turn_color: int,
                    BOARD_SIZE: int):
    """Splits the board into channels and appends to the list"""
    X = torch.zeros(size=(BOARD_SIZE, BOARD_SIZE))
    Y = torch.zeros(size=(BOARD_SIZE, BOARD_SIZE))
    for row in range(0, BOARD_SIZE, 1):
        for col in range(0, BOARD_SIZE, 1):
            actual_item = board.get(row, col)
            if actual_item is None:
                continue
            if (actual_item == 'b' and turn_color == 1) or (actual_item == 'w' and turn_color == 2):
                X[row][col] = 1
            else:
                Y[row][col] = 1
    history_list.append(Y)
    history_list.append(X)
    return 



def prepare_board(BOARD_SIZE: int,
                game_tensor: torch.tensor,      # 100 x 4 matrix
                move_index: int,
                turn_color: int):

    """Prepares a tensor of shape 17 x BOARD_SIZE x BOARD_SIZE to be passed into the NN."""
    

    history_list = []  # an empty list of tensors Xt, Yt, Xt-1, Yt-1, ....., Xt-7, Yt-7, C
    # move_index - 8 - 1 => this is your starting point for list append.
    # If black is about to play at move index 10, then Xt is Black stones after move index 9 was played
    play_board = boards.Board(BOARD_SIZE)
    base_move = max(0, move_index - 8)
    for curr_move in range(0, move_index, 1):
        row, col = game_tensor[curr_move][0].item(), game_tensor[curr_move][1].item()
        move_color = 'b' if curr_move%2 == 0 else 'w'
        if row != -1 and col != -1:
            play_board.play(row, col, move_color)

        if curr_move >= base_move:
            split_and_append(board=play_board,
                            history_list=history_list,
                            turn_color=turn_color,
                            BOARD_SIZE=BOARD_SIZE)
    
    empty_tensor = torch.zeros(size=(BOARD_SIZE, BOARD_SIZE))
    history_list.reverse()
    history_list = history_list + [empty_tensor]*(16 - len(history_list)) + [torch.full(size=(BOARD_SIZE, BOARD_SIZE), fill_value=turn_color)]

    return torch.stack(history_list, dim=0)



# Training step
def train_step(model: torch.nn.Module,
            train_tensor_dataloader: torch.tensor,
            loss_function_policy: torch.nn.Module,
            loss_function_value: torch.nn.Module,
            optimizer: torch.optim,
            scheduler: torch.optim.lr_scheduler,
            BOARD_SIZE: int,
            device: torch.device = 'cpu'):
    """Trains data whenever called once per each epoch."""

    # Steps
    # Select a game randomly from a batch
    # Select a random move from the game
    # prepare the board and pass through the

    model.train()
    train_loss, train_acc = 0, 0
    for batch, collection_of_games in enumerate(train_tensor_dataloader):
        
        # Gradient Flush
        optimizer.zero_grad()

        batch_inputs = []
        batch_policy_targets = []
        batch_value_targets = []

        for i in tqdm(range(0, 128, 1), desc="Building Batch", leave=False):
            game = random.randint(0, len(collection_of_games)-1)
            move = random.randint(0, 100-1)

            move_row, move_col, policy, value = collection_of_games[game][move]
            if(move_row == -2 or move_col == -2):
                continue
                
            turn_color = 1 if move%2 == 0 else 2

            # Prepare a tensor of shape 17 x BOARD_SIZE x BOARD_SIZE
            input_tensor = prepare_board(BOARD_SIZE=BOARD_SIZE,
                                        game_tensor=collection_of_games[game],
                                        move_index=move,
                                        turn_color=turn_color)
            
            policy_true_tensor = torch.zeros(size=(BOARD_SIZE*BOARD_SIZE + 1,))
            if move_row == -1 and move_col == -1:
                policy_true_tensor[BOARD_SIZE*BOARD_SIZE] = 1
            else:
                policy_true_tensor[move_row.long()*BOARD_SIZE + move_col.long()] = 1
            value_true_tensor = torch.tensor([value], dtype=torch.float32)
            
            batch_inputs.append(input_tensor)
            batch_policy_targets.append(policy_true_tensor)
            batch_value_targets.append(value_true_tensor)

        if not batch_inputs:
            continue
        X = torch.stack(batch_inputs).to(device)
        y_policy = torch.stack(batch_policy_targets).to(device)
        y_value = torch.stack(batch_value_targets).to(device)

        # Forward pass
        policy_vector_logits, value_head_logit = model(X)

        # Loss
        loss_policy = loss_function_policy(policy_vector_logits, y_policy)
        loss_value = loss_function_value(value_head_logit, y_value)
        net_loss = loss_policy + loss_value
        train_loss += net_loss
        acc = accuracy_fn(y_policy.argmax(dim=1), policy_vector_logits.argmax(dim=1))
        train_acc += acc

        # Backpopagation
        net_loss.backward()

        # Weight Updation
        optimizer.step()

        if batch%100 == 0:
                print(f"Trained {batch}/{len(train_tensor_dataloader)} batches | Loss: {net_loss.item():.4f} | Accuracy: {acc:.4f}")

    scheduler.step()

    return {
        "Process": "Training",
        "Model Name": model.__class__.__name__,
        "Train Loss": train_loss.item()/len(train_tensor_dataloader),
        "Train Acc": train_acc/len(train_tensor_dataloader)
    }



# Testing Step
def test_step(model: torch.nn.Module,
            test_tensor_dataloader: torch.tensor,
            loss_function_policy: torch.nn.Module,
            loss_function_value: torch.nn.Module,
            BOARD_SIZE: int,
            device: torch.device = 'cpu'):
    """"Tests the model on the dataloader once per each epoch"""
    
    model.eval()
    test_loss, test_acc = 0, 0
    with torch.inference_mode():
        for batch, collection_of_games in enumerate(test_tensor_dataloader):

            batch_inputs = []
            batch_policy_targets = []
            batch_value_targets = []

            for i in tqdm(range(0, 128, 1), desc="Building Batch", leave=False):
                game = random.randint(0, len(collection_of_games)-1)
                move = random.randint(0, 100-1)

                move_row, move_col, policy, value = collection_of_games[game][move]
                if(move_row == -2 or move_col == -2):
                    continue
                    
                turn_color = 1 if move%2 == 0 else 2

                # Prepare a tensor of shape 17 x BOARD_SIZE x BOARD_SIZE
                input_tensor = prepare_board(BOARD_SIZE=BOARD_SIZE,
                                            game_tensor=collection_of_games[game],
                                            move_index=move,
                                            turn_color=turn_color)
                
                policy_true_tensor = torch.zeros(size=(BOARD_SIZE*BOARD_SIZE + 1,))
                if move_row == -1 and move_col == -1:
                    policy_true_tensor[81] = 1
                else:
                    policy_true_tensor[move_row.long()*BOARD_SIZE + move_col.long()] = 1
                value_true_tensor = torch.tensor([value], dtype=torch.float32)
                
                batch_inputs.append(input_tensor)
                batch_policy_targets.append(policy_true_tensor)
                batch_value_targets.append(value_true_tensor)

            if not batch_inputs:
                continue
            X = torch.stack(batch_inputs).to(device)
            y_policy = torch.stack(batch_policy_targets).to(device)
            y_value = torch.stack(batch_value_targets).to(device)

            # Forward pass
            policy_vector_logits, value_head_logit = model(X)

            # Loss
            loss_policy = loss_function_policy(policy_vector_logits, y_policy)
            loss_value = loss_function_value(value_head_logit, y_value)
            net_loss = loss_policy + loss_value
            test_loss += net_loss
            acc = accuracy_fn(y_policy.argmax(dim=1), policy_vector_logits.argmax(dim=1))
            test_acc += acc

            if batch%100 == 0:
                    print(f"Tested {batch}/{len(test_tensor_dataloader)} batches | Loss: {net_loss.item():.4f} | Accuracy: {acc:.4f}")

    return {
        "Process": "Testing",
        "Model Name": model.__class__.__name__,
        "Test Loss": test_loss.item()/len(test_tensor_dataloader),
        "Test Acc": test_acc/len(test_tensor_dataloader)
    }



# Plotting the accuracy and loss curves
def plot_loss_and_acc_curves(train_loss_list: list, 
                            train_acc_list: list,
                            test_loss_list: list,
                            test_acc_list: list,
                            epochs: int):
    
    plt.figure(figsize=(10,5))

    plt.subplot(1, 2, 1)
    plt.plot(range(epochs), train_loss_list, label="Train Loss")
    plt.plot(range(epochs), test_loss_list, label="Test Loss")
    plt.title = "Loss"
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(range(epochs), train_acc_list, label="Train Acc")
    plt.plot(range(epochs), test_acc_list, label="Test Acc")
    plt.title = "Accuracy"
    plt.legend()


# Predictor function for passing to the CPP file
def network_predictor(X_input: list,
                    BOARD_SIZE: int) -> Tuple[list, float]:

    """
        Takes the historical flat list from CPP, converts it to the classic PyTorch tensor and passes through the model.
        Returns the policy vector and value head as a tuple.
    """
    try:
        input_tensor = torch.tensor(X_input, dtype=torch.float32).reshape(1, 17, BOARD_SIZE, BOARD_SIZE)

        if BOARD_SIZE == 9:
            with torch.inference_mode():
                policy_vector_logits, value_head_logits = model_9x9(input_tensor.to('cuda'))
            policy_vector_list = policy_vector_logits.squeeze().tolist()
            value_head_float = value_head_logits.item()
            return (policy_vector_list, value_head_float)
        else:
            return ([], 404.0)
    except Exception as e:
        print(f"\n[PYTHON FATAL ERROR]: {e}")
        import traceback
        traceback.print_exc()
        
        return ([0.0] * 81, 0.0)