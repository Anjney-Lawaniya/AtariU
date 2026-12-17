import torch
import random
import sgfmill
from sgfmill import boards
import sgfmill.sgf as sgf
from tqdm.auto import tqdm
import tarfile
import glob
import os
import matplotlib.pyplot as plt
from typing import Tuple
from pathlib import Path
import sys

from atariU_architectures import AtariU_V0
model_9x9 = AtariU_V0(input_shape=17, BOARD_SIZE=9)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_9x9 = model_9x9.to(device)

model_13x13 = AtariU_V0(input_shape=17, BOARD_SIZE=13)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_13x13 = model_13x13.to(device)

model_19x19 = AtariU_V0(input_shape=17, BOARD_SIZE=19)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_19x19 = model_19x19.to(device)

# 1 for black
# 2 for white
# 0 implies empty
# -------------------------------
# sgf uses 'None' for empty

# Unzips any compatible file in the datasets folder and send it to appropriate location
def extract_CGOS(BOARD_SIZE: int):
    """Unzips any compatible file in the datasets folder and send it to appropriate location"""
    for file in glob.glob(f"datasets_{BOARD_SIZE}x{BOARD_SIZE}/CGOS/*.tar.bz2", recursive=True):
        path = "train"
        part = file.rsplit('.', 2)[0].rsplit('_', 1)[-1]
        if(int(part) >= 9):
            path = "test"
        print(file, path)
        tar = tarfile.open(file, "r:bz2")  
        tar.extractall(f"datasets_{BOARD_SIZE}x{BOARD_SIZE}/CGOS/{path}")
        tar.close()
        if os.path.exists(file):
            os.remove(file)

def extract_KataGo(BOARD_SIZE: int):
    """
    Unzips KataGo .tar.bz2 files from the datasets folder and routes them 
    to train (months 1-9) or test (months 10-12) based on the filename.
    """
    base_directory = f"datasets_{BOARD_SIZE}x{BOARD_SIZE}/KataGo"
    
    for file_path in glob.glob(f"{base_directory}/*.tar.bz2"):
        filename = os.path.basename(file_path)
        
        try:
            # Parse month from format KGS-YYYY_MM-DD-... (e.g., KGS-2017_01-19...)
            date_segment = filename.split('-')[1] # Gets '2017_01'
            month = int(date_segment.split('_')[1]) # Gets '01' -> 1
        except (IndexError, ValueError):
            print(f"Skipping {filename}: Could not parse month format.")
            continue
            
        # Route months 1-9 to train, 10-12 to test
        target_folder = "test" if month >= 10 else "train"
        extraction_path = os.path.join(base_directory, target_folder)
        
        print(f"Routing {filename} to {target_folder}/")
        
        # Ensure the target directory exists before extracting
        os.makedirs(extraction_path, exist_ok=True)
        
        with tarfile.open(file_path, "r:bz2") as tar:
            tar.extractall(path=extraction_path)
            
        if os.path.exists(file_path):
            os.remove(file_path)

def fill_tensor_KataGo(tensor: list,
                       train_or_test: str,
                       max_moves: int,
                       year: str,
                       BOARD_SIZE: int):
    """Fills your tensor with the required data from the KataGo dataset."""
    
    # Matches paths like: datasets_9x9/KataGo/test/kgs-19-2018-12-new/2018-12-01-6.sgf[cite: 18]
    search_path = f"datasets_{BOARD_SIZE}x{BOARD_SIZE}/KataGo/{train_or_test}/*{year}*/*.sgf"
    file_list = glob.glob(search_path, recursive=True)

    for file in tqdm(file_list, desc=f"Processing KataGo {train_or_test} games for {year}", unit="file"):
        try:
            with open(file, "rb") as f:
                game = sgf.Sgf_game.from_bytes(f.read())
        except Exception:
            # Skip corrupted or unreadable SGF files safely
            continue
            
        winner = game.get_winner()
        temp_tensor = []
        
        for node in game.get_main_sequence():
            color, coordinates = node.get_move()
            if color is None:
                continue
            if coordinates is None:
                r, c = -1.0, -1.0
            else:
                r, c = coordinates
                
            label = 1 if color == winner else 0
            temp_tensor.append([r, c, label, label])

        num_moves = len(temp_tensor)
        if num_moves == 0:
            continue
        if num_moves > max_moves:
            temp_tensor = temp_tensor[: max_moves]
        
        temp_tensor = torch.tensor(temp_tensor, dtype=torch.int8)

        padding_len = max_moves - len(temp_tensor)
        
        if padding_len > 0:
            padded_tensor = torch.full((padding_len, 4), -2, dtype=torch.int8)
            temp_tensor = torch.cat((temp_tensor, padded_tensor), dim=0)

        if len(temp_tensor) != 0:
            tensor.append(temp_tensor)

def save_tensor_KataGo(train_or_test: str, year: str, BOARD_SIZE:int):
    tensor_list = []

    fill_tensor_KataGo(
        tensor=tensor_list,
        train_or_test=train_or_test,
        max_moves=100,
        year=year,
        BOARD_SIZE=BOARD_SIZE
    )

    # Ensure the target directory exists before attempting to save
    save_directory = f'data_tensors_{BOARD_SIZE}x{BOARD_SIZE}/KataGo/{train_or_test}'
    os.makedirs(save_directory, exist_ok=True)
    
    save_path = f'{save_directory}/{train_or_test}_tensor_{BOARD_SIZE}x{BOARD_SIZE}_{year}.pt'
    torch.save(tensor_list, save_path)

def load_tensor_KataGo(train_or_test: str, year: str, BOARD_SIZE: int) -> torch.Tensor:
    load_path = f'data_tensors_{BOARD_SIZE}x{BOARD_SIZE}/KataGo/{train_or_test}/{train_or_test}_tensor_{BOARD_SIZE}x{BOARD_SIZE}_{year}.pt'
    
    tensor_list = torch.load(load_path)
    stacked_tensor = torch.stack(tensor_list)
    return stacked_tensor

def fill_tensor_CGOS(tensorList, trainOrTest, maxMoves, year, BOARD_SIZE, minElo):
    searchPath = f"datasets_{BOARD_SIZE}x{BOARD_SIZE}/CGOS/{trainOrTest}/{year}/*/*/*.sgf"
    fileList = glob.glob(searchPath, recursive=True)

    for file in tqdm(fileList, desc=f"{trainOrTest} {year}", unit="file"):
        try:
            with open(file, "rb") as filePointer:
                game = sgf.Sgf_game.from_bytes(filePointer.read())
        except Exception:
            continue
            
        if game.get_size() != BOARD_SIZE:
            continue
            
        try:
            blackElo = float(game.get_root().get('BR'))
            whiteElo = float(game.get_root().get('WR'))
        except Exception:
            continue
            
        if blackElo < minElo or whiteElo < minElo:
            continue
            
        winner = game.get_winner()
        tempTensor = []
        
        for node in game.get_main_sequence():
            color, coordinates = node.get_move()
            if color is None:
                continue
            if coordinates is None:
                row, col = -1.0, -1.0
            else:
                row, col = coordinates
                
            label = 1 if color == winner else 0
            tempTensor.append([row, col, label, label])

        numMoves = len(tempTensor)
        if numMoves == 0:
            continue
        if numMoves > maxMoves:
            tempTensor = tempTensor[:maxMoves]
        
        tempTensor = torch.tensor(tempTensor, dtype=torch.int8)
        paddingLen = maxMoves - len(tempTensor)
        
        if paddingLen > 0:
            paddedTensor = torch.full((paddingLen, 4), -2, dtype=torch.int8)
            tempTensor = torch.cat((tempTensor, paddedTensor), dim=0)

        if len(tempTensor) != 0:
            tensorList.append(tempTensor)

def save_tensor_CGOS(train_or_test, year, BOARD_SIZE, minElo):
    tensorList = []
    fill_tensor_CGOS(tensorList, train_or_test, 100, year, BOARD_SIZE, minElo)
    torch.save(tensorList, f'data_tensors_{BOARD_SIZE}x{BOARD_SIZE}/CGOS/{train_or_test}/{train_or_test}_tensor_{BOARD_SIZE}x{BOARD_SIZE}_{year}.pt')

def load_tensor_CGOS(train_or_test, year, BOARD_SIZE):
    path = f'data_tensors_{BOARD_SIZE}x{BOARD_SIZE}/CGOS/{train_or_test}/{train_or_test}_tensor_{BOARD_SIZE}x{BOARD_SIZE}_{year}.pt'
    try:
        tensor_list = torch.load(path)
        if len(tensor_list) == 0:
            return None
        return torch.stack(tensor_list)
    except Exception:
        return None

# Load model function
def load_model(model: torch.nn.Module,
                BOARD_SIZE: int) -> torch.nn.Module:
        """Takes the model and the exact path of a model and returns it after loading."""
        path=f"models_{BOARD_SIZE}x{BOARD_SIZE}/AtariU_{BOARD_SIZE}x{BOARD_SIZE}_V0.pt"
        model.load_state_dict(torch.load(f=path))

# Load model for prediction, use this only in helper functions
def load_model_predictor(model: torch.nn.Module, BOARD_SIZE: int) -> torch.nn.Module:
    """Takes the model and the exact path of a model and returns it after loading."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    path = os.path.join(base_dir, f"models_{BOARD_SIZE}x{BOARD_SIZE}", f"AtariU_{BOARD_SIZE}x{BOARD_SIZE}_V0_0.pt")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.load_state_dict(torch.load(f=path, map_location=device))
    
    return model

# save a model
def save_model(model: torch.nn.Module, BOARD_SIZE: int):
        """"Takes the model and the path. Then saves the model in the 'models' folder"""
        path = f"models_{BOARD_SIZE}x{BOARD_SIZE}"
        MODEL_PATH = Path(path)
        MODEL_PATH.mkdir(parents=True, exist_ok=True)

        MODEL_NAME = f"{model.__class__.__name__}_{BOARD_SIZE}x{BOARD_SIZE}.pt"    
        MODEL_SAVE_PATH = MODEL_PATH/MODEL_NAME

        torch.save(model.state_dict(), MODEL_SAVE_PATH)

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

        with tqdm(total=128, desc="Building Batch", leave=False) as pbar:
            while len(batch_inputs) < 128:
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

                pbar.update(1)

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
        net_loss = loss_policy + 0.01*loss_value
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
            net_loss = loss_policy + 0.01*loss_value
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


# VERY IMPORTANT BLOCK. PICK THE MODEL TO BE TRAINED
baseDir = os.path.dirname(os.path.abspath(__file__))
model_9x9.load_state_dict(torch.load(f=os.path.join(baseDir, "models_9x9/AtariU_9x9_V1_self_play_0.pt"),
                            map_location=device))
model_13x13.load_state_dict(torch.load(f=os.path.join(baseDir, "models_13x13/AtariU_13x13_V1_self_play_0.pt"),
                            map_location=device))
model_19x19.load_state_dict(torch.load(f=os.path.join(baseDir, "models_19x19/AtariU_19x19_V0_0.pt"),
                            map_location=device))

# Predictor function for passing to the CPP file
def network_predictor(X_input: list,
                    BOARD_SIZE: int,
                    override_model=None) -> Tuple[list, float]:

    """
        Takes the historical flat list from CPP, converts it to the classic PyTorch tensor and passes through the model.
        Returns the policy vector and value head as a tuple.
    """
    try:
        input_tensor = torch.tensor(X_input, dtype=torch.float32).reshape(1, 17, BOARD_SIZE, BOARD_SIZE)
        model = model_9x9
        if override_model is not None:
            model = override_model
        elif BOARD_SIZE == 13:
            model = model_13x13
        elif BOARD_SIZE == 19:
            model = model_19x19
        elif BOARD_SIZE == 9:
            model = model_9x9
        else:
            return ([], 404.0)
        model = model.to(device=device)
        with torch.inference_mode():
            model.eval()
            policy_vector_logits, value_head_logits = model(input_tensor.to(device=device))
        policy_vector_probs = torch.softmax(policy_vector_logits, dim=1)
        policy_vector_list = policy_vector_probs.squeeze().tolist()
        value_head_float = value_head_logits.item()
        return (policy_vector_list, value_head_float)
    except Exception as e:
        print(f"\n[PYTHON FATAL ERROR]: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
        
        return ([0.0] * ((BOARD_SIZE * BOARD_SIZE) + 1), 0.0)