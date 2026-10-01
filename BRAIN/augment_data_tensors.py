import torch
import glob
from tqdm import tqdm

def augment_dataset(tensor_list, BOARD_SIZE):
    augmented_tensors = []
    max_index = BOARD_SIZE - 1
    
    for game_tensor in tensor_list:
        # Mask to ensure Pass (-1) and Padding (-2) moves are completely untouched
        valid_moves_mask = (game_tensor[:, 0] >= 0) & (game_tensor[:, 1] >= 0)
        
        rows = game_tensor[:, 0].clone()
        cols = game_tensor[:, 1].clone()
        
        # Dihedral symmetry transformations (4 rotations x 2 reflections)
        transformations = [
            (rows, cols),                               # Original
            (cols, max_index - rows),                   # Rotate 90
            (max_index - rows, max_index - cols),       # Rotate 180
            (max_index - cols, rows),                   # Rotate 270
            (rows, max_index - cols),                   # Reflect Horizontal
            (max_index - rows, cols),                   # Reflect Vertical
            (cols, rows),                               # Reflect Main Diagonal
            (max_index - cols, max_index - rows)        # Reflect Anti-Diagonal
        ]
        
        for new_rows, new_cols in transformations:
            transformed_tensor = game_tensor.clone()
            transformed_tensor[valid_moves_mask, 0] = new_rows[valid_moves_mask]
            transformed_tensor[valid_moves_mask, 1] = new_cols[valid_moves_mask]
            augmented_tensors.append(transformed_tensor)
            
    return augmented_tensors

def execute_augmentation(BOARD_SIZE):
    search_paths = [
        f"data_tensors_{BOARD_SIZE}x{BOARD_SIZE}/CGOS/train/*.pt",
        f"data_tensors_{BOARD_SIZE}x{BOARD_SIZE}/CGOS/test/*.pt"
    ]
    
    for path_pattern in search_paths:
        file_list = glob.glob(path_pattern)
        for file_path in tqdm(file_list, desc=f"Processing {path_pattern}"):
            try:
                tensor_list = torch.load(file_path)
                if not tensor_list or len(tensor_list) == 0:
                    continue
                    
                augmented_list = augment_dataset(tensor_list, BOARD_SIZE)
                torch.save(augmented_list, file_path)
            except Exception as e:
                print(f"Skipping {file_path} due to error: {e}")
                continue

if __name__ == "__main__":
    execute_augmentation(BOARD_SIZE=13)
    execute_augmentation(BOARD_SIZE=19)