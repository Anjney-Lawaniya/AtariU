import torch
import sgfmill
from sgfmill import boards, ascii_boards
import sys
sys.path.append('../') 
# from mcts_9x9 import runMCTS_9x9
from atariU_architectures import AtariU_9x9_V0

model_9x9 = AtariU_9x9_V0(input_shape=17)

print(f"Board Size: \n")
BOARD_SIZE = int(input())
print(f"Komi Size: \n")
KOMI = float(input())

BOARD = boards.Board(BOARD_SIZE)
lastBOARD = boards.Board(BOARD_SIZE)
lastLastBOARD = boards.Board(BOARD_SIZE)
historical_queue = []
for _ in range(8):
    historical_queue.append(BOARD.copy())

def split_and_append(single_list: sgfmill.boards,      # Split single_list and append into input_list
                    input_list: list,
                    color: int):
    X = [[0 for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
    Y = [[0 for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            actual_item = single_list.get(row, col)
            if actual_item is None:
                continue
            if (actual_item == 'b' and color == 1) or (actual_item == 'w' and color == 2):
                X[row][col] = 1
            else:
                Y[row][col] = 1

    input_list.append(torch.tensor(X, dtype=torch.float32))
    input_list.append(torch.tensor(Y, dtype=torch.float32))

    return 

def equality_check_for_KO():
    global BOARD, lastLastBOARD
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            one = BOARD.get(i, j)
            two = lastLastBOARD.get(i, j)
            if one != two:
                return False
    return True

def play_human(color: int):
        row = int(input())
        col = int(input())
        if row == -1 and col == -1:
            return 1
        play_color = 'b' if color == 1 else 'w'
        try:
            move = BOARD.play(row-1, col-1, play_color)
        except:
            print(f"Invalid Move\n")
            return 0
        
        # Implement KO
        if equality_check_for_KO():
            move = BOARD.play(row-1, col-1, None)
        return 1

def play_AI(
        historical_queue_local: list,
        color: int):
    # Convert the board queue into tensors  -> Remember that the queue is reversed, latest board is in the end;
    # 17 x BOARD_SIZE x BOARD_SIZE
    # input tensor = 16 history tensors + 1 turn tensor

    input_list = []
    for single_list in historical_queue_local:
        split_and_append(single_list=single_list,
                        input_list=input_list,
                        color=color)
        
    input_list.reverse()
    play_color = 'b' if color == 1 else 'w'
    input_list = input_list + [torch.full(size=(BOARD_SIZE, BOARD_SIZE), fill_value=color)]

    input_tensor = torch.stack(input_list)

    """
        First, we gotta define the function that takes this input_tensor
        Now we just gotta call MCTS and accept the move it throws out
    """


def update_the_queue():
    global historical_queue, lastLastBOARD, lastBOARD
    historical_queue.pop(0)
    historical_queue.append(BOARD)

    lastLastBOARD = lastBOARD.copy()
    lastBOARD = BOARD.copy()


def calculate_winner():
    score = float(BOARD.area_score())      # black - white
    score -= KOMI

    if score < 0:
        print(f"White wins by {-score} points\n")
    else:
        print(f"Black wins by {score} points\n")


flag = int(1)

while(1):
    color = 1 if flag == 1 else 2
    print(ascii_boards.render_board(BOARD))
    if(flag):
        # Play human
        print(f"Play AI 1: \n")
        move, valid = play_AI(historical_queue, color)
        if valid:
            flag = 1 - flag
            print(f"AI 1 move: {move}")
            update_the_queue()
        else:
            continue
    else:
        # play AI
        print(f"Play AI 2: \n")
        move, valid = play_AI(historical_queue, color)
        if valid:
            flag = 1 - flag
            print(f"AI 2 move: {move}")
            update_the_queue()
        else:
            continue




calculate_winner()
