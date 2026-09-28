import torch
import sgfmill
from sgfmill import boards, ascii_boards
from mcts_9x9 import runMCTS_9x9
from helper_functions import network_predictor

print(f"Board Size: \n")
BOARD_SIZE = int(input())
print(f"Komi Size: \n")
KOMI = float(input())

BOARD = boards.Board(BOARD_SIZE)
lastBOARD = boards.Board(BOARD_SIZE)
lastLastBOARD = boards.Board(BOARD_SIZE)
historical_moves = []       # Stores moves and color in order (0 - indexed). Latest move at the end.

def board_to_list(board: sgfmill.boards) -> list:
    """Takes a board in sgf format and returns a list format of the board"""
    list = []
    for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                actual_item = board.get(row, col)
                if actual_item is None:
                    list.append(0)
                elif actual_item == 'w':
                    list.append(2)
                else:
                    list.append(1)

    return list

def equality_check_for_KO():
    global BOARD, lastLastBOARD
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            one = BOARD.get(i, j)
            two = lastLastBOARD.get(i, j)
            if one != two:
                return False
    return True

def play_human(color: int) -> list:
        """Takes input from the user, plays the move and updates the historical_queue"""
        row = int(input())
        col = int(input())
        if row == -1 and col == -1:
            return [row, col, 1]
        play_color = 'b' if color == 1 else 'w'
        try:
            move = BOARD.play(row-1, col-1, play_color)
            historical_moves.append({row-1, col-1, color})
        except:
            print(f"Invalid Move\n")
            return [row, col, 0]
        
        # Implement KO
        if equality_check_for_KO():
            move = BOARD.play(row-1, col-1, None)
            return [row, col, 0]   # indicates KO was played
        return [row, col, 1]

def play_AI(color: int) -> list:
    """Takes the color and passes it into the NN"""
    print("Inside play_AI function\n")
    # ------Call function here----
    move_row, move_col = runMCTS_9x9(board=board_to_list(BOARD),
                                    AI_Color = color,
                                    lastLastBoard = board_to_list(lastLastBOARD),
                                    historical_moves = historical_moves,
                                    predictor_function = network_predictor)

    # assuming the move spat is correct and no error boundaries are to be handled
    play_color = 'b' if color == 1 else 'w'
    if move_row >= 0 and move_col >= 0:
        response = BOARD.play(move_row, move_col, play_color)
    # -------Call ends here-------

    historical_moves.append([move_row, move_col, color])
    return [move_row + 1, move_col + 1, 1]

def update_the_boards():
    global lastLastBOARD, lastBOARD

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
        # move_row, move_col, valid = play_AI(color)
        move_row, move_col, valid = play_human(color)
        if valid:
            flag = 1 - flag
            print(f"AI 1 move: ({move_row},{move_col})")
            update_the_boards()
        else:
            continue
    else:
        # play AI
        print(f"Play AI 2: \n")
        move_row, move_col, valid = play_AI(color)
        if valid:
            flag = 1 - flag
            print(f"AI 2 move: ({move_row},{move_col})")
            update_the_boards()
        else:
            continue




calculate_winner()
