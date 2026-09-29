import torch
import sgfmill
from sgfmill import boards, ascii_boards
from mcts_9x9 import runMCTS_9x9
from helper_functions import network_predictor

BOARD_SIZE = 9
KOMI = 6.5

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
            historical_moves.append({-1, -1, color})
            return [row, col, 1, []]            # last one is PUCT Scores vector
        play_color = 'b' if color == 1 else 'w'
        try:
            move = BOARD.play(row-1, col-1, play_color)
            historical_moves.append({row-1, col-1, color})
        except:
            print(f"Invalid Move\n")
            return [row, col, 0, []]
        
        # Implement KO
        if equality_check_for_KO():
            move = BOARD.play(row-1, col-1, None)
            return [row, col, 0, []]   # indicates KO was played
        return [row, col, 1, []]

def play_AI(color: int) -> list:
    """Takes the color and passes it into the NN"""
    print("Inside play_AI function\n")
    # ------Call function here----
    (move_row, move_col), puct_scores = runMCTS_9x9(board=board_to_list(BOARD),
                                    AI_Color = color,
                                    lastLastBoard = board_to_list(lastLastBOARD),
                                    historical_moves = historical_moves,
                                    predictor_function = network_predictor)

    # assuming the move spat is correct and no error boundaries are to be handled
    play_color = 'b' if color == 1 else 'w'
    if move_row >= 0 and move_col >= 0:
        response = BOARD.play(move_row, move_col, play_color)
    # -------Call ends here-------

    if move_row == -2 or move_col == -2:
        return [-2, -2, 0, puct_scores]

    historical_moves.append([move_row, move_col, color])
    return [move_row + 1, move_col + 1, 1, puct_scores]

def update_the_boards():
    global lastLastBOARD, lastBOARD

    lastLastBOARD = lastBOARD.copy()
    lastBOARD = BOARD.copy()

def get_score():
    score = float(BOARD.area_score())      # black - white
    score -= KOMI

    return score


# Return value consistency -> row, col, validity_flag, puct score table
def play_local():
    color = 1
    while(1):
        print(ascii_boards.render_board(BOARD))
        if color == 1:
            print("Play Human:\n")
            move_row, move_col, valid, puct_scores = play_human(color)
            color = 2
        else:
            print("Play AI:\n")
            move_row, move_col, valid, puct_scores = play_AI(color)
            color = 1

# play_local()