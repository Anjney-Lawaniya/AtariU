import torch
import sgfmill
from sgfmill import boards, ascii_boards
from mcts import runMCTS
from helper_functions import network_predictor

BOARD_SIZE = 9
KOMI = 6.5

BOARD = boards.Board(BOARD_SIZE)
lastBOARD = boards.Board(BOARD_SIZE)
lastLastBOARD = boards.Board(BOARD_SIZE)
historical_moves = []       # Stores moves and color in order (0 - indexed). Latest move at the end.

def count_color(board: sgfmill.boards,
                color: int) -> int:
    """Counts the number of stones of specific color on the board."""
    color_count = 0
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            if board.get(row, col) == color:
                color_count += 1
    return color_count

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
            return [row, col, 1, [], 0]            # last one is PUCT Scores vector
        play_color = 'b' if color == 1 else 'w'
        try:
            opp_color_before = count_color(board=BOARD, color = (1 if color == 2 else 2))
            move = BOARD.play(row-1, col-1, play_color)
            opp_color_after = count_color(board=BOARD, color = (1 if color == 2 else 2))
            historical_moves.append({row-1, col-1, color})
        except:
            print(f"Invalid Move\n")
            return [row, col, 0, [], 0]
        
        # Implement KO
        if equality_check_for_KO():
            move = BOARD.play(row-1, col-1, None)
            return [row, col, 0, [], 0]   # indicates KO was played
        return [row, col, 1, [], opp_color_before - opp_color_after]

def play_AI(color: int) -> list:
    """Takes the color and passes it into the NN"""
    print("Inside play_AI function\n")
    # ------Call function here----
    (move_row, move_col), puct_scores = runMCTS(board=board_to_list(BOARD),
                                    AI_Color = color,
                                    lastLastBoard = board_to_list(lastLastBOARD),
                                    historical_moves = historical_moves,
                                    predictor_function = network_predictor)

    # assuming the move spat is correct and no error boundaries are to be handled
    play_color = 'b' if color == 1 else 'w'
    if move_row >= 0 and move_col >= 0 and move_row < BOARD_SIZE and move_col < BOARD_SIZE:
        opp_color_before = count_color(board=BOARD, color = (1 if color == 2 else 2))
        response = BOARD.play(move_row, move_col, play_color)
        opp_color_after = count_color(board=BOARD, color = (1 if color == 2 else 2))
    # -------Call ends here-------

    if move_row == -2 or move_col == -2:
        return [-2, -2, 0, puct_scores, 0]

    if move_row == -3 or move_col == -3:
            return [-3, -3, 0, puct_scores, 0]

    historical_moves.append([move_row, move_col, color])
    return [move_row + 1, move_col + 1, 1, puct_scores, opp_color_before - opp_color_after]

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
            move_row, move_col, valid, puct_scores, captures = play_human(color)
            color = 2
        else:
            print("Play AI 2:\n")
            move_row, move_col, valid, puct_scores, captures = play_AI(color)
            color = 1

# play_local()