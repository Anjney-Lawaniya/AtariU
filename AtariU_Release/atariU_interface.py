import sgfmill
from sgfmill import boards
from mcts import runMCTS
from helper_functions import network_predictor

BOARD_SIZE = 13
KOMI = 7.5

# 1 for black
# 2 for white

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
            player = 'b' if color == 1 else 'w'
            if board.get(row, col) == player:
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


def update_the_boards():
    global lastLastBOARD, lastBOARD

    lastLastBOARD = lastBOARD.copy()
    lastBOARD = BOARD.copy()


def get_score():
    score = float(BOARD.area_score())      # black - white
    score -= KOMI

    return score
