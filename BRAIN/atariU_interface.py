import torch
import sgfmill
from sgfmill import boards, ascii_boards
from mcts import runMCTS
from helper_functions import network_predictor, prepare_board, split_and_append
import random

BOARD_SIZE = 13
KOMI = 7.5

KOMI_BY_SIZE = {9: 6.5, 13: 7.5, 19: 7.5}
EXPLORE_MOVES_BY_SIZE = {9: 8, 13: 16, 19: 26}
MAX_MOVES_BY_SIZE = {9: 160, 13: 300, 19: 550}

# 1 for black
# 2 for white

BOARD = boards.Board(BOARD_SIZE)
lastBOARD = boards.Board(BOARD_SIZE)
lastLastBOARD = boards.Board(BOARD_SIZE)
historical_moves = []       # Stores moves and color in order (0 - indexed). Latest move at the end.
self_play_list_of_moves = []    # each tuple looks like -> (the 17 channel input tensor, child_visits_normalised vector, color)

def normalize_the_list(nums: list) -> list:
    total = sum(nums)
    if(total == 0):
        return nums
    nums[:] = [x / total for x in nums]
    return nums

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

def play_random(color: int) -> list:
        """Takes input from the user, plays the move and updates the historical_queue"""
        global BOARD
        row = random.randint(0, BOARD_SIZE - 1)
        col = random.randint(0, BOARD_SIZE - 1)
        if row == -1 and col == -1:
            historical_moves.append([-1, -1, color])
            return [row, col, 1, [], 0]            # last one is PUCT Scores vector
        play_color = 'b' if color == 1 else 'w'
        try:
            opp_color_before = count_color(board=BOARD, color = (1 if color == 2 else 2))
            move = BOARD.play(row, col, play_color)
            # Implement KO
            if equality_check_for_KO():
                BOARD = lastBOARD.copy()
                return [row, col, 0, [], 0]   # indicates KO was played
            opp_color_after = count_color(board=BOARD, color = (1 if color == 2 else 2))
            historical_moves.append([row, col, color])
        except:
            return [row, col, 0, [], 0]
        
        
        return [row, col, 1, [], opp_color_before - opp_color_after]

def sample_move_by_visits(child_visits: list, board_size: int) -> tuple[int, int]:
    """
    Samples a move proportionally to MCTS visit counts (AlphaZero temperature tau = 1).
    Avoids playing low-visit blunders with high probability while preserving opening variety.
    """
    indices = [idx for idx, v in enumerate(child_visits) if v > 0]
    if not indices:
        return -1, -1
    weights = [child_visits[idx] for idx in indices]
    chosen_idx = random.choices(indices, weights=weights, k=1)[0]
    if chosen_idx == board_size * board_size:
        return -1, -1
    return chosen_idx // board_size, chosen_idx % board_size

def play_AI(
    color: int,
    model: torch.nn.Module = None,
    explore_flag: bool = False,
    add_noise: bool = False,
    allow_resign: bool = False,
    rescale_value: bool = False,
) -> list:
    """
    Runs C++ MCTS for the given color, optionally samples opening moves proportionally
    to MCTS visits, plays the move on BOARD, and logs the (state, policy, color) sample.
    Returns: [move_row + 1, move_col + 1, valid_flag, puct_scores, captures]
    """
    def bound_predictor(x_input, cpp_board_size):
        policy_probs, val = network_predictor(x_input, cpp_board_size, override_model=model)
        if rescale_value:
            # Maps supervised [0, 1] value outputs to [-1, +1] for zero-sum MCTS
            val = max(-1.0, min(1.0, 2.0 * val - 1.0))
        return (policy_probs, val)

    ((raw_row, raw_col), puct_scores, child_visits) = runMCTS(
        board=board_to_list(BOARD),
        AI_Color=color,
        lastLastBoard=board_to_list(lastLastBOARD),
        historical_moves=historical_moves,
        predictor_function=bound_predictor,
        allow_resign=allow_resign,
        add_noise=add_noise,
    )

    if raw_row == -2 or raw_col == -2:
        return [-2, -2, 0, puct_scores, 0]

    if raw_row == -3 or raw_col == -3:
        return [-3, -3, 0, puct_scores, 0]

    if explore_flag and any(v > 0 for v in child_visits):
        move_row, move_col = sample_move_by_visits(child_visits, BOARD_SIZE)
    else:
        move_row, move_col = raw_row, raw_col

    play_color = 'b' if color == 1 else 'w'
    opp_color_before = 0
    opp_color_after = 0

    if 0 <= move_row < BOARD_SIZE and 0 <= move_col < BOARD_SIZE:
        opp_color_before = count_color(board=BOARD, color=(1 if color == 2 else 2))
        try:
            BOARD.play(move_row, move_col, play_color)
            opp_color_after = count_color(board=BOARD, color=(1 if color == 2 else 2))
        except ValueError:
            # Fallback to raw greedy MCTS move if sampled move hits an sgfmill edge case
            if 0 <= raw_row < BOARD_SIZE and 0 <= raw_col < BOARD_SIZE:
                try:
                    BOARD.play(raw_row, raw_col, play_color)
                    move_row, move_col = raw_row, raw_col
                    opp_color_after = count_color(board=BOARD, color=(1 if color == 2 else 2))
                except ValueError:
                    move_row, move_col = -1, -1
                    opp_color_before = opp_color_after = 0
            else:
                move_row, move_col = -1, -1
                opp_color_before = opp_color_after = 0

    # Record training sample ONLY when MCTS produced a valid visit distribution
    if sum(child_visits) > 0:
        self_play_list_of_moves.append((
            prepare_board(
                BOARD_SIZE=BOARD_SIZE,
                game_tensor=torch.tensor(historical_moves, dtype=torch.int32),
                move_index=len(historical_moves),
                turn_color=color,
            ),
            normalize_the_list(child_visits),
            color,
        ))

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

def self_play(
    model: torch.nn.Module,
    board_size: int = None,
    rescale_value: bool = False,
) -> list:
    global BOARD, lastBOARD, lastLastBOARD, historical_moves, self_play_list_of_moves, BOARD_SIZE, KOMI
    BOARD = boards.Board(BOARD_SIZE)
    lastBOARD = boards.Board(BOARD_SIZE)
    lastLastBOARD = boards.Board(BOARD_SIZE)
    historical_moves = []
    self_play_list_of_moves = []

    if board_size is not None:
        BOARD_SIZE = board_size
    KOMI = KOMI_BY_SIZE.get(BOARD_SIZE, 7.5)
    explore_moves = EXPLORE_MOVES_BY_SIZE.get(BOARD_SIZE, 16)
    max_moves = MAX_MOVES_BY_SIZE.get(BOARD_SIZE, 300)

    color = 1   # for black
    double_pass = False
    pass_count = 0
    winner = -1
    net_captures = 0    # black_captures - white_captures
    move_cnt = 0


    while not double_pass:
        explore_flag = move_cnt < explore_moves
        move_row, move_col, valid, puct_scores, captures = play_AI(
            color=color,
            model=model,
            explore_flag=explore_flag,
            add_noise=True,
            allow_resign=False,
            rescale_value=rescale_value,
        )      # flag helps to choose other moves also, not just the most promising one.
        if(color == 1):
            net_captures += captures
        else:
            net_captures -= captures
        if(move_row == -3 and move_col == -3):
            # implies resignation
            winner = color ^ 3
            break
        if(move_row == 0 and move_col == 0):
            if(pass_count == 1):
                double_pass = True
            else:
                pass_count = 1
        else:
            pass_count = 0
        color = color ^ 3   # flip the color
        move_cnt += 1
        update_the_boards()
        if(move_cnt >= max_moves):    # change this value according to the board size
            break

    if(winner == -1):
        winner = 1 if get_score() > 0 else 2

    for i, x in enumerate(self_play_list_of_moves):
        lst = list(x)
        if(lst[-1] == winner):
            lst[-1] = 1
        else:
            lst[-1] = -1
        self_play_list_of_moves[i] = tuple(lst)

    return self_play_list_of_moves

# Return value consistency -> row, col, validity_flag, puct score table
# def play_local():
#     color = 1
#     while(1):
#         print(ascii_boards.render_board(BOARD))
#         if color == 1:
#             print("Play Human:\n")
#             move_row, move_col, valid, puct_scores, captures = play_human(color)
#             color = 2
#         else:
#             print("Play AI 2:\n")
#             move_row, move_col, valid, puct_scores, captures = play_AI(color)
#             color = 1

# play_local()