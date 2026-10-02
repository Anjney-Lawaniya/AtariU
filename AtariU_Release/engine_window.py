import sys
import os
import webview

import atariU_interface
import mcts

def get_ui_path():
    if getattr(sys, 'frozen', False):
        base_path = sys._MEIPASS # PyInstaller extracts files here
    else:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, 'dist', 'index.html')


class AtariUAPI:
    def initGame(self, boardSize, komiValue):
        atariU_interface.BOARD_SIZE = boardSize
        atariU_interface.KOMI = komiValue
        atariU_interface.BOARD = atariU_interface.boards.Board(boardSize)
        atariU_interface.lastBOARD = atariU_interface.boards.Board(boardSize)
        atariU_interface.lastLastBOARD = atariU_interface.boards.Board(boardSize)
        atariU_interface.historical_moves = []
        mcts.setBoardSize(boardSize)
        return 1

    def reqMove(self, row, col, isHuman, color):
        if isHuman == 1:
            playColor = 'b' if color == 1 else 'w'
            try:
                if row == -3 and col == -3:
                    return [row, col, currentBoard, []]
                if row == -1 and col == -1:
                    atariU_interface.historical_moves.append([row, col, color])
                    atariU_interface.update_the_boards()
                    currentBoard = atariU_interface.board_to_list(atariU_interface.BOARD)
                    return [row, col, currentBoard, [], 0]

                opp_color_before = atariU_interface.count_color(board=atariU_interface.BOARD, color = (1 if color == 2 else 2))
                atariU_interface.BOARD.play(row, col, playColor)
                opp_color_after = atariU_interface.count_color(board=atariU_interface.BOARD, color = (1 if color == 2 else 2))

                if atariU_interface.equality_check_for_KO():
                    atariU_interface.BOARD.play(row, col, None)
                    return [-2, -2, [], [], 0]
                
                atariU_interface.historical_moves.append([row, col, color])
                atariU_interface.update_the_boards()
                
                currentBoard = atariU_interface.board_to_list(atariU_interface.BOARD)
                return [row, col, currentBoard, [], int(opp_color_before - opp_color_after)]
            except:
                return [-2, -2, [], [], 0]
        else:
            (moveRow, moveCol), puct_scores = atariU_interface.runMCTS(
                board=atariU_interface.board_to_list(atariU_interface.BOARD),
                AI_Color=color,
                lastLastBoard=atariU_interface.board_to_list(atariU_interface.lastLastBOARD),
                historical_moves=atariU_interface.historical_moves,
                predictor_function=atariU_interface.network_predictor
            )

            # Resignation
            if moveRow == -3 and moveCol == -3:
                return [-3, -3, [], [], 0]
            
            # Legitimate pass move
            if moveRow == -1 and moveCol == -1:
                atariU_interface.historical_moves.append([moveRow, moveCol, color])
                atariU_interface.update_the_boards()
                currentBoard = atariU_interface.board_to_list(atariU_interface.BOARD)
                return [moveRow, moveCol, currentBoard, puct_scores, 0]

            # Standard valid coordinate move
            if moveRow >= 0 and moveCol >= 0:
                playColor = 'b' if color == 1 else 'w'
                opp_color_before = atariU_interface.count_color(board=atariU_interface.BOARD, color = (1 if color == 2 else 2))
                atariU_interface.BOARD.play(moveRow, moveCol, playColor)
                opp_color_after = atariU_interface.count_color(board=atariU_interface.BOARD, color = (1 if color == 2 else 2))
                atariU_interface.historical_moves.append([moveRow, moveCol, color])
                atariU_interface.update_the_boards()
                
                currentBoard = atariU_interface.board_to_list(atariU_interface.BOARD)
                return [moveRow, moveCol, currentBoard, puct_scores, int(opp_color_before - opp_color_after)]
            
            return [-2, -2, [], [], 0]
    def getScore(self):
        try:
            # Returns the single float (Black - White - Komi)
            return atariU_interface.get_score()
        except:
            return 0.0

if __name__ == '__main__':
    apiInstance = AtariUAPI()
    engineWindow = webview.create_window(title='AtariU', url=get_ui_path(), js_api=apiInstance, width=1200, height=850)
    webview.start()