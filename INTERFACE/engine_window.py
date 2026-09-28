import webview
import torch
import time
import sys
import os


p = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'BRAIN'))
sys.path.append(p)

import mcts_9x9

# Import your neural network and board prep functions from your existing brain files
# from your_model_file import model_9x9, network_predictor, prepare_board 

class AtariUAPI:
    def __init__(self):
        self.sz = 9
        self.km = 6.5
        self.turn_color = 2 # Assuming AI plays White (2) for now

    def processClick(self, r, c):
        v = self.gE.playHuman(r, c)
        if not v:
            return {"err": 1}
            
        aM = self.gE.triggerAi()
        cB = self.gE.getBoardState()
        
        return {
            "err": 0,
            "b": cB,
            "aiR": aM[0],
            "aiC": aM[1]
        }

if __name__ == '__main__':
    # Initialize your PyTorch model here so it only loads into memory once
    # model_9x9.load_state_dict(torch.load('your_weights.pth'))
    # model_9x9.eval() 
    
    api = AtariUAPI()
    window = webview.create_window(title='AtariU Go Engine', url='http://localhost:5173', js_api=api, width=1200, height=850)
    webview.start(debug=True)