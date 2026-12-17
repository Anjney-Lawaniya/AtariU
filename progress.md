# 21-06-2026 => 19:49
## Bots are just trying to stop expansion of opponent and expanding oneself. Since only number of stones are taken as score factor so far, this makes sense why making eyes and capturing the opponent stones is not a concern right now. **Img 1 => First Capture. Img 2 => Notice how white is trying to escape.** *Time per move: 45 seconds -> 9 seconds -> 2.8 seconds -> 2.57 seconds -> 1.20 seconds* 9x9
* Data Strcuture Flattening
* KO Rule Swapping
* Distillating MCTS rule to only accounting for number of visits.

<img src="progress/Screenshot 2026-06-21 195044.png"/>
<img src="progress/Screenshot 2026-06-21 195056.png"/>


# 22-06-2026 => 01:10
## *1.20 seconds* Note that the MCTS running is still intact, only the final evaluation parameter has been updated to *number of visits* solely, otherwise the UCB1 formula still holds it's existence.

# 25-06-2026 => 20:00
## * Bots have become blazing fast for all three sizes of boards. I can't even track the time manually now. Introduction of better winner    calculation formulae has made a difference in the behavior. Now the bots understand the importance of empty squares. But when it's their move, they have no choice other than to play until there are no legal moves left.
## * So I introduced the *PASS*. This has made the bots ruthless, even when they are clearly winning. They still continue to play until no legal moves are left, even when the other bot is *passing* on every move. I let all that be handled by neural networks. Any more rule enforcement will be hardcoding, not machine learning.
<img src="progress/Screenshot 2026-06-25 195932.png"/>

# 26-06-2026 => 18:59
## * So next thing is feature engineering. What does an NN actually need to spit out something ? Also how many NNs ? I say there are two NNs one for value and other for policy, each takes a different thing. Lets focus on value first. Given a move the value function spits out a single value, the probability of the current color winning. Ideal values are 0 and 1, but we use probabilities. So goal 1 kinda looks clear. We need a tensor that has an entire sequence of moves and the winner of the match. We don't need score since or bot's only motto is to win and not the point margin.
## *  Next thing is the tensor input. What shape ? Simple board and player. That goes to NN. But what about the CNN ? Single channel. We need predictions per move, so each game must be split into moves and each move must be passed seperately into the NN with a label 1 if it's the winning player and label 0 if it's a losing player, given the results.
## * So our input has 1 channel that takes a 9x9 tensor, simple. Spits out the prob of winning and we compare with the label for loss.
So our input tensor can look as follows: <br>
(assume black wins) <br>
move1: 1 <br>
move2: 0 <br>
move3: 1 <br>
move4: 0... and so on. The winner is not decided in the initial moves, so they can be set to 0.5 initially. But in smaller boards, first moves matter too.

# 26-06-2026 => 23:12
## **The Architecture** <br>
### **The Input** -> each game will be made into a matrix of (numberOfMoves x 4). Each row will store the row, col, value-label, 1/0 and the policy-label, 1/0. train_tensor is a collection of all such tensors, hence giving it the shape = (numberOfGames x numberOfMoves x 4). Now focussing on each game, which is just a 2D matrix, we look at the first move and update the board, pass through NN and calculate whatever, then we look at second move (second row), update the board and pass through NN. NN takes board orientation and spits out value-label and policy label. Once this is done, loss is calculated and weights are optimized. This is one iteration. Then we move on to next game. This can be made into batches too.


# 27-06-2026 => 02:32
## Turns out above discussed architecture isn't really great, because it is move specific, the novelty-generation factor is doubtful, atleast to me. So we let the NN decide the move given a board state and tell it later if that was good. So we just pass the board and whose turn it is, which boils to (BOARD_SIZE\*BOARD_SIZE + 1 for turn) input features. And output of a policy vector and value node, which is also (BOARD_SIZE\*BOARD_SIZE + 1). But those tensor and turn scalar can't be fed in the NN, it has to be done cleverly. We make a board split into 3 channels. Look at it now as if there were 3 boards. First board contains all the stones of the current player, second board has all of opponent's stones and third board has all the indices filled with the color of current player, i.e. 1 for black and 0 for white or whatever.

# 27-06-2026 => 14:10
## One insteresting feature to be noted from DeepMind's AlphaGo Zero regarding the input tensor is that it uses the same logic as ours (or we use their logic), but in a more extensive manner. The 3 channels split in our tensor to track current player, opponent and the turn indicator has been scaled to 17 channels. This is done because of one very specific realisation that for the sake of better learning, the NN must know the historical trajectory that led the board to this state. Hence, out of 17, eight represent the stone states of current player from last eight moves, similar happens for the opponent. Trivially, the 17th channel represensts the turn.

# 01-07-2026 => 16:56
## Another problem is that, the model doesn't only take the single board state. It takes history of 16 previous moves. So even while running simulation in MCTS expansion, we need those 16 history moves, be it fake. Because our model will not spit values until it is fed data in that specific format.

# 01-07-2026 => 17:53
## This is very complex problem we are facing and not some easy. I have an idea and I will tell you how we are going to execute it.First understand the requirement. The problem boiled down right now is the fact that what arguments to pass in the runMCTS function. We made one thing very intuitive that runMCTS will take a function as argument that will help us in branching by stating the neural network's will. We know one thing that our model will not spit values until fed 16 history moves. So now the problem boils down to 16 history moves. It is helpful to note that the only place we need those 16 moves is while branching in C++ file. So C++ file must have it. Now the solution. Since we know our Python is handling the interface, so we maintain the history there itself and whenever runMCTS is called, just pass those 16 moves. Once C++ has it's absolute history table, each of the nodes can simulate a fake extension to this table while expanding. The best data structure to use for this purpose is 'queue' according to me. This job is not easy. The best way this can be achieved is by building the interface that handle the stone placement and alternate turn allowance. A python file that imposes the rules and calls runMCTS. For now we will leave the runMCTS space blank inthere and play the random move there. This will help in acheiving the goal of maintaining history table.

# 15-12-2026 => 14:29
## I finished training my 9x9 and 13x13 bots on self play. I have decided to leave 19x19 without self play becuase that will take too much compute time and its just not worth it. But guess what, the things we trained on self play are trash and I need to retrain because of the following reasons. Even after so many checks, the mcts.cpp was still scoring backwards. Now fixed it. Also supervised bots produce score from [0, 1], but self play bots produce [-1, +1] and so does the mcts.cpp. So picking a supervised model and making it self play and claiming it as RL bot gives very poor performance. Also, in supervised learning value_loss_head was weighted 0.01 and in supervised we weighted it 1. So that could have been a problem. Another problem for poor benchmark results is that during training we allowed random opening moves so that bot can explore and learn new moves. But during inference time, we shouldn't explore, instead take the most confident move. All of the above problems have been fixed (hopefully) and now I must re-train those self-play models.