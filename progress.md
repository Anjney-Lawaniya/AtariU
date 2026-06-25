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