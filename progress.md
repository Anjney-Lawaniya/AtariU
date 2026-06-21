# 21-06-2026 => 19:49
## Bots are just trying to stop expansion of opponent and expanding oneself. Since only number of stones are taken as score factor so far, this makes sense why making eyes and capturing the opponent stones is not a concern right now. **Img 1 => First Capture. Img 2 => Notice how white is trying to escape.** *Time per move: 45 seconds -> 9 seconds -> 2.8 seconds -> 2.57 seconds -> 1.20 seconds*
* Data Strcuture Flattening
* KO Rule Swapping
* Distillating MCTS rule to only accounting for number of visits.

<img src="progress/Screenshot 2026-06-21 195044.png"/>
<img src="progress/Screenshot 2026-06-21 195056.png"/>


# 22-06-2026 => 01:10
## *1.20 seconds* Note that the MCTS running is still intact, only the final evaluation parameter has been updated to *number of visits* solely, otherwise the UCB1 formula still holds it's existence.
* Data Strcuture Flattening
* KO Rule Swapping
* Distillating MCTS rule to only accounting for number of visits.