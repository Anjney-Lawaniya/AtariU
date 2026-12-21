# AtariU: Multi-Board AlphaZero-Inspired Go (Weiqi) Engine

**AtariU** is a Go (Weiqi) playing engine and Windows desktop application supporting **9×9**, **13×13**, and **19×19** boards. Inspired by DeepMind's **AlphaGo** and **AlphaGo Zero** architectures, it combines a **C++17 Monte Carlo Tree Search (MCTS)** engine with a **19-block PyTorch deep residual neural network**, trained via supervised pretraining followed by iterative self-play on GPU (NVIDIA RTX 4060, 16 GB RAM).

For desktop distribution, the trained models are exported to **ONNX Runtime (CPU)** and bundled with a React/Vite frontend via PyWebView, requiring **no Python, PyTorch, or GPU** to play.

---

## Download & Play (Windows)

**[Download AtariU (`AtariU.exe`) - Latest Release](https://github.com/Anjney-Lawaniya/AtariU/releases/latest)**

1. Download **`AtariU.exe`** from the Latest Release page.
2. Double-click `AtariU.exe` to launch.

**App Features:** 9×9, 13×13, and 19×19 boards • 6.5 / 7.5 Komi selector • Adjustable main & increment timers • Real-time area score estimation • Slide-out neural network policy probability heatmap.

---

## Benchmark Results (50 MCTS Simulations / Move)

### External Benchmarks vs. GNU Go 3.8 (Level 10, Full Strength)

| Board Size | Komi | Shipping Model | Value Scale | Score vs. GNU Go L10 | Win Rate | Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **9×9** | 6.5 | `AtariU_9x9_V1_self_play_0` | Native `[-1, +1]` | **4-0** | **100.0%** | Avg winning margin `+23.5` pts (`_2` & `_4` also 4-0) |
| **13×13** | 7.5 | `AtariU_13x13_V1_self_play_0` | Native `[-1, +1]` | **2-2** | **50.0%** | Wins as both Black and White |
| **19×19** | 7.5 | `AtariU_19x19_V0_0` | `2v - 1` | **1-1** | **50.0%** | Forced GNU Go L10 resignation (`B+R` / `W+R`) |

### Internal Round-Robin Arenas (Bradley-Terry Elo, Baseline `V0_0` = 1000.0)

* **9×9 Arena (8 models, 28 games/model):** `AtariU_9x9_V1_self_play_0` ranked **#1 at 1262.9 Elo (+262.9 Elo, 64.3% win rate)**; `AtariU_9x9_V1_self_play_4` ranked **#2-tied at 1239.3 Elo (+239.3 Elo, 60.7% win rate)**.
* **13×13 Arena (7 models, 24 games/model):** `AtariU_13x13_V1_self_play_0` ranked **#1 at 1277.0 Elo (+277.0 Elo, 79.2% win rate, 19/24)**.

---

## Technicalities

### Architecture & C++ MCTS Core

* **Neural Network (`AtariU_V0`):** 19-block residual convolutional network (PyTorch) dynamically parameterized for board size $N \in \{9, 13, 19\}$.
* **Input Representation:** 17-channel spatial tensor ($17 \times N \times N$) encoding the last 8 board states split into current-player and opponent binary stone planes (16 planes) plus 1 turn-color plane.
* **Dual Outputs:**
  * **Policy Head:** Logits over $N^2 + 1$ actions (all intersections + pass: 82 for 9×9, 170 for 13×13, 362 for 19×19), normalized via Softmax.
  * **Value Head:** `Tanh` scalar predicting expected outcome from the side-to-move's perspective.
* **Custom C++17 MCTS (`mcts.cpp` via Pybind11):**
  * PUCT tree selection ($Q + c_{\text{puct}} \cdot P \cdot \frac{\sqrt{N_{\text{parent}}}}{1 + N}$, with $c_{\text{puct}} = 2.0$) and alternating-sign zero-sum value backpropagation.
  * Legal-move prior re-normalization ($\sum P_{\text{legal}} = 1.0$) after masking occupied, suicide, and Ko intersections.
  * Complete Go rules inside tree lookahead: stack-based DFS liberty counting, multi-group captures (including zero-liberty capturing moves/snapbacks), depth-accurate simple Ko enforcement, and exact 17-channel history replay.
  * Root Dirichlet Noise ($0.75 P + 0.25\,\text{Dir}(\alpha)$, board-scaled: $\alpha = 0.15$ on 9×9, $0.07$ on 13×13, $0.03$ on 19×19) toggled on only during self-play and off during evaluation/gameplay.

---

### Supervised Training

Supervised pretraining bootstraps strong opening, shape, and tactical priors from archived SGF game records before self-play begins.

| Parameter | Configuration |
| :--- | :--- |
| **Input & Targets** | 17-channel history tensor; one-hot next-move policy target ($N^2 + 1$); binary game outcome value target in `{0, 1}` (`1` if current player won, `0` otherwise) |
| **Batch Size** | `128` randomly sampled board positions per batch |
| **Policy Loss** | `CrossEntropyLoss(policy_logits, y_policy)` |
| **Value Loss** | `MSELoss(value_pred, y_value)` |
| **Combined Loss** | `loss_policy + 0.01 * loss_value` |
| **Learning Rate Schedule** | Stepped after every epoch via PyTorch LR scheduler (`scheduler.step()`) |
| **Augmentation & Stages** | 8-way dihedral symmetry (4 rotations × 2 reflections) applied consistently to states and policy targets across progressive stages (`V0_0` → `V0_1_augmented` → `V0_2_augmented_epochs` on 9×9; `V0_0` on 13×13 and 19×19) |

* **19×19 Inference Scaling:** Because `AtariU_19x19_V0_0` ships directly from supervised training (`[0, 1]` value outputs), inference applies $v' = \text{clip}(2v - 1, -1, 1)$ to align its value head with zero-sum `[-1, +1]` MCTS.

---

### Self-Play Training

Self-play uses a **3-phase pipeline** that transitions the supervised checkpoints onto zero-sum `{-1, +1}` game outcomes without disrupting the pretrained 19-block ResNet trunk.

#### Phase 1: Warm-Fill Replay Buffer
* Generated **3 initial chunks** directly from the supervised baseline (`AtariU_9x9_V0_2_augmented_epochs.pt` for 9×9; `AtariU_13x13_V0_0.pt` for 13×13) with inference-time `2v - 1` value rescaling enabled so initial calibration games are played at full strength.
* **9×9:** 3 chunks × 50 games = **150 games** (Komi `6.5`, max `160` moves).
* **13×13:** 3 chunks × 30 games = **90 games** (Komi `7.5`, max `300` moves).

#### Phase 2: Frozen-Trunk Value-Head Calibration
* Froze all weights in the 19-block ResNet trunk and `policy_head` (`requires_grad = False`, locking trunk `BatchNorm2d` running statistics in `.eval()` mode) and trained **only `model.value_head`** on the `{-1, +1}` outcomes from the warm-fill buffer.
* **Epochs:** `5`
* **Optimizer & LR:** `AdamW`, **`lr = 1e-3`**, `weight_decay = 1e-4`, gradient norm clipping (`max_norm = 1.0`), `batch_size = 64`
* **Loss Function:** `MSELoss(value_pred, outcome)` on `{-1, +1}` targets
* **Output:** `AtariU_9x9_V1_self_play_0.pt` and `AtariU_13x13_V1_self_play_0.pt` (native `[-1, +1]` value heads; ranked #1 in both internal arenas).

#### Phase 3: Iterative Joint Self-Play Loop
* Unfroze all parameters and ran iterative self-play chunk generation + sliding-window training with native `[-1, +1]` inference (`rescale_value = False`), Root Dirichlet Noise, visit-proportional opening move sampling ($\tau = 1$ for the first `8` moves on 9×9 and `16` moves on 13×13; greedy argmax afterward), resignations disabled for exact Chinese area-scored labels, and 8-way dihedral symmetry augmentation on every batch.

| Parameter | 9×9 Self-Play | 13×13 Self-Play |
| :--- | :---: | :---: |
| **Starting Checkpoint** | `AtariU_9x9_V1_self_play_0.pt` | `AtariU_13x13_V1_self_play_0.pt` |
| **MCTS Simulations / Move** | `50` | `50` |
| **Self-Play Iterations** | `6` (checkpoints `_2`, `_4`, `_6`) | `8` (checkpoints `_2`, `_4`, `_6`, `_8`) |
| **Games per Chunk** | `50` | `30` |
| **Sliding Replay Window** | `10` chunks | `8` chunks |
| **Epochs per Iteration** | `2` | `2` |
| **Batch Size** | `64` | `64` |
| **Optimizer** | `AdamW` (`weight_decay = 1e-4`) | `AdamW` (`weight_decay = 1e-4`) |
| **Learning Rate** | **`5e-5`** | **`3e-5`** |
| **Gradient Clipping** | `max_norm = 1.0` | `max_norm = 1.0` |
| **Policy Loss** | `CrossEntropyLoss(policy_logits, mcts_visit_probs)` | `CrossEntropyLoss(policy_logits, mcts_visit_probs)` |
| **Value Loss** | `MSELoss(value_pred, outcome)` | `MSELoss(value_pred, outcome)` |
| **Combined Loss** | `loss_policy + 0.25 * loss_value` | `loss_policy + 0.25 * loss_value` |

---

## Dataset

* **[Computer Go Dataset (`yenw/computer-go-dataset`)](https://github.com/yenw/computer-go-dataset)**
  A curated open-source collection of Smart Game Format (`.sgf`) Go game records spanning multiple board sizes and high-level play. Archives are extracted, filtered, and converted into fixed-length `int8` move tensors by `BRAIN/helper_functions.py` for supervised pretraining.

*(Datasets removed due to large size)*

---

## References

AtariU's dual-head residual architecture, PUCT tree search, and supervised-to-self-play training methodology are based on DeepMind's two landmark Go papers:

1. **AlphaGo (2016):** David Silver, Aja Huang, Chris J. Maddison, et al., *"Mastering the game of Go with deep neural networks and tree search"*, **Nature**, Vol. 529, pp. 484-489 (2016). [DOI: 10.1038/nature16961](https://doi.org/10.1038/nature16961)
2. **AlphaGo Zero (2017):** David Silver, Julian Schrittwieser, Karen Simonyan, et al., *"Mastering the game of Go without human knowledge"*, **Nature**, Vol. 550, pp. 354-359 (2017). [DOI: 10.1038/nature24270](https://doi.org/10.1038/nature24270)

---

## Repository Structure

```text
AtariU/
├── BRAIN/                  # Core C++ MCTS, PyTorch network, training, GTP bridge & benchmarks
├── INTERFACE/              # React + Vite + Tailwind CSS desktop Go board frontend
├── AtariU_Release/         # PyTorch-free ONNX Runtime wrapper & PyInstaller .exe bundler
├── progress/               # Experiment logs, milestones, and development notes
├── mcts.cpp                # Root reference copy of the C++ MCTS source
├── old_mcts.h              # Earlier standalone C++ MCTS prototype header
├── playableBoard.cpp       # Early standalone C++ Go board rules prototype
├── goals.txt               # Project roadmap and milestones
├── progress.md             # Chronological engineering log
└── .gitignore              # Root ignore rules (excludes venvs, datasets, weights, build outputs)
```

### What Each Folder Holds & Does

* **`BRAIN/`** - Engine research, training, and benchmarking workspace:
  * `mcts.cpp` & `setup.py`: C++17 MCTS engine and Pybind11 build script (compiles to `mcts*.pyd`).
  * `atariU_architectures.py`: 19-block PyTorch ResNet (`AtariU_V0`).
  * `helper_functions.py`: All the helpful function reside in this, including the main `network predictor` function.
  * `atariU_interface.py`: `sgfmill` board rules wrapper, Ko/capture validation, visit-proportional opening sampler, and self-play game driver.
  * `atariU_self_play_chunk_generator.py`, `atariU_self_play_trainer.py`, & orchestrator: 3-phase self-play buffer builder, frozen-trunk value calibrator, and sliding-window trainer.
  * `atariU_gtp.py`, `atariU_gtp_benchmark.py`, & `atariU_arena.py`: GTP v2 engine bridge (Sabaki / GNU Go compatible), multi-board GNU Go benchmark harness, and Bradley-Terry Elo round-robin arena.
  * `outputs/`: Saved `.txt` / `.csv` leaderboard summaries from GNU Go benchmarks and internal arenas.
  * *(Gitignored runtime folders: `datasets_*`, `data_tensors_*`, `models_*`, `self_play_data_*`.)*
* **`INTERFACE/`** - Desktop GUI frontend:
  * React + Vite + Tailwind CSS application (`src/App.jsx`, `src/IntroCinematic.jsx`) communicating with Python through `window.pywebview.api`.
  * Provides board rendering (9×9, 13×13, 19×19), star points, adjustable main/increment timers, 6.5 / 7.5 Komi selector, sound effects, and a collapsible neural network policy heatmap.
* **`AtariU_Release/`** - Bundling workspace (no PyTorch):
  * `engine_window.py`: PyWebView host exposing `AtariUAPI` (`initGame`, `reqMove`, `getScore`) to the built Vite frontend.
  * `helper_functions.py`: Minimal `onnxruntime` (CPU) + `numpy` inference wrapper with numerically stable Softmax and `2v - 1` value scaling for 19×19.
  * `atariU_interface.py`: Stripped-down `sgfmill` board state helper with zero PyTorch imports.
  * `AtariU.spec`, `atariU_logo.ico`, & `command_for_build.txt`: PyInstaller single-file Windows `.exe` packaging configuration.
  * *(Gitignored runtime folders: `.venv_tiny/`, `models/` for `.onnx` weights, `ui_dist/` for built frontend assets, `build/`, and `dist/`.)*
* **`progress/`** - Engineering notes and milestone snapshots recorded during development.

---

## Local Setup Directions

### Prerequisites
* **Python 3.13** with C++ build tools (MSVC / Visual Studio Build Tools on Windows) for Pybind11 compilation
* **Node.js (v18+) & npm** for the React/Vite frontend
* **Optional:** CUDA-capable NVIDIA GPU (only needed for training in `BRAIN/`; the desktop app runs on CPU via ONNX Runtime)

### 1. Clone the Repository
```bash
git clone [https://github.com/Anjney-Lawaniya/AtariU.git](https://github.com/Anjney-Lawaniya/AtariU.git)
cd AtariU
```

### 2. Build the C++ MCTS Extension (`BRAIN/`)
```bash
cd BRAIN
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch pybind11 sgfmill numpy tqdm matplotlib
python setup.py build_ext --inplace
```

### 3. Build the Frontend (`INTERFACE/`)
```bash
cd ../INTERFACE
npm install
# Dev server (http://localhost:5173):
npm run dev
# Production static build (outputs to INTERFACE/dist/):
npm run build
```

### 4. Run or Bundle the Standalone App (`AtariU_Release/`)
1. Create a minimal virtual environment without PyTorch:
   ```bash
   cd ../AtariU_Release
   python -m venv .venv_tiny
   .\.venv_tiny\Scripts\Activate.ps1
   pip install onnxruntime numpy sgfmill pywebview pyinstaller
   ```
2. Copy the compiled `BRAIN/mcts*.pyd` into `AtariU_Release/`.
3. Place the exported ONNX models (`AtariU_9x9.onnx`, `AtariU_13x13.onnx`, `AtariU_19x19.onnx` and their `.onnx.data` files) in `AtariU_Release/models/`.
4. Copy the built frontend (`INTERFACE/dist/*`) into `AtariU_Release/ui_dist/`.
5. Test locally or package `AtariU.exe`:
   ```bash
   # Run locally from source:
   python engine_window.py

   # Bundle standalone AtariU.exe (outputs to AtariU_Release/dist/AtariU.exe):
   pyinstaller --noconsole --onefile --name AtariU --icon=atariU_logo.ico --add-data "ui_dist;dist" --add-data "models;models" engine_window.py
   ```

---

## Author & Contact

**Anjney Lawaniya**  
Email: [anjneylawaniya@gmail.com](mailto:anjneylawaniya@gmail.com)  
GitHub: [Anjney-Lawaniya](https://github.com/Anjney-Lawaniya)
