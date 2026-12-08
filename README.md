# Yuri-A-Matic

A reinforcement-learning bot that plays the roguelike *Monster Lily* by reading the screen and pressing keys.
training runs in Docker (at most 3 games in parallel); `./rebuild_bots.sh` is the single launcher.

## 1. Quick start

```
./rebuild_bots.sh                  			# menu
./rebuild_bots.sh worker           			# stage 1: train the goal-conditioned worker
./rebuild_bots.sh watch            			# play the newest trained model on screen, VNC on localhost:5900
docker compose logs -f trainer --tail=100	# Without logs you will go insane before it finishes
```

| Command | What it does |
|---|---|
| `worker` | Trains one recurrent policy that is told a goal and rewarded for progress on it. |
| `manager [worker.zip]` | Trains a learned manager (PPO) that chooses goals; the worker is frozen. |
| `flat` / `flat-nomem` | Baselines: no goals; with / without the LSTM. |
| `watch [model.zip]` | Plays a model on screen. Rule-based manager unless `MANAGER=models/manager_final.zip`. |
| `probe` | Times torch's CPU math under each thread / kernel setting (diagnostic). |
| `shell`, `test`, `build` | Shell in the container, unit tests, image rebuild only. |

Options (environment variables): `ENVS` (1-3 games), `STEPS`, `LOG_IMAGES=0`, `P_RANDOM_GOAL`, `PRUNE=1`, `TORCH_THREADS`,
`ORTHO_INIT=1`, `TORCH_ENV_PROBE=0`, `STALL_DUMP_S`. Reward weights: `R_DEPTH`, `R_EXPLORE`, `R_STAIRS_SEEN`, `R_HP_LOSS`,
`R_FOUNTAIN`, `FOUNTAIN_CAP`, `ENCHANT_REWARD_SCALE`, `ENCHANT_EXPONENT`. Timing: `KEY_DELAY`. See `teacher.txt` for copy-paste commands.

Pipeline: `worker` -> (`manager`) -> `watch`. Checkpoints land in `models/` (`worker_<n>_steps.zip` every 30,000 steps,
`worker_final.zip` at the end); TensorBoard logs in `tensorboard/` (`tensorboard --logdir tensorboard`).
Never run `python train.py` on the host: torch, stable-baselines3, Xvfb and the game libraries live in the image.

## 2. How the bot works

```
 game window (Xvfb :99/:100/:101)
        |  mss screenshot (1920x1080)
 screen_parser / glyph_reader / screen_classifier      read the 64x30 text grid, HUD, messages, screen type
        |  state dict (map, ui, messages, screen_type ...)
 monster_lily_env.MonsterLilyEnv                        keys via xdotool, reward, menus, inventory macros
        |
 gym_wrapper.MonsterLilyGymWrapper                      {"map": planes, "vec": scalars}, truncation
        |
 hierarchy.GoalWorkerEnv  /  hierarchy.ManagerEnv       goals and goal shaping
        |
 train.py: SubprocVecEnv + VecNormalize + RecurrentPPO / PPO
```

### Perception
The game draws a 64x30 grid of 10x12 glyphs scaled 3x. Characters are decoded by exact glyph matching (`glyph_seed.json`
plus glyphs learned at run time); a row containing an unknown glyph falls back to Tesseract OCR, and the dictionary learns the
glyph once 3 OCR readings agree. Learned glyphs are shared by all workers and persist in `data/glyphs_learned.json`
(mounted volume: keep it between runs). The seed lacks digits 5, 8 and 9 and several punctuation marks, so early runs use OCR more.
The map window is 27x12 cells centred on the player.

### Actions (13)
`0 UP, 1 DOWN, 2 LEFT, 3 RIGHT, 4 WAIT, 5 DESCEND, 6 PICKUP, 7 PEE, 8 OPEN_INV, 9 CANCEL, 10 USE_ITEM, 11 EQUIP_BEST,
12 DROP_WORST_ARMOR`. Inventory actions read the item list from the screen (letters differ per item). CANCEL only sends Escape
while a menu is open, because Escape in plain gameplay opens Save-and-Quit.

### Observation
* `map`: 14 binary planes x 12 x 27 (unexplored, wall, floor, player, stairs, altar, fountain, item pile, item symbol, door,
  unknown, monster, alerted monster, lusted monster). Alerted / lusted colour tags are kept.
* `vec`: 18 normalised scalars (HP fraction, max HP, level, floor, detected, rash, purity, AC, inventory flags, inventory fill,
  enchant total, monster counts, steps on floor, stairs / item / altar in view) + previous action (one-hot) + goal (one-hot) + goal age.
* Non-gameplay screens (inventory, dialogs) keep showing the last known map.

### Policy and memory
`LilyExtractor` (CNN over the planes + MLP over the scalars, `roguebot/core/policy.py`) feeds an LSTM (`RecurrentPPO`,
sb3-contrib), so the agent remembers beyond the 27x12 window. `--no-memory` gives plain PPO. Rewards are normalised by `VecNormalize`.
Orthogonal weight initialisation is off by default (see Troubleshooting).

### Rewards (per step)
| Event | Reward |
|---|---|
| Each step | -0.05 |
| New deepest floor (read twice in a row, jump <= 2) | +25 (`R_DEPTH`) |
| Newly known map cell (per-floor high-water mark) | +0.02 (`R_EXPLORE`) |
| Stairs first seen on a floor | +1 (`R_STAIRS_SEEN`) |
| Level up / max HP up | +50 / +30 |
| HP lost | -10 x lost / max HP (`R_HP_LOSS`) |
| Low HP (<50%) with an alerted monster adjacent | -2 |
| Detected / rash / purity status | -0.5 / -1 / +0.5 |
| Altar offering message / learned Feisty | +5 / +10 |
| Enchantment total reaches a new high | scale x (new - best)^1.25, only on new highs (cannot be farmed) |
| On an altar: PEE with purity requirement / killed with death requirement | +15 / +30 (wrong one -2) |
| WAIT on a fountain (max 3 per episode) | +5 |
| Modal dialog / inventory open | -0.1 / -0.01 (inventory forced shut after 40 steps) |
| Death | -200 |

The tile under the player is tracked from the move direction (the map cell under the player always shows `@`).
The altar requirement wording ("purity" / "death") is a guess: the first matching message is logged as `[Env] altar message ...`.
Check it against the real text. A HUD that cannot be read is flagged invalid and never treated as a change in HP or level.
Episodes end on death or after 15,000 steps (reported as truncation).

### Hierarchy (`roguebot/core/hierarchy.py`)
* **Goals:** EXPLORE, DESCEND, LOOT, GEAR, RECOVER, ALTAR, each with a step budget (96 / 64 / 48 / 12 / 64 / 48).
* **Worker (moment to moment):** one policy over the 13 actions, told the goal and rewarded with a small shaping term. Distance
  shaping is a potential difference, so it cannot be farmed; reaching the goal gives a bonus and ends it.
* **Manager (long-term strategy):** picks the next goal on completion, timeout or interrupt (low HP with an alerted monster adjacent).
  `HeuristicManager` is a readable rule list (recover below 40% HP, one GEAR pass per bag change, loot visible items when calm,
  descend when stairs are known, HP >= 60% and 150+ steps spent on the floor, otherwise explore). `--stage manager` replaces it
  with a PPO manager trained on goal-level steps with the worker frozen; its reward is the plain game reward.
* Stage 1 mixes in `P_RANDOM_GOAL` (default 0.3) random goals so the worker learns every skill.
* The goal budgets, the descend rule and the shaping weights are starting values, not tuned.

## 3. Training time

Measured on the first working run (`worker`, 3 games, RecurrentPPO, 768 steps per iteration):
2,304 steps in 1,613 s, i.e. 1.43 steps/s overall (SB3 prints `fps 1`) including startup. Startup (probe, model, first reset with
settings verification) is estimated at 1-5 minutes, so the steady-state rate is about 1.5-1.75 steps/s for all workers together,
which is 1.7-2.1 s per step per game.

| Total steps | at 1.43 steps/s (measured, with startup) | at 1.75 steps/s (best case) |
|  100,000  |  19 h |  16 h |
|  300,000  | 2.4 d | 2.0 d |
| 1,000,000 | 8.1 d | 6.6 d |
| **2,000,000** | **16.2 d** | **13.2 d** |

Plan for roughly 13-16 days of continuous running for 2 million steps, plus the manager stage afterwards. The cost is
the time per game step, not the network: the fixed key and screen-settle waits are about 0.2 s and glyph reading about 20 ms,
so the remaining ~1.5 s per step is somewhere else (OCR fallbacks, inventory scans after pickups, loading waits).
Look at the `[Perf :99]` lines in the log: they give milliseconds per step by phase (key / settle / perceive / macro) plus OCR calls
and cache hits. What a faster step would give with 3 games:

| Seconds per step per game | Total steps/s | 2,000,000 steps |
| 2.0  | 1.5 |  15 d |
| 1.0  |  3  | 7.7 d |
| 0.5  |  6  | 3.9 d |
| 0.25 |  12 | 1.9 d |

Practical order: run a 100,000-step trial first (about 16-19 h) and check `rollout/ep_rew_mean`, the `new floor` lines and the
`[Perf]` numbers before committing to a long run. Games cannot exceed 3 in parallel without adding displays in the Dockerfile.

## 4. Troubleshooting

* **Startup stuck.** The trainer prints each phase (`[Training] ...`) and `still: <phase> (Ns)` every 30 s, plus Python stacks every
  90 s until training starts. From the host: `docker compose top`, `docker compose kill -s USR1 trainer` (stack dump now),
  `docker compose logs trainer | grep -A25 "most recent call first"`.
* **torch hangs at 100% CPU of one core.** Seen once: a QR / matmul ran 17+ minutes. Startup now tries several thread / kernel
  settings in subprocesses (`[TorchEnv] using '<name>'`; this machine needed `single-threaded math`) and remembers the winner in
  `data/torch_env.json`. `./rebuild_bots.sh probe` prints the table. `TORCH_ENV_PROBE=0` skips the probe.
* **No `[Training]` line at all.** The container runs an older `train.py`: extract the newest archive and rebuild.
* **OCR backend.** `EasyOCR unavailable` is expected; Tesseract on CPU is used.
* **Unknown screens.** Frames the classifier cannot name are saved in `logs/feedback/`; label them with `tools/label_screen.py` (see `teacher.txt`).
* **Old checkpoints** from before this version do not load (new observation and action space).
* **Docker pruning** of all stopped containers / images / networks is off unless `PRUNE=1`.

## 5. Layout

```
rebuild_bots.sh  docker-compose.yml  Dockerfile  teacher.txt  README.md  CHANGES.md
train.py  watch.py  gym_wrapper.py
roguebot/adapters/   monster_lily_env.py  screen_parser.py  glyph_reader.py  screen_classifier.py  inventory_reader.py
                     enchant_tracker.py  knowledge_learner.py  controller.py  ocr_backend.py  settings_reader.py ...
roguebot/core/       features.py  hierarchy.py  policy.py  torch_env.py
game_knowledge.json  knowledge.json  options-fullgame.template.json
tests/               pytest suite (no game needed):  ./rebuild_bots.sh test
tools/               label_screen.py, profile_frame.py, extract_game_knowledge.py
data/                glyphs_learned.json, torch_env.json (keep)```

## 6. QNA -- Questions never asked
	Can this run on windows?
		Not if I have a saying in that.


Pronounced as Urea-matic
