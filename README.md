<div align="center">

```
__   __              _         _         __  __        _    _
 \ \ / / _  _  _ _ (_) ___   /_\   ___ |  \/  | __ _ | |_ (_) __
  \ V / | || || '_|| ||___| / _ \ |___|| |\/| |/ _` ||  _|| |/ _|
   |_|   \_,_||_|  |_|     /_/ \_\     |_|  |_|\__,_| \__||_|\__|
```

# Yuri-A-Matic

**A reinforcement-learning bot that plays the roguelike *Monster Lily* by reading the screen and pressing keys.**

*Pronounced "Urea-matic."*

[Quick start](#1-quick-start) ·
[How it works](#2-how-the-bot-works) ·
[Training time](#3-training-time) ·
[Troubleshooting](#4-troubleshooting) ·
[License](#license) ·
[QNA](#qna-questions-never-asked)

</div>

---

## Requirements

- Linux with Docker and Docker Compose
- **Your own copy of *Monster Lily*.** It is not included. See the [QNA](#qna-questions-never-asked).
- A lot of patience (see [Training time](#3-training-time))

> [!WARNING]
> Never run `python train.py` on the host. Torch, stable-baselines3, Xvfb and the game libraries live in the Docker image.

---

## 1. Quick start

```bash
./rebuild_bots.sh                           # menu
./rebuild_bots.sh worker                    # stage 1: train the goal-conditioned worker
./rebuild_bots.sh watch                     # play the newest trained model on screen, VNC on localhost:5900
docker compose logs -f trainer --tail=100   # without logs you will go insane before it finishes
```

| Command | What it does |
|---|---|
| `worker` | Trains one recurrent policy that is told a goal and rewarded for progress on it. |
| `manager [worker.zip]` | Trains a learned manager (PPO) that chooses goals; the worker is frozen. |
| `flat` / `flat-nomem` | Baselines: no goals; with / without the LSTM. |
| `watch [model.zip]` | Plays a model on screen. Rule-based manager unless `MANAGER=models/manager_final.zip`. |
| `probe` | Times torch's CPU math under each thread / kernel setting (diagnostic). |
| `shell`, `test`, `build` | Shell in the container, unit tests, image rebuild only. |

### Options (environment variables)

| Group | Variables |
|---|---|
| General | `ENVS` (1-3 games), `STEPS`, `LOG_IMAGES=0`, `P_RANDOM_GOAL`, `PRUNE=1` |
| Torch | `TORCH_THREADS`, `ORTHO_INIT=1`, `TORCH_ENV_PROBE=0` |
| Debugging | `STALL_DUMP_S` |
| Reward weights | `R_DEPTH`, `R_EXPLORE`, `R_STAIRS_SEEN`, `R_HP_LOSS`, `R_FOUNTAIN`, `FOUNTAIN_CAP`, `ENCHANT_REWARD_SCALE`, `ENCHANT_EXPONENT` |
| Timing | `KEY_DELAY` |

See `teacher.txt` for copy-paste commands.

### Pipeline

`worker` → (`manager`) → `watch`

Checkpoints land in `models/` (`worker_<n>_steps.zip` every 30,000 steps, `worker_final.zip` at the end).
TensorBoard logs go to `tensorboard/`:

```bash
tensorboard --logdir tensorboard
```

---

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
plus glyphs learned at run time). A row containing an unknown glyph falls back to Tesseract OCR, and the dictionary learns the
glyph once 3 OCR readings agree. Learned glyphs are shared by all workers and persist in `data/glyphs_learned.json`
(mounted volume: **keep it between runs**). The seed lacks digits 5, 8 and 9 and several punctuation marks, so early runs use
OCR more. The map window is 27x12 cells centred on the player.

### Actions (13)

| # | Action | # | Action | # | Action |
|---|---|---|---|---|---|
| 0 | UP | 5 | DESCEND | 10 | USE_ITEM |
| 1 | DOWN | 6 | PICKUP | 11 | EQUIP_BEST |
| 2 | LEFT | 7 | PEE | 12 | DROP_WORST_ARMOR |
| 3 | RIGHT | 8 | OPEN_INV | | |
| 4 | WAIT | 9 | CANCEL | | |

Inventory actions read the item list from the screen (letters differ per item). `CANCEL` only sends Escape while a menu is
open, because Escape in plain gameplay opens Save-and-Quit.

### Observation

- **`map`**: 14 binary planes x 12 x 27 (unexplored, wall, floor, player, stairs, altar, fountain, item pile, item symbol, door,
  unknown, monster, alerted monster, lusted monster). Alerted / lusted colour tags are kept.
- **`vec`**: 18 normalised scalars (HP fraction, max HP, level, floor, detected, rash, purity, AC, inventory flags, inventory fill,
  enchant total, monster counts, steps on floor, stairs / item / altar in view) + previous action (one-hot) + goal (one-hot) + goal age.
- Non-gameplay screens (inventory, dialogs) keep showing the last known map.

### Policy and memory

`LilyExtractor` (CNN over the planes + MLP over the scalars, `roguebot/core/policy.py`) feeds an LSTM (`RecurrentPPO`,
sb3-contrib), so the agent remembers beyond the 27x12 window. `--no-memory` gives plain PPO. Rewards are normalised by
`VecNormalize`. Orthogonal weight initialisation is off by default (see Troubleshooting).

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
| Enchantment total reaches a new maximum | scale x (new - best)^1.25 |
| On an altar: PEE / Sacrifice | +15 / +30 (wrong one -2) |
| WAIT on a fountain (max 3 per episode) | +5 |
| Modal dialog / inventory open | -0.1 / -0.01 (inventory forced shut after 40 steps) |
| Death | -200 |

The tile under the player is tracked from the move direction (the map cell under the player always shows `@`).

The altar requirement wording ("purity" / "death") is a guess: the first matching message is logged as `[Env] altar message ...`.
Check it against the real text. A HUD that cannot be read is flagged invalid and never treated as a change in HP or level.
Episodes end on death or after 15,000 steps (reported as truncation).

### Hierarchy (`roguebot/core/hierarchy.py`)

- **Goals:** `EXPLORE`, `DESCEND`, `LOOT`, `GEAR`, `RECOVER`, `ALTAR`, each with a step budget (96 / 64 / 48 / 12 / 64 / 48).
- **Worker (moment to moment):** one policy over the 13 actions, told the goal and rewarded with a small shaping term. Distance
  shaping is a potential difference, so it cannot be farmed; reaching the goal gives a bonus and ends it.
- **Manager (long-term strategy):** picks the next goal on completion, timeout or interrupt (low HP with an alerted monster
  adjacent). `HeuristicManager` is a readable rule list: recover below 40% HP, one GEAR pass per bag change, loot visible items
  when calm, descend when stairs are known, HP >= 60% and 150+ steps spent on the floor, otherwise explore.
  `--stage manager` replaces it with a PPO manager trained on goal-level steps with the worker frozen; its reward is the plain
  game reward.
- Stage 1 mixes in `P_RANDOM_GOAL` (default 0.3) random goals so the worker learns every skill.
- The goal budgets, the descend rule and the shaping weights are starting values, not tuned.

---

## 3. Training time

Measured on the first working run (`worker`, 3 games, RecurrentPPO, 768 steps per iteration):
2,304 steps in 1,613 s, i.e. 1.43 steps/s overall (SB3 prints `fps 1`) including startup. Startup (probe, model, first reset with
settings verification) is estimated at 1-5 minutes, so the steady-state rate is about 1.5-1.75 steps/s for all workers together,
which is 1.7-2.1 s per step per game.

| Total steps | at 1.43 steps/s (measured, with startup) | at 1.75 steps/s (best case) |
|---:|---:|---:|
| 100,000 | 19 h | 16 h |
| 300,000 | 2.4 d | 2.0 d |
| 1,000,000 | 8.1 d | 6.6 d |
| **2,000,000** | **16.2 d** | **13.2 d** |

Plan for roughly 13-16 days of continuous running for 2 million steps, plus the manager stage afterwards. The cost is
the time per game step, not the network: the fixed key and screen-settle waits are about 0.2 s and glyph reading about 20 ms,
so the remaining ~1.5 s per step is somewhere else (OCR fallbacks, inventory scans after pickups, loading waits).
Look at the `[Perf :99]` lines in the log: they give milliseconds per step by phase (key / settle / perceive / macro) plus OCR
calls and cache hits.

What a faster step would give with 3 games:

| Seconds per step per game | Total steps/s | 2,000,000 steps |
|---:|---:|---:|
| 2.0 | 1.5 | 15 d |
| 1.0 | 3 | 7.7 d |
| 0.5 | 6 | 3.9 d |
| 0.25 | 12 | 1.9 d |

Practical order: run a 100,000-step trial first (about 16-19 h) and check `rollout/ep_rew_mean`, the `new floor` lines and the
`[Perf]` numbers before committing to a long run. Games cannot exceed 3 in parallel without adding displays in the Dockerfile.

---

## 4. Troubleshooting

- **Startup stuck.** The trainer prints each phase (`[Training] ...`) and `still: <phase> (Ns)` every 30 s, plus Python stacks
  every 90 s until training starts.
- **Unknown screens.** Frames the classifier cannot name are saved in `logs/feedback/`. Label them with
  `tools/label_screen.py` (see `teacher.txt`).

---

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
data/                glyphs_learned.json, torch_env.json (keep)
```

---

## Contributing

Pull requests are welcome **from people who clear the bar set in the [License](#license)**. If you do, include in your PR:

1. A screenshot of your *Monster Lily* score screen (see the license for what counts).
2. A description of what you changed and why.
3. A passing `./rebuild_bots.sh test`.

PRs without a qualifying score will be closed with a polite "git gud."

---

## License

### The Higher Score License (HSL), version 1.0

Copyright (c) 13.0.14.3.0 (8 Ahau 13 Mak), UnknownDegenerate ("the Creator").

**Definitions**

- **Score** means the final score of a completed or ended run of *Monster Lily*, as shown on the game's own score or
  death screen, on an unmodified copy of the game.
- **Creator's Score** means the Creator's own best Score, currently: **`<<CREATOR_SCORE: fill me in>>`**.
  The Creator may raise it at any time. It never goes down.
- **Qualifying Score** means a Score that is strictly higher than the Creator's Score.
- **Hands-on Score** means a Score earned by a human typing the keys. Scores earned by this bot, any other bot, a macro, a
  save-scummer, or a very patient cat do not count.

**1. Use.** You may use, copy, and modify this software for personal, non-commercial purposes, provided you keep this license
and the copyright notice in every copy.

**2. Contributions.** You may contribute changes to this project (pull requests, patches, issues that include code, or any other
submission intended for inclusion) only if you hold a Qualifying Score that is also a Hands-on Score. To prove it, include a
screenshot of the score screen with your submission. Contributions from anyone else will be rejected without review.

**3. Ties.** A Score equal to the Creator's Score is not higher than the Creator's Score. Ties go to the Creator.

**4. Raising the bar.** If the Creator's Score rises, the bar rises with it. Contributions accepted earlier stay accepted.

**5. Redistribution.** You may redistribute unmodified or modified copies under this same license. You may not sublicense
under terms that waive section 2.

**6. Game files.** This license covers this repository only. It grants you no rights whatsoever to *Monster Lily* or any of its
files, art, or data. Those belong to their owners. See the QNA.

**7. No warranty.** THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
CREATOR BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR ITS USE,
INCLUDING 16 DAYS OF TRAINING THAT ENDS WITH THE BOT WALKING INTO THE FIRST MONSTER.

> This is a novelty license. It is not OSI-approved, it is not legal advice, and a real lawyer would have notes.

---

## QNA (Questions Never Asked)

> *Welcome to the Yuri-A-Matic QNA, brought to you by your friendly neighborhood SysOp. 14.4k connection recommended. ANSI
> color required. Please do not page the SysOp during dinner.*

**Q: Can this run on Windows?**

**A:** No. Next question.

Okay, fine, I'll elaborate, since you clearly lack the 28.8k modem of patience to read between the lines. It will not run on
Windows, and that is **intentional**. I did not forget. I did not "run out of time." I looked at the situation and I *chose*.
Xvfb, xdotool and a Docker image that behaves itself are not things I am going to beg a Start Menu for. Real systems have
a shell and a sense of dignity.

**Q: What about WSL? That's basically Linux!**

**A:** Oh, you sweet summer child. "Basically Linux" is "basically a Pentium," and I remember a certain Cyrix chip that
was "basically a Pentium" too. It said so right on the sticker, it was a hundred bucks cheaper, and it was fine for
spreadsheets. Then the one game every kid with a 3D card was talking about came out in '96, and that chip's floating-point
unit showed up to the party like a man bringing a calculator to a knife fight. The frame rate did not lie. You could
*see* the difference, and so could everyone at the LAN party.
WSL is Windows wearing a Linux trench coat, and I can see the sticker from here. It will **never** be supported, it is
intentionally blocked from being supported, and you should not file an issue about it. I will find the issue. I will read it.
I will smile. And then I will close it.

**Q: Will this run on SerenityOS or ReactOS?**

**A:** Yes and yes. Now *that's* what I call a hobby operating system, and a free reimplementation of a thing I refuse to
name. Good taste, friend. (Whether the dependencies run on them is between you, your package manager and your god. I support
the *spirit*. Bring snacks.)

**Q: What about TempleOS?**

**A:** No. TempleOS has exactly one program, God's, and it is not mine. 640x480, 16 colors, and zero need for a reinforcement
learner with a CNN and an LSTM. Terry did not die for this.

**Q: Where do I get the game files?**

**A:** Bring your own. B.Y.O.G.F. This is not a warez board. I run a *clean* board. There are no game files in this repo, none
in the Docker image, and none "just sitting in a folder somewhere" that I'll "accidentally" mention in the next paragraph.
Go get a legitimate copy of *Monster Lily* from the people who made it, put it where the Docker setup expects it, and *then* we
can talk. No game files, no bot. No bot, no glory. No glory, and you're stuck playing it yourself like some kind of animal.

**Q: The bot is stuck on a screen. Help.**

**A:** Did you read section 4? Of course you didn't. It's the one that says `logs/feedback/`. Read the manual. RTFM, as we
said back when the manual came in a box. Then label the frame with `tools/label_screen.py`.

**Q: Training takes 16 days?!**

**A:** Back in my day, we waited three hours for a 1 MB file and *thanked* the modem. Sixteen days is a long weekend. It's a Gentoo
`emerge --update --deep --newuse @world` with a coffee break, and people do *that* for fun and call it a personality. Watch the `[Perf]` lines, go outside, touch a bit of grass, and trim the beard while you're at it. It has been
compiling alongside the kernel and it is starting to look like a core dump. Then come back. Preferably *do not* leave the
BBS... I mean, the terminal, open.

**Q: Why is it called Yuri-A-Matic? How do I say it?**

**A:** "Urea-matic." You're welcome. I spent years on that name, because it is a three-part pun, and I am only going to
explain two of the parts.

1. **Rog-O-Matic.** The legendary bot that played *Rogue* by itself, back when I was still dialing in. Look it up on Bing. Go
   on, I'll wait.
2. **White lilies.** Look up what they stand for in a certain genre of manga and anime. Same place. No, I will not
   spell it out for you.

The third part? Play the game and find out. If you can't work it out on your own after that, you have no business
contributing to this repo anyway.

**Q: Can I contribute?**

**A:** Check the license. If your *hands-on* high score in *Monster Lily* is higher than mine, absolutely. If it is not, then
no, and you should go practice. Bots don't count. I check. I *always* check. Ties go to me, because I wrote the rules, and the
sysop is always right.

**Q: Will you add support for $SHINY_NEW_THING?**

**A:** Is it a door game, a text adventure, or a MUD? If not, see "Windows."

If it is, there is one more requirement, and it is not negotiable: **a proposed game module needs a good name, and a
good name is a pun on the game's own title.** Yuri-A-Matic is the standard to beat, so do not show up with
`MyGameBot` or `GameGPT`. No pun, no module. I will know a lazy name when I see one, and so will the other callers on
the board. Put the name and a one-line explanation of the joke in your PR description. If I have to ask what the joke is,
the joke has failed. (And yes, your hands-on score still has to beat mine. I wrote the rules.)

---

<div align="center">

*Thanks for calling. NO CARRIER.*

</div>
