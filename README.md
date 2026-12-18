```text
__   __              _       _         __  __        _    _
 \ \ / / _  _  _ _ (_) ___   /_ \   ___ |  \/  | __ _ | |_ (_) __
  \ V / | || || '_|| ||___| / _ \ |___|| |\/| |/ _` ||  _|| |/ _|
   |_|   \_,_||_|  |_|     /_/ \_\     |_|  |_|\__,_| \__||_|\__|
```

# Yuri-A-Matic

A reinforcement-learning bot that plays the roguelike Monster Lily by reading the screen and pressing keys. Everything runs in Docker (3 virtual displays, up to 3 games in parallel); `./rebuild_bots.sh` is the single launcher.

Pronounced "Urea-matic."

[Quick start](#1-quick-start) · [How it works](#2-how-the-bot-works) · [What the game does](#3-what-the-game-does-from-screenshots) · [Training time](#4-training-time) · [Troubleshooting](#5-troubleshooting) · [Layout](#6-layout) · [Voyeur](#7-voyeur) · [Exporting knowledge](#8-exporting-the-knowledge-base) · [Known gaps](#9-known-gaps) · [Contributing](#contributing) · [License](#license) · [QNA](#qna-questions-never-asked)

## Requirements

- Linux with Docker and Docker Compose
- Your own copy of Monster Lily. It is not included. See the [QNA](#qna-questions-never-asked).
- A lot of patience (see [Training time](#4-training-time))

> **Warning:** Never run `python train.py` on the host. Torch, `stable-baselines3`, Xvfb, and the game libraries live in the Docker image.

## 1. Quick start

```bash
./rebuild_bots.sh                           # menu
./rebuild_bots.sh worker                    # stage 1: train the goal-conditioned worker (start here)
./rebuild_bots.sh watch                     # play the newest trained model on screen, VNC on localhost:5900
docker compose logs -f trainer --tail=100   # without logs you will go insane before it finishes
```

| Command | What it does |
| --- | --- |
| `worker` | Trains one recurrent policy that is told a goal and rewarded for progress on it. |
| `manager [worker.zip]` | Trains a learned manager (PPO) that chooses goals; the worker is frozen. |
| `flat` / `flat-nomem` | Baselines: no goals; with / without the LSTM. |
| `watch [model.zip]` | Plays a model on screen. Rule-based manager unless `MANAGER=models/manager_final.zip`. |
| `export` | Exports the knowledge base to `data/knowledge_export` (+ a zip): briefing for a language model, machine-readable knowledge, glyph dictionary, evidence. |
| `probe` | Times torch's CPU math under each thread / kernel setting (diagnostic). |
| `shell`, `test`, `build` | Shell in the container, unit tests, image rebuild only. |

### Options (environment variables)

| Group | Variables |
| --- | --- |
| General | `ENVS` (1-3 games), `STEPS`, `LOG_IMAGES=0`, `P_RANDOM_GOAL`, `PRUNE=1` |
| Torch | `TORCH_THREADS`, `ORTHO_INIT=1`, `TORCH_ENV_PROBE=0` |
| Debugging | `STALL_DUMP_S` |
| Reward weights | `R_DEPTH`, `R_EXPLORE`, `R_STAIRS_SEEN`, `R_HP_LOSS`, `R_FOUNTAIN`, `FOUNTAIN_CAP`, `R_PRAY`, `R_ALTAR_DEATH`, `R_ALTAR_VISIT`, `R_UNLOCK`, `R_CRYSTAL`, `ALTAR_OFFER`, `ALTAR_NOISE`, `ENCHANT_REWARD_SCALE`, `ENCHANT_EXPONENT` |
| Timing | `KEY_DELAY` |

See `teacher.txt` for copy-paste commands.

### Pipeline

`worker` → `(manager)` → `watch`

Checkpoints land in `models/` (`worker_<n>_steps.zip` every 30,000 steps, `worker_final.zip` at the end). TensorBoard logs go to `tensorboard/`:

```bash
tensorboard --logdir tensorboard
```

## 2. How the bot works

```text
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

The game draws a 64x30 grid of 10x12 glyphs scaled 3x. Characters are decoded by exact glyph matching (`glyph_seed.json` plus glyphs learned at run time). A row containing an unknown glyph falls back to Tesseract OCR, and the dictionary learns the glyph once 3 OCR readings agree. Learned glyphs are shared by all workers and persist in `data/glyphs_learned.json` (mounted volume: keep it between runs). The seed lacks digits `5`, `8`, and `9` and several punctuation marks, so early runs use OCR more. The map window is 27x12 cells centred on the player.

### Actions (13)

| # | Action | # | Action | # | Action |
| --- | --- | --- | --- | --- | --- |
| 0 | `UP` | 5 | `DESCEND` | 10 | `USE_ITEM` |
| 1 | `DOWN` | 6 | `PICKUP` | 11 | `EQUIP_BEST` |
| 2 | `LEFT` | 7 | `PEE` | 12 | `DROP_WORST_ARMOR` |
| 3 | `RIGHT` | 8 | `OPEN_INV` | | |
| 4 | `WAIT` | 9 | `CANCEL` | | |

Inventory actions read the item list from the screen (letters differ per item). `CANCEL` only sends Escape while a menu is open, because Escape in plain gameplay opens Save-and-Quit.

### Observation

- **`map`**: 15 binary planes × 12 × 27 (unexplored, wall, floor, player, stairs, altar, fountain, item pile, item symbol, door, unknown, monster, alerted monster, lusted monster, other, altar ring). Alerted / lusted colour tags are kept.
- **`vec`**: 28 normalised scalars (HP fraction, max HP, level, floor, detected, rash, purity status, AC, inventory flags and fill, enchant total, monster counts, steps on floor, stairs / item / altar in view, purity count, has-knelt, death demand pending, worst nearby hit / HP, share of nearby monsters with unknown stats, noise, descent locked, crystal held, monster in the altar zone, standing on an altar) + previous action (one-hot) + goal (one-hot) + goal age.

Non-gameplay screens (inventory, dialogs) keep showing the last known map.

### Policy and memory

`LilyExtractor` (CNN over the planes + MLP over the scalars, `roguebot/core/policy.py`) feeds an LSTM (`RecurrentPPO`, `sb3-contrib`), so the agent remembers beyond the 27x12 window. `--no-memory` gives plain PPO. Rewards are normalised by `VecNormalize`. Orthogonal weight initialisation is off by default (see [Troubleshooting](#5-troubleshooting)).

### Rewards (per step unless noted)

| Event | Reward |
| --- | --- |
| Each step | `-0.05` |
| New deepest floor (read twice in a row, jump <= 2) | `+25` (`R_DEPTH`) |
| Newly known map cell (per-floor high-water mark) | `+0.02` (`R_EXPLORE`) |
| Stairs first seen on a floor | `+1` (`R_STAIRS_SEEN`) |
| Level up / max HP up | `+50` / `+30` |
| HP lost | `-10 × lost / max HP` (`R_HP_LOSS`) |
| Low HP (<50%) with an alerted monster adjacent | `-2` |
| Detected / rash / purity status | `-0.5` / `-1` / `+0.5` |
| Altar accepts an offering (`"The god is pleased by your offering."`) / learned Feisty | `+5` / `+10` |
| Enchantment total reaches a new high | `scale × (new - best)^1.25`, only on new highs (cannot be farmed) |
| Kneeling at an altar (max 3 per floor) / first time standing on an altar | `+1` / `+1` (`R_PRAY`, `R_ALTAR_VISIT`) |
| `"The goddess accepts the death of X"` (death altar) | `+30` (`R_ALTAR_DEATH`) |
| `"Purity obtained"` / `"The entire floor rumbles!"` (noise altar) | `+3` / `+2` |
| `"The god rejects them!"` (unused underpants) | `-1` |
| Crystal picked up while the descent is locked (once per floor) / crystal used on it | `+3` / `+5` (`R_CRYSTAL`, `R_UNLOCK`) |
| `WAIT` on a fountain (max 3 per episode) | `+5` |
| Modal dialog / inventory open | `-0.1` / `-0.01` (inventory forced shut after 40 steps) |
| Death | `-200` |

The tile under the player is tracked from the move direction (the map cell under the player always shows `@`). The altar wording is taken from real screenshots (Section 3). A HUD that cannot be read is flagged invalid and never treated as a change in HP or level. Episodes end on death or after 15,000 steps (reported as truncation).

### Hierarchy (`roguebot/core/hierarchy.py`)

- **Goals**: `EXPLORE`, `DESCEND`, `LOOT`, `GEAR`, `RECOVER`, `ALTAR`, each with a step budget (`96 / 64 / 48 / 12 / 64 / 48`).
- **Worker (moment to moment)**: one policy over the 13 actions, told the goal and rewarded with a small shaping term. Distance shaping is a potential difference, so it cannot be farmed; reaching the goal gives a bonus and ends it.
- **Manager (long-term strategy)**: picks the next goal on completion, timeout, or interrupt (low HP with an alerted monster adjacent). `HeuristicManager` is a readable rule list: recover below 40% HP, one `GEAR` pass per bag change, loot visible items when calm, descend when stairs are known, HP >= 60% and 150+ steps spent on the floor, otherwise explore. `--stage manager` replaces it with a PPO manager trained on goal-level steps with the worker frozen; its reward is the plain game reward.

Stage 1 mixes in `P_RANDOM_GOAL` (default `0.3`) random goals so the worker learns every skill. The goal budgets, the descend rule, and the shaping weights are starting values, not tuned.

## 3. What the game does (from screenshots)

**Altars** (the `_` glyph at the middle of a ring of ornaments; the legend lists it as "Altar"). Stand on it and press space: `::You kneel to pray::` followed by a demand. Every accepted demand gives purity (the number after the dot in the top bar, `+1` each time).

| Demand | What to do | Messages |
| --- | --- | --- |
| `She yearns for death.` | A monster must die inside the altar's 3x3 area: on the altar tile or on any of the 8 connected tiles (in the screenshots a bat stood on the altar and the player next to it). | `The goddess accepts the death of Bat.` then `Purity obtained x1.` |
| `A god desires underpants!` (God of Pantsu) | Wear a skirt, take it off, drop it on the altar, answer `Yes` to `Offer your Ragged Skirt to the God of Pantsu?` | Accepted: `The god is pleased by your offering.` Rejected: `These underpants have not been used. The god rejects them!` |
| `A god demands noise.` | Answer `Yes` to the red prompt `Pray to the god of noise?` | `The entire floor rumbles!` then `Purity obtained x1.` (wakes the whole floor) |

How "used" is decided for the skirt is not known yet. The bot answers `Yes` to the pantsu offer (`ALTAR_OFFER`) and to the noise prompt only when HP is at least 60% (`ALTAR_NOISE`); every other prompt is answered `No`.

**Noise and stealth.** The HUD Noise bar has 7 notches (`=` when filled); Stealth turns orange (`§`) once a monster has noticed you. The bot reads the noise level into its observation.

**Locked descents** need a crystal that has to be collected (and used). They print no message and the stairs simply do not react, so the bot detects them by behaviour: pressing descend while standing on the stairs twice in a row with the screen staying exactly the same sets the "locked" flag for that floor. The flag is in the observation; `USE_ITEM` then prefers a crystal; the manager only picks `DESCEND` on a locked floor when it holds one (otherwise it loots / explores to find it). Rewards: first crystal picked up while locked `+3` (`R_CRYSTAL`, once per floor), a crystal used on the stairs `+5` (`R_UNLOCK`). Not known yet: what a locked staircase looks like on the map and whether collecting is enough on its own.

**Monsters** (Examine card: HP, ATK damage range, AC, HIT). The 17 recorded so far are in `monster_stats.json`; the bot also learns any card it sees (`data/monster_stats_learned.json`) and uses the worst possible hit as a fraction of current HP in its observation. Notable: Strong Fat hits for 8–12 (a third of a level-1 character's HP), the Protein Golem has 330 HP, Cordella arrives with five 1-HP Dolls whose HIT is 12, the Healer heals the others, Mimic looks like an item, and Amos King (100 HP, teleports) drops the Picture Book that teaches Feisty. Some monsters are drawn as digits (`3` Slime Girl, `4` Qarinah, `8` Protein Golem) or the hash-shaped `Ħ` (Shamir, Healer), which the bot now recognises as monsters.

**Display & glyph/cell learning.** Screenshots can come from any display: the game picture is found by its black bars (taskbars below it are ignored). The altar tile and its ring of ornaments are taught with `tools/learn_cells.py` (`tools/cell_truth.json`); the bot deduces the 3x3 zone from the ring, so it still sees the zone when a monster or the player stands on the altar tile. `tools/harvest_glyphs.py` teaches the glyph reader characters it does not know from screenshots with known text (`tools/glyph_truth.json`); it already added `' - * = 5 8 9 Q Z j ç δ Ħ ●` and corrected a bullet that was stored as `a`.

## 4. Training time

Measured on the first working run (`worker`, 3 games, `RecurrentPPO`, 768 steps per iteration): 2,304 steps in 1,613 s, i.e. 1.43 steps/s overall (SB3 prints `fps 1`) including startup. Startup (probe, model, first reset with settings verification) is estimated at 1–5 minutes, so the steady-state rate is about 1.5–1.75 steps/s for all workers together, which is 1.7–2.1 s per step per game.

| Total steps | at 1.43 steps/s (measured, with startup) | at 1.75 steps/s (best case) |
| --- | --- | --- |
| 100,000 | 19 h | 16 h |
| 300,000 | 2.4 d | 2.0 d |
| 1,000,000 | 8.1 d | 6.6 d |
| 2,000,000 | 16.2 d | 13.2 d |

Plan for roughly 13–16 days of continuous running for 2 million steps, plus the manager stage afterwards. The cost is the time per game step, not the network: the fixed key and screen-settle waits are about 0.2 s and glyph reading about 20 ms, so the remaining ~1.5 s per step is somewhere else (OCR fallbacks, inventory scans after pickups, loading waits). Look at the `[Perf :99]` lines in the log: they give milliseconds per step by phase (key / settle / perceive / macro) plus OCR calls and cache hits.

What a faster step would give with 3 games:

| Seconds per step per game | Total steps/s | 2,000,000 steps |
| --- | --- | --- |
| 2.0 (now) | 1.5 | 15 d |
| 1.0 | 3 | 7.7 d |
| 0.5 | 6 | 3.9 d |
| 0.25 | 12 | 1.9 d |

Practical order: run a 100,000-step trial first (about 16–19 h) and check `rollout/ep_rew_mean`, the new floor lines, and the `[Perf]` numbers before committing to a long run. Games cannot exceed 3 in parallel without adding displays in the Dockerfile.

## 5. Troubleshooting

- **Startup stuck.** The trainer prints each phase (`[Training] ...`) and `still: <phase> (Ns)` every 30 s, plus Python stacks every 90 s until training starts. From the host: `docker compose top`, `docker compose kill -s USR1 trainer` (stack dump now), `docker compose logs trainer | grep -A25 "most recent call first"`.
- **`torch` hangs at 100% CPU of one core.** Seen once: a QR / matmul ran 17+ minutes. Startup now tries several thread / kernel settings in subprocesses (`[TorchEnv] using '<name>'`; this machine needed single-threaded math) and remembers the winner in `data/torch_env.json`. `./rebuild_bots.sh probe` prints the table. `TORCH_ENV_PROBE=0` skips the probe.
- **No `[Training]` line at all.** The container runs an older `train.py`: extract the newest archive and rebuild.
- **OCR backend.** EasyOCR unavailable is expected; Tesseract on CPU is used.
- **Unknown screens.** Frames the classifier cannot name are saved in `logs/feedback/`. Label them with `tools/label_screen.py` (see `teacher.txt`).
- **Old checkpoints.** Checkpoints from before this version do not load (new observation and action space).
- **Docker pruning.** Pruning of all stopped containers / images / networks is off unless `PRUNE=1`.

## 6. Layout

`main` holds the project README and architecture specification. Check out `stable` for the stable implementation or `testing` for the current development tree shown below (Voyeur and the newer depth/status readers are on `testing`).

```text
rebuild_bots.sh      Dockerfile, docker-compose.yml, docker-entrypoint.sh
train.py             watch.py, gym_wrapper.py, main.py
roguebot/adapters/   monster_lily_env.py, screen_parser.py, glyph_reader.py,
                     screen_classifier.py, controller.py, inventory_reader.py,
                     enchant_tracker.py, ocr_backend.py, status_levels.py, ...
roguebot/core/       hierarchy.py, policy.py, features.py, depth.py, monsters.py,
                     lifecycle.py, rl_agent.py, torch_env.py
monster_stats.json   game_knowledge.json, game_rules.json, knowledge.json
docs/                technical-model.md
tests/               pytest suite and recorded screen fixtures
tools/               label_screen.py, profile_frame.py, export_knowledge.py, ...
data/                glyphs_learned.json, torch_env.json (keep)
docker/              optional GPU Dockerfile, Compose and requirements
voyeur/              install.sh, voyeur-snapshot, collector.py, test_collector.py
  web/               index.html and logo assets
  README.md          setup and monitoring instructions
teacher.txt          copy-paste commands and screen labelling
```

## 7. Voyeur

If you are going to watch the bot make questionable decisions for several hours, you might as well do it from a browser. Available on the `stable` and `testing` branches, Voyeur watches the existing Xvfb displays (`:99`, `:100`, `:101`) with independent capture timers: every 45 seconds for a single worker, or every 15 seconds in rotation with multiple workers. Choose between the CCTV overview and the Twitch-style interface.

The Statistics page shows PPO metrics, deepest dungeon floor, confirmed deaths and training logs. Voyeur reads screenshots and Docker logs without controlling the game or interrupting training. See [installation and configuration](https://github.com/Unknown-Degenerate/yuri-a-matic/blob/stable/voyeur/README.md).

[![Voyeur light Twitch-style interface monitoring Yuri-a-matic](https://raw.githubusercontent.com/Unknown-Degenerate/yuri-a-matic/stable/voyeur/screenshot.webp)](https://raw.githubusercontent.com/Unknown-Degenerate/yuri-a-matic/stable/voyeur/screenshot.webp)

## 8. Exporting the knowledge base

`./rebuild_bots.sh export` (or `python3 tools/export_knowledge.py OUT --images --zip`) writes one bundle: `briefing.md` (the whole knowledge as text, to give to another language model), `knowledge.json` (rules, monsters joined from the game binary and the examine cards, items, vocabulary, the bot's action / goal / reward spec, legacy data with its conflicts marked), `glyphs.json`, `evidence/` (the screenshots and their ground truth), and `MANIFEST.json` (sha256 of every file and a content hash; the export is deterministic). Facts that are unknown stay listed as open questions. `game_rules.json` is the source of truth for rules and mechanics: edit it when you learn something. `tools/import_knowledge.py` verifies a bundle and merges its glyphs and monster stats into another project without overwriting what that project already knows.

## 9. Known gaps

- **Not verified against the real game:** goal budgets / descend rule, what locked stairs and the crystal look like, what makes a skirt "used", and the hierarchy's behaviour (tested only on a mock game; training pipelines were exercised on the mock, the real game runs only through `worker` so far).
- The spec document `ROG-O-MATIC_Technical_Model` describes a larger system (supervisor, JSONL events, hash-keyed knowledge, fleet training) than the code implements.
- Monster stats (HP, damage, speed) are not in the game binary and are not modelled; the policy learns them from experience.

## Contributing

Pull requests are welcome from people who clear the bar set in the License. If you do, include in your PR:

- A screenshot of your Monster Lily score screen (see the License for what counts).
- A description of what you changed and why.
- A passing `./rebuild_bots.sh test`.

PRs without a qualifying score will be closed.

## License

Yuri-A-Matic is released under the Higher Score License (HSL), version 1.0. The full text is in `LICENSE`.

In short: use it, copy it, and modify it for personal, non-commercial purposes. To contribute, you need a hands-on Monster Lily score higher than the Creator's. Bots don't count, and ties go to the Creator.

This is a novelty license. It is not OSI-approved, it is not legal advice, and a real lawyer would have notes.

## QNA (Questions Never Asked)

Welcome to the Yuri-A-Matic QNA, brought to you by your friendly neighborhood SysOp. 14.4k connection recommended. ANSI color required. Please do not page the SysOp during dinner.

**Q: Can this run on Windows?**  
A: No. Real systems have a shell and a sense of dignity.

**Q: What about WSL? That's basically Linux!**  
A: Sure, if you can run quake on Cyrix.

**Q: Will this run on SerenityOS or ReactOS?**  
A: Yes and yes. Working on it.

**Q: What about TempleOS?**  
A: No. I will not be the one to sully the third temple.

**Q: Where do I get the game files?**  
A: Bring your own. Buy the game. This is not a warez board. There are no game files in this repo, none in the Docker image, and none "just sitting in a folder somewhere" that I'll "accidentally" mention in the next paragraph. Go get a legitimate copy of Monster Lily from the people who made it, put it where the Docker setup expects it. No game files, no bot. No bot, no glory. No glory, and you're stuck playing a game with your own hands like a baby.

**Q: The bot is stuck on a screen. Help.**  
A: Did you read section 5? Of course you didn't. It's the one that says `logs/feedback/`. Read the manual. Then label the frame with `tools/label_screen.py`.

**Q: Training takes 16 days?!**  
A: You don't have to babysit the bot. It's a Gentoo update — people choose to do that for fun and torture. Watch the `[Perf]` lines, go outside, touch grass, and trim the beard while you're at it. Patience is a great virtue to have.

**Q: Why is it called Yuri-A-Matic? How do I say it?**  
A: "Urea-matic." You're welcome. I spent years on that name, because it is a three-part pun.
- Rog-O-Matic. The legendary bot that played Rogue by itself. Look it up on Bing.
- Lilies. Yuri in Japanese.
- The third part? Play the game and find out.

**Q: Can I contribute?**  
A: Check the license. If your hands-on high score in Monster Lily is higher than mine, absolutely. If it is not, then no, and you should go practice.

**Q: Will you add support for `$SHINY_NEW_THING`?**  
A: Is it a door game, a text adventure, or a MUD? If not, see "Windows."

If it is, then: a proposed game module needs a good name, and a good name is a pun on the game's own title. Yuri-A-Matic is the standard to beat, so do not show up with GameBot or GameGPT. No pun, no module. I will know a lazy name when I see one, and so will the other callers on the board. Put the name and a one-line explanation of the joke in your PR description. If I have to ask what the joke is, the joke has failed. (And yes, your hands-on score still has to beat mine. I wrote the rules.)

## Log Book
13/12/26 bot v0.0.1 was trained for 86 hours
started maxing its predictive powers by only doing one action ad nauseum
Must prevent pathological behavior

Thanks for calling. `NO CARRIER.`
