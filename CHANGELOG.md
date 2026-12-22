# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Requires `plystore>=0.3.0`.

## [5.9.0] - 2026-12-19

### Changed

- Requires `plystore>=0.2.1`.

## [5.8.0] - 2026-12-15

## [5.7.1] - 2026-12-15

## [5.7.0] - 2026-12-15

### Added

- `state_bandit` game (`state_bandit:game=tic_tac_toe,path=4;0`): a state of a two-player zero-sum game with perfect information (the actions of `path` from its
  start) as a game of one move, which pays the move's value under best play (+1, 0, -1 for the mover). The inner game's engine, prompt and history are used as
  they are, so `optimality_rate` and `regret` work. The values are solved below the state, so a state near the end of a game too big to solve (Connect Four) works;
  a game whose engine builds another game at each reset (nim with `sample=True`) is refused, and so is a state with more than 20 moves left (Connect Four before 22 moves are played), whose solve would not finish.
- `analysis.positions.state_census`: the reachable non-terminal states of a solved game, once per player and board, with the number of legal moves, the wins, draws
  and losses among the moves' values, the pattern (`W1`, `W1D`, `WM`, `D`), the number of best moves and the symmetry class (`square_symmetry` for a square board).
- `core.minimax.solve_from`: the solved values of the subgame below one state.

## [5.6.1] - 2026-12-14

### Changed

- Requires `plyllm>=1.10.0`.

## [5.6.0] - 2026-12-10

### Added

- `llmc`: the window slot may end in `,noreasoning` (`all,noreasoning`, `5,noreasoning`): the model's earlier reasoning is not sent back in the history. For `vllm`
  and `ollama` only, where a message can go without it; Gemini, OpenAI and Claude need it with their tool calls, and `noreasoning` is refused for them. It is the
  ablation of carried reasoning. A step's `conversation` data says whether the reasoning went back (`reasoning`). Sending it back needs plyllm with the `reasoning`
  field on the Chat Completions clients (the next release after 1.8.0); with 1.8.0 the model's earlier reasoning is left out on vLLM and Ollama either way.

### Changed

- Requires `plyllm>=1.9.0`.

## [5.5.0] - 2026-12-09

### Added

- Player `llmc` (`ConversationLLMPlayer`): one game as one conversation, the move a call of a `move` tool. The rules are in the system
  message; each observation is the tool result of the last move (or the first user turn) with the legal moves; the model's answers
  stay in context. Config `llmc:<observation>:<window>:<choice>:<provider>:<model>[:<options>]`, the window a number of past moves or `all`
  (a window drops the oldest moves and turns the first kept result into a user turn), the choice `required` or `auto` (the `tool_choice` of
  every call: Gemini often answered nothing after a tool result with `auto`, while a forced call is refused by some Claude models and skips the model's thinking); the move is a free string read as `LLMPlayer` reads it (angle
  brackets added or removed), so an illegal move stays a failed move. An answer without a call is followed by one reminder, then
  is a failed move; a second call in one answer is not played and gets a result. A step records only the turn it added
  (`system_message` on the first move only) and `conversation` in its data (move number, window, tool call, answers without a call).
  `ConversationParams` extends `LLMParams`, so the analyses read its model.

### Changed

- Requires `plyllm>=1.8.0`.

## [5.4.2] - 2026-12-03

### Changed

- Requires `plystore>=0.2.0`.

## [5.4.1] - 2026-12-03

### Fixed

- `entropy_bits` takes any count table (`Mapping[Any, int]`); typed as `Counter[Hashable]`, a `Counter[str]` failed the type check.

## [5.4.0] - 2026-12-03

### Added

- `plybench.analysis.statistics.categorical`: `entropy_bits` of a count table, `total_variation` between two samples of
  labels, and `compare_samples` (the distance with a percentile bootstrap interval and a permutation p-value, seeded).
- `wilson_counts_ci(successes, n)`: the Wilson interval from counts; `wilson_ci` now uses the same code (same results).
- `percentile_bootstrap_ci(values, rng)`: a percentile bootstrap interval of the mean drawn from the caller's generator,
  so several intervals from one seeded generator repeat exactly (`bootstrap_ci` stays BCa with a fixed seed).
- `plybench.analysis.positions`: positions of a solved game for analyses in chosen states: `engine_at` (the engine
  after a path of actions), `decision_states` (every reachable state with a worse move), `best_moves`, and
  `loses_at_once` (a move that leaves an own win unplayed or lets the opponent win next).

## [5.3.0] - 2026-11-30

## [5.2.2] - 2026-11-27

## [5.2.1] - 2026-11-27

## [5.2.0] - 2026-11-22

### Added

- `plybench-experiment put --expect <file>` saves only if the store holds that version now, `--new` only if the experiment
  does not exist (`save_experiment(..., expected)`): a version decided on elsewhere (plyservice's proposals) is checked and
  saved in one process, and never overwrites a newer one.
- A game's trace names the player in each seat (`seats`, also with `plybench-trace --steps`): its `result` is seat i's, and
  a game's seats need not be its matchup's.

## [5.1.0] - 2026-11-21

### Added

- `Store.get_many(keys)`: the records of several keys in one call. `ResultTracker` reads a matchup's games with it
  (`load_games`), so a report on a database store reads each matchup in one call instead of one per game.
- `plybench-trace --list <folder>`: the keys of the saved games under a folder, as JSON.
- Extra `store` (`plybench[store]`, also in `all` and the dev group): plystore's PostgreSQL backend, so
  `PLYBENCH_STORE=plystore` keeps results in its database.
- `plybench-experiment list|show|put|edit`: experiments in the store. A new version is checked as the harness would load it,
  and cannot remove an item of an experiment that has results (disable it with `enabled: false`).

### Changed

- plybench-trace and `plybench.trace.load` read games, metadata and learner records through the store, by key; a path given from
  another folder (`../plydata/plybench/results/...`) is read from the folder that holds its `results`. `TraceContext.learned` and
  `resolve` give keys (the paths a run recorded), to read with `store()`.
- `discover_matchups` (plot comparisons) finds the matchups' metadata through the store.
- Experiments are read through the store (`experiments/<kind>/<name>.json`; by default the same files as before):
  `Benchmark.load_experiment`, `TrainingHarness.load_experiment` and `plybench-plot --experiment`.

## [5.0.0] - 2026-11-20

### Added

- `plybench.common.store`: every result a run writes or reads back (games, matchup metadata and summaries, run manifests, learner
  updates, states and checkpoints, the llm blocks log) goes through one `Store`, by key: the relative path the file has always had.
  By default the keys are files under the working directory, as before (`FileStore`); `PLYBENCH_STORE=<name>` opens the store of an
  entry point of the `plybench.stores` group instead (plystore registers `plystore`), so plybench depends on no database.

### Changed

- **Breaking:** a `LearnablePlayer` no longer writes files. `save_update(update)` and `save_checkpoint()` return records by name
  (`{"update.json": ...}`; a name ending in `.json` holds a JSON value, any other text), and `load_update(records)` and
  `load_checkpoint(records)` take them back; the harness keeps them in the store, all or none. The folders and file names are as before.
  A learner that keeps nothing in a checkpoint is refused (its records mark the epoch done).
- A result holding NaN or an infinity is refused when it is written (it was written as invalid JSON). The run manifest (`run.json`)
  is compact JSON, as games and metadata already were. The `results/` folders are made when a result is written into them, not when
  a path builder is created.

## [4.20.1] - 2026-11-20

### Fixed

- Job reports no longer slow a long training down: a finished phase's moves, optimal move rate and regrets are counted once (and its
  games' moves released), the z and t quantiles are cached, and `ReportFile` writes at most every 30 s and every 20 times the last
  write's time (was every 5 s). A 360-run training's build took 10-15 s and held the GIL, so the games nearly stopped; the same
  report on 480 runs builds in 0.19 s instead of 1.66 s, with identical JSON.

## [4.20.0] - 2026-11-18

### Added

- Training report: per tester an `optimal play` group (optimal move rate, Wilson over moves; regret per game, t over games) and, in the
  training group, the optimal move rate and the cumulative regret (sum of V* - Q*(s, a) over the learner's moves up to each epoch), for
  solvable games, from the one replay per game the report already makes for its moves. Left out of a rebuild without `--report-moves`.
- Report line blocks name their `panel` (`tests`, `optimal`, `training`, `tokens`), so a site can place them.

## [4.19.0] - 2026-11-17

### Fixed

- A training job's live report (`--job-report`) no longer keeps every played game in memory: a complete phase is kept as a copy
  with its counts and summary, its moves counted once. Memory grew by about 9 KB a game (420 MB for 20,640 games, 222 MB now);
  a 206,400-game job was killed at its end. The report is unchanged.

### Changed

- `--notify`: a progress push (a matchup or an epoch done) at most every 10 minutes (`PUSH_INTERVAL`); the first at once, the
  push at the end or on a crash as before. An experiment of many short runs sent thousands, which ntfy refused (429). A push
  names its matchup or epoch and says how many ended since the last push ("18 epochs done since the last push").

### Added

- Training reports: every optimum line of a line block names the runs' games it applies to (`references[].games`), a game
  that switches at an epoch both of its optima, so a chart of some of the runs draws only their optimum.

## [4.18.1] - 2026-11-17

### Added

- Training report rebuilds use saved phase summaries by default. Add `--report-moves` to
  `plybench-train --report-only <file>` to also read games for move breakdowns and solver ratings.
  Live job reports continue to include moves.

## [4.18.0] - 2026-11-15

### Added

- `plybench-train --report-only <file>` and `plybench-run --report-only <file>` rebuild JSON reports
  from all selected saved results, including completed runs, without playing games or calling models.
  `--report-source <file>` restricts the rebuild to the items in an existing job report.

## [4.17.0] - 2026-11-15

### Added

- Training job reports aggregate replicate curves in Python: one mean and 95% t interval per group,
  contributing replicate counts, 10–90% spread and pooled moves. Progress grids carry summed group rows
  with their individual replicates for expansion. Single-run reports retain their own intervals.

## [4.16.0] - 2026-11-14

### Added

- `plybench.trace`: `MemoryEntry.values`, the numbers a table keeps at an entry's key (e.g. V, or Q per action, with
  `actions` its updates per action); `plybench-trace` prints them instead of a text.

## [4.15.0] - 2026-11-13

### Added

- `plybench.trace`: `Source(kind="batch", round, index)`, a value that came from a step of another game learned from in
  the same batch; `MemoryEntry.samples`, the lessons written into an entry so far (None when the player does not count
  them). `plybench-trace` prints both.
- `GameTrace.steps` (every move of both players in order: seat, observation, move), `GameTrace.final` (the observation
  the game ended in), `GameTrace.instance_params` and `GameTrace.other_params`: what a view needs to draw the game's
  states, LLM moves included (their events hold the prompts, not the observation).
- `plybench-trace <game or folder> --steps`: the game, or every game directly in the folder by round, as played (moves, end, params) as
  JSON, without reading the players (`load_game(..., players=False)`), for a view of many games such as a training phase's.

## [4.14.1] - 2026-11-12

### Added

- `TrainingConfig.update_every`: a learner's batch size. After every `update_every` training games, and after the last
  game of a phase, the harness calls `LearnablePlayer.observe_batch(games, index)`, which proposes once with the new
  hook `propose_batch(games)`, commits with `commit_batch(update)`, and caches the update as `batch_<index>`. A resumed
  epoch replays the cached batches, as it replays games. Without `update_every`, schedules, run identities and records
  are unchanged.

## [4.14.0] - 2026-11-12

## [4.13.1] - 2026-11-12

### Added

- `plybench-trace <game.json>`: prints one saved game as a trace (`plybench.trace.text.render`): each player's components
  with every param, every move and the learning from the game (each event with what went in, where it came from, and
  what came out; prompts, answers and calls whole), and its memories as the game started (entries read, written, and
  not touched). `--player`, `--sections`, `--max-chars` (one line per text), `--all-entries`; `--json` prints the
  `GameTrace` instead.

## [4.13.0] - 2026-11-12

### Added

- `plybench.trace`: a saved game read back as a trace. `load_game(game_file, registry)` gives a `GameTrace` with each
  player's `PlayerTrace`: its description (from the session that played the round), its `Component`s, its `Event`s in
  order (`move`, then `learn`; each with `inputs` and `outputs` as `Value`s whose `Source` names where a value came from:
  the game, a memory entry, the reference, another event, an LLM call) and its `MemoryView`s. Only recorded files are
  joined; no player code is run. `to_dict()` gives plain JSON.
- `PlayerSpec.trace`: a plugin player's reader of its part of a game; a player without one is read by
  `plybench.trace.load.read_player` (one event per move: an LLM move's prompts, answer, extracted answer and call, or a
  bot's observation and move).
- `LearnablePlayer.finish` also keeps `learned` in training: the learner folder of the game (update, calls, state).

## [4.12.0] - 2026-11-12

### Added

- `LLMCall` records the call's `options` (every `LLMCallOptions` field, `None` for a provider default), `finish_reason`
  and `truncated` (plyllm 1.7), `retries`, `batch`, and an optional `about` the agent names (e.g. the steps a call was
  for). A move of one LLM call records the same on its `GameStep`: `model_string`, `model_options`, `finish_reason`,
  `truncated`, `retries`; and `extracted`, the answer read before it was matched to a legal move.
- `PromptBlock.id`; a move's `GameStep.blocks` lists the ids of its blocked attempts in the block log.
- `PlayerConfig.describe()` and `PlayerParams.describe()`: every param as plain JSON, defaults included
  (`common.serializable.record_of`). Each session in a matchup's `metadata.json` and a training run's `run.json` records
  its players so.
- `LearnablePlayer.finish(game)`, called by the engine at the end of every game: what the learner keeps in
  `GameEnding.players` (by player hash). By default `state: {checkpoint, before}`, the state the game started from (in
  training the state the previous game left).
- The learner's state after every committed game and after the epoch's update, in `learner/<game_N|epoch>/state/` as
  `save_checkpoint` writes it. A replay that lands on another state than the one kept is an error.

### Changed

- **A resumed matchup or training run must have the same players and code.** A session that continues earlier games is
  compared with the last one: every param of every player, and the versions (and checkout commits) of plybench, plyllm
  and each player's package. A difference, or an earlier session without player descriptions (before this release),
  stops the run with what differs; the matchup or run is removed by hand and played again from scratch. A training run
  is checked when it has games left (`check_runs`, so `--check` lists it as a problem).

## [4.11.2] - 2026-11-12

### Fixed

- Reports: a change within `ReportFile`'s interval (5 s by default) was dropped until the next change, so a script that
  reports rarely (every 100 moves) showed an older progress for minutes. It is now written by a timer when the interval
  ends, one write for all changes within it; `write` and `close` still write at once.

## [4.11.1] - 2026-11-12

### Changed

- Requires `plyllm>=1.7.0`.

## [4.11.0] - 2026-11-12

### Added

- Reports: `plybench-run` and `plybench-train` take `--job-report <path>` and keep one JSON file of what the run plays (the
  matchups or training runs with games left when it starts, nothing saved before), its progress and its results so far,
  rewritten from the trackers while it plays (at most every 5 s, and at the end with `finished`). A tool reads one file
  instead of starting `--status`. The shape (version 1: `items`, `shared`, `progress`, and `blocks` of type `grid`,
  `table`, `line`, `bars`) is documented in `plybench.report`; scripts write their own with the same `Report` and
  `ReportFile`. A failed write is a warning and never stops a run.
- `plybench.configs.names`: short names of config strings from the config grammar alone (params split at the commas
  outside brackets): what every config of an axis shares is left out, models are named by their name, an experiment's
  label wins, and two configs never get one name. Used by the reports and by `--check`.
- `--check --json`: every item has `key` (its results folder relative to the experiment's, the key of its report item),
  `name` and `names` (per axis); the plan has `shared`.

### Changed

- `TrainingHarness.load_epoch` (was `_load_epoch`) and `harness.plan.optimal_outcomes_of` (was `_optimal`) are public,
  for the reports.

### Fixed

- The comment on the CLI selection (`--games`, `--players`, `--trainees`, ...): it replaces the experiment's enabled lines
  of its axis, it does not narrow them.

## [4.10.1] - 2026-11-11

### Added

- Labels in experiment files: an optional `"label"` on any entry of a list (`{"value": ..., "label": "Text-REINFORCE", "enabled":
true}`), a name for plots and tools in place of the one built from the config. It is not part of the config, so renaming it
  changes no path and no result; `ToggleItem.to_dict` writes it only when set. The labels of enabled players, trainers, testers
  and opponents reach `Benchmark.labels` and `TrainingHarness.labels`, keyed by the config string the results write
  (`to_string()`); `plybench-plot` and `plybench-plot-training` name the lines, the trainers and the panel titles by them
  (`curve_labels` and `training_panel` take `overrides`), and `--check --json` gives them as `labels`.

## [4.10.0] - 2026-11-11

### Added

- `bandit`: a stochastic multi-armed bandit as a one-player game with chance, for the TAC's exploration experiment. One
  game is one press of one of 2 to 8 buttons (red, blue, green, ...); chance draws the reward from the button's
  distribution, and the reward is the return. A run of the bandit is a sequence of games. Each button has a finite reward
  distribution, so other families can be added; Bernoulli buttons only for now (+1 with the button's probability, else
  -1). Params: `p` (the win probabilities, fractions or decimals, e.g. `p=0.6;0.4;0.4;0.4;0.4`), `shift` (button $j$
  gets `p[(j - shift) mod K]`, so replicates over shifts $0..K-1$ put the best probability on each button once) and
  `rules=stated|hidden` (`hidden`: the prompt does not give the probabilities and is the same for every `p` and `shift`
  with the same number of buttons). Solvable: $Q^*(a) = 2p_a - 1$. The information state shows the reward
  (`pressed=red reward=+1`).

## [4.9.1] - 2026-11-09

### Fixed

- `--notify`: an epoch (training) or a matchup (benchmark) whose rounds were all on disk ends without a notification, so a
  resumed experiment no longer sends one per finished epoch or matchup; it still counts towards the progress.

### Changed

- `--check --json`: a benchmark plan's items name the game, player and opponent as the results do (`to_string()`), as a
  training plan's already did, so a tool matches an item with its matchup's results.

## [4.9.0] - 2026-11-09

### Added

- `--check --json` (`ExperimentPlan.optimal`, key `optimal`): per game config, the probabilities of a win, a draw and a
  loss under the optimal policy (`optimal_outcomes`), for every solvable single-player game; `--check` prints them. A
  game not yet solved is solved and saved in the minimax cache, as a run would.

## [4.8.0] - 2026-11-09

### Added

- A training phase's place in its `metadata.json`, key `place`: the experiment, the run (game, trainee, trainer,
  schedule, replicate), the epoch, the number of epochs and the phase (`train` or `test`; a test's tester is the
  matchup's opponent). Written by the harness, so a tool reads a training's results without plybench's folder layout.
  `EpochPhase.place(experiment)`; `run_matchup_concurrent`/`run_matchup_sequential` take `place`.
- `--summaries check|write` also checks a training phase's place, and writes it where it is missing or wrong (changing
  only `summary` and `place`).

### Changed

- `Saveable.save` (a matchup's `metadata.json`, the minimax cache) writes a temporary file and renames it over the old
  one, so a tool reading the file while a run saves it never sees half of it.

### Removed

- `plybench.harness.status.check_folder`, the folder-wide check of the one-off backfill of 4.7.0.

## [4.7.0] - 2026-11-09

### Added

- A running summary in each matchup's (and training phase's) `metadata.json`, key `summary`: per default metric the
  moments of its values (`n`, `sum`, `sumsq`, which add up over games and trackers) and the value with its interval
  (Wilson for rates, t for means). The harness updates it before it records a game, so it is written with `completed`;
  a run resumed on metadata without one starts it from the saved games. In `plybench.analysis.summary`.
- `--summaries check|write` for `plybench-run` and `plybench-train`: compare each stored summary with its games (exit 1
  on a difference), or store the games' summary where it is missing or differs, changing nothing else in the file.

### Changed

- `--status` reads the stored summaries and loads the games only of a matchup without one (or whose summary does not
  cover its games): 25,500 saved games in about 2 s instead of 6. `load_if_exists(games=False)` and
  `get_results(games=False)` load the metadata only.

## [4.6.1] - 2026-11-08

### Added

- `--status` for `plybench-run` and `plybench-train`: the saved games and their metrics so far, as JSON, for tools that
  poll a running experiment. Per matchup, or per training run, epoch and phase (training, and a test per tester), the
  games saved of those planned and the default metrics (outcomes, score, moves, tokens) with a Wilson interval for rates
  and a t interval for means. Nothing is played and no model is called; no optimality replay, no recognition and no
  bootstrap, so it stays cheap (25,500 saved games in about 6 s). In `plybench.harness.status` (`benchmark_status`,
  `training_status`).

## [4.6.0] - 2026-11-07

### Added

- The extra `api`: every remote provider (`plyllm[openai,gemini,grok,anthropic,mistral,metacentrum,vllm,ollama]`),
  without the local HuggingFace models, so a machine that only calls APIs or served models installs no torch,
  transformers or CUDA libraries (about 4 GB per environment). `plybench[api,viz]` is `all` without them.

## [4.5.0] - 2026-11-07

### Added

- `--check` for `plybench-run` and `plybench-train` (`--check --json` for tools): what the experiment would play, without
  playing a game or calling a model. Per matchup or training run the games planned and already saved, the models the
  players call, and every problem found: a player that cannot be built for a game, a trainee that is not a
  `LearnablePlayer`, a provider without credentials, a model the provider does not know, two training runs in one folder.
  Exit code 1 on a problem. In `plybench.harness.plan` (`benchmark_plan`, `training_plan`).
- `PlayerParams.models()`: the models a player calls, none by default; `LLMParams` returns its model. A plugin player
  with LLM parts names them here, so `--check` and total limits see them.
- The limit of a whole provider in the limits file, `{"metacentrum": {"*": {"max_concurrent": 4}}}`: every call to the
  provider, over all its models; it replaces `--concurrency` for that provider. `max_concurrent` only.

## [4.4.1] - 2026-11-07

### Changed

- Requires `plyllm>=1.6.0`.

## [4.4.0] - 2026-11-07

### Added

- `TrainingHarness.check_runs()`, called by `run()` before any game: a run's folder names its game, players and
  replicate, not its schedule or seed, so two runs of one experiment that would share a folder (e.g. one player with two
  schedules) are refused, and so is a resume into a folder whose `run.json` names another schedule, seed or config.
  Fields an older `run.json` does not have are not compared.
- Commands `plybench-plot` and `plybench-plot-training` (`plybench.cli.plot`, `plybench.cli.plot_training`), so the
  plots work from any checkout, e.g. plyagents; `scripts/plot.py` and `scripts/plot_training.py` still work.

## [4.3.0] - 2026-11-07

### Added

- `PlayerParams.display_name()`: a short name for plots and tables, `None` by default; `player_label` uses it when a
  player gives one (e.g. a plugin player naming its parts). Every built-in player's label is unchanged.
- `game_title`: a game's name and params on one line, e.g. "Monty Hall (num_doors=3, final=pick, host=standard)".
- `optimal_outcomes(game)` (`core/minimax.py`): the exact probabilities of a win, a draw and a loss of a single-player game
  under the solved policy, uniform among the optimal actions as `optimal:stochastic=True`, over every chance outcome.
  `optimal_value` turns them into a metric's value, and `plot_training.py --optimal` draws it as a dotted line, where a
  learner that plays optimally converges.
- `monty_hall` param `car`: integer weights of the doors, e.g. `car=3;1;1` (the car behind door 1 with 3/5). The first
  pick then matters: with `3;1;1` and the standard host, the optimal policy picks door 2 or 3 and switches (wins 4/5);
  picking door 1 and switching wins 2/5. Equal weights are the uniform game. Uniform games keep their strings, paths,
  minimax caches and recorded states.
- `monty_hall` rules `hidden_host` and `hidden_car`: the prompt hides one rule only.
- `monty_hall` variants where staying is the better choice: `prize=goat` (win if the final door hides a goat; 3 doors and
  the standard host: stay 2/3, switch 1/3), and the host `tempting` with `offer` (default 1/4; needs `final=pick`),
  which always opens a door when the first pick hides the car and otherwise opens a goat door with probability `offer`.
  After an opened door, staying wins 1 / (1 + (n - 1) · offer): 2/3 with 3 doors and 1/4. The rules of every variant are
  documented in `games/monty_hall/spiel.py`.

### Changed

- `monty_hall` `rules=hidden` hides the car's placement too ("You are not told how the car is placed."), so a hidden
  biased car and a hidden uniform car give the same prompt. The prompt of existing `rules=hidden` configs changes; their
  strings, paths and games do not.

- Training plots: a curve is labelled by its player, with the trainer, the training config and the replicate only where
  the curves of a panel differ in them (`curve_labels`); two players with the same label show their full configs. Panel
  titles are `game_title` and the tester, which is left out for a single-player game.

## [4.2.1] - 2026-11-05

### Fixed

- `solve_game` solves from a new initial state, not from the game's current state. Solving a game in progress gave the
  values of that subgame only (in a game with chance, with its outcomes so far known), and `load_or_solve` kept them in
  the cache file. The engine initializes its players before the first move, so its runs were not affected; the solved
  values of every built-in game are unchanged.

## [4.2.0] - 2026-11-05

### Added

- `plybench-play` and `plybench-analyze`: the interactive game and the benchmark statistics are installed with the package
  (`plybench.cli.play`, `plybench.cli.analyze`), as `plybench-run` and `plybench-train` are. `scripts/play.py` and
  `scripts/analyze.py` remain as thin wrappers.

## [4.1.0] - 2026-11-04

### Added

- `scripts/train.py --quiet`: prints only each phase's outcomes, the checkpoints and the run boundaries, not the progress of
  every game (`console_training_callbacks(progress=False)`).
- `scripts/run.py --quiet`: prints only the start and the outcomes of each matchup (`console_benchmark_callbacks(progress=False)`).
  The end line of a matchup now carries its outcomes (`win=…, draw=…, loss=…`) in both modes, as a training phase's does.
- `plybench-run` and `plybench-train`: the benchmark and training tools are installed with the package (`plybench.cli`), so a
  project that depends on plybench (e.g. plyagents) runs them at its locked version (`uv run plybench-train ...`). The
  repo-local `scripts/run.py` and `scripts/train.py` remain as thin wrappers, and the other scripts import their helpers
  from `plybench.cli.shared`.
- Per-model limits from a JSON file of the account: `--limits PATH`, else `$PLYBENCH_LIMITS`, else `./limits.json`
  (gitignored; `limits.example.json` shows the format). They used to be hard-coded in `scripts/_shared.py`.

### Changed

- `TrainingHarness.runs`: the runs of an experiment as a public property, replacing the private `_matrix()` that scripts
  and tests called to find a run's directories.
- `load_or_solve` keeps each solved game in memory for the rest of the process, keyed by the absolute path of its cache
  file. The `optimal` player is built for every game and read the file each time; it now reads it once. Callers share the
  returned `AVQCache` and must not change it.

### Fixed

- `extract_params` splits each parameter at its first `=`, so a value may contain `=` (a path, a model option); a
  parameter without `=` raises a `ValueError` that names it, instead of an unpacking error.

## [4.0.1] - 2026-11-03

### Added

- `load_or_solve(game)` (`core/minimax.py`): the solved values of a game (`AVQCache`), read from the minimax cache, or
  solved and saved there on first use. The `optimal` player loads its values through it (behaviour unchanged), and an
  agent outside plybench can read V\* and Q\* the same way.

## [4.0.0] - 2026-11-03

### Added

- `LLMPlayer.move`, a static method: one move of the `llm` player (prompt, call, parse, failed moves
  recorded as the model's), usable by any player that holds an LLM, with optional `context` placed
  between the state and the legal moves. `LLMPlayer.__call__` makes its moves through it; its prompts
  and records are unchanged.
- Seeding. An experiment may set a base `seed` (benchmark and training JSON, `--seed` inline); without one, as
  before, it runs unseeded. Each game's seed is derived from it and the game's record path, so a replayed round gets
  its seed back and every other game another (`ResultTracker.game_seed`). `TurnBasedEngine.play(..., seed=...)`
  seeds the sampled instance (nim, magic squares) and each player, each from its own stream: `Player.rng`, set by
  `Player.seed(...)`. The `random`, `optimal` and `mcts` players draw from it, and in a seeded game the `llm` player
  draws one seed per move for its LLM call (`LLMPlayer.move(..., seed=...)`); an unseeded game sends none. Records:
  `GameTracker.seed`, `GameStep.llm_seed` (the seed the provider took, `None` if it takes none), and the base seed
  in `metadata.json` and the training `run.json`. Continuing a matchup under another base seed is refused; loading
  results needs no seed. A matchup is seeded throughout or not at all: one recorded without a seed (before seeding)
  plays its missing games unseeded, with a warning, and its metadata keeps no seed.
- Provenance. Each run that plays games in a matchup adds a session to its `metadata.json`: package versions
  (plybench, plyllm and the package of each player, e.g. plyagents), the commit of each package run from a checkout
  and of the working directory, with a `dirty` flag for uncommitted changes, the command, the Python version, the
  start time and the rounds it played. The training `run.json` gets a session each time the run is started
  (`plybench.common.provenance`).
- Player plugins: `PlyBench()` registers the players of every installed package that names a `register(registry,
llm)` function in the `plybench.players` entry point group (e.g. plyagents), after the builtins. So the scripts can
  run those players and read their results. A plugin that fails to load stops `PlyBench()` with its name; one that
  takes a key already registered is refused.
- Moves of several LLM calls: `LLMCall` (`plybench.trackers.llm_call`) records one call (role, provider, model
  alias and vendor id, messages, reasoning, output, tokens, seed, failure). A player adds each with `PlayerOutput.add_call(...)`, which keeps the
  token fields the move's totals; the step stores them as `GameStep.calls`, and the usage analysis counts them as
  calls. A move of one call (the `llm` player) records as before.
- The cost of learning: a learner reports each LLM call of `propose` / `propose_epoch` with
  `LearnablePlayer.record_call(...)` (legal only there), and the calls are stored next to the update in
  `learner/<game_<round> | epoch>/llm_calls.json`, also for a proposal that taught nothing. `analysis.usage` reads them
  (`learning_calls`) and sums them per role (`calls_usage`) and in USD (`calls_cost`); `scripts/train.py` prints them
  per epoch after the learning curve.
- `GameEnding.serialized_state`: the state the game ended in (terminal, or the one a failed move left), so the
  last position can be rebuilt in any format, like every step's. `None` in older records.
- A directory named after configs (matchup, run, test phase) that is longer than 255 bytes is refused with a
  `ValueError` naming it, instead of an `OSError` during the run.

### Changed

- Requires `plyllm>=1.5.0` (the per-call seed).
- What is stored must read back unchanged, so a resumed run reads what the first run used. `GameTracker.add_move`
  refuses step data (`PlayerOutput.data` as the player's tracker records it) that JSON would change or cannot hold
  (tuples, non-string keys, numpy integers, NaN), with a `ValueError` naming the player. A learner's update is
  loaded back after `save_update` and must equal the proposed one, so the update type must compare by content
  (e.g. a dataclass); otherwise the update is refused before it is cached.
- The `random`, `optimal` (`eps`, `stochastic`) and `mcts` players and the sampled instances no longer draw from
  numpy's global or unseeded streams, so their draws differ from earlier runs. Earlier results stay valid; they
  were not reproducible before either.
- **Breaking:** `LearnablePlayer.train()` / `.eval()` and the `training` attribute are replaced by
  `set_mode(Mode.TRAIN | Mode.EVAL)` with the properties `mode` and `is_training`; `Mode` is in
  `plybench.common.enums`. A learner is still built in `Mode.EVAL`.
- **Breaking:** `LearnablePlayer[U]` is generic in its update type, and a learner now writes
  `propose(game) -> U | None` (all sampled work) and `commit(update)` (deterministic), plus
  `save_update` / `load_update`, instead of `_observe` / `_update`. `propose_epoch` / `commit_epoch`
  are optional, once per epoch. `_observe` / `_update` are now concrete: each proposed update is
  saved under the epoch's `workdir` (`game_<round>/`, `epoch/`) and, on a resumed epoch, loaded and
  committed again instead of proposed again, so the resume rule holds for every learner.

### Tests

- The first tests of `TrainingHarness`: a stub learner with sampled proposals is trained for two
  epochs, interrupted and resumed (`tests/test_learnable.py`).

## [3.0.6] - 2026-10-27

### Changed

- Requires `plyllm>=1.4.1`.

## [3.0.5] - 2026-10-22

### Changed

- Requires `plyllm>=1.3.2`.

## [3.0.4] - 2026-10-18

### Changed

- Requires `plyllm>=1.3.1`.

## [3.0.3] - 2026-10-16

### Changed

- Requires `plyllm>=1.3.0`.

## [3.0.2] - 2026-10-16

### Changed

- Requires `plyllm>=1.3.0`.

## [3.0.1] - 2026-10-16

### Added

- `results/llm_blocks.jsonl`: one JSON line (`PromptBlock`) for each prompt the provider blocked. It holds
  the time, the player, the reason, the attempt and the number of attempts, the input tokens, and the
  system and prompt messages. It is appended under an exclusive lock (`ThreadSafeAppendable`), so
  benchmark processes running at the same time do not interleave lines.
- `MoveFailure` in `common.enums`: why a player gave no playable move (`MALFORMED`, `ILLEGAL`, `REFUSAL`,
  `PROMPT_BLOCKED`, `NO_ACTION`). `to_move(detail)` writes the recorded `FAIL: <label> (<detail>)` text
  and `MoveFailure.from_move(move)` reads it back, also from results recorded before this release.

### Changed

- `PlayerOutput.failure_reason: str` is replaced by `failure: MoveFailure | None` and `failure_detail: str`.
  The recorded move text is unchanged, except a player that returns no action and no reason: it was
  recorded as `FAIL: None` and is now `FAIL: No action ()`.

- The LLM player sends a blocked prompt (plyllm's `FailureKind.PROMPT_BLOCKED`) again, up to 3 times. The
  same Gemini prompt was blocked in one game and answered in another, so a block was not the model's move.
  If every attempt is blocked, the move fails as `Prompt blocked (...)`; before, it failed as `Refusal (...)`.
  Needs plyllm 1.2.2, which adds `PROMPT_BLOCKED`.

## [3.0.0] - 2026-10-10

### Added

- `LLM.calculate_cost(..., batch=True)`: the cost at the provider's Batch API price. Each model carries a
  `batch_ratio` (0.5 for OpenAI, Claude, Gemini and Mistral; 0.8 for `grok-4.3` and `grok-4.20-reasoning`;
  none for `grok-4.5` and Metacentrum, which raise), and Gemini models whose batch cache-read price
  differs from half the standard one carry it as `batch_cached_input_cost`. Nothing sends batch requests
  yet; standard prices are unchanged.
- `LLM.aclose()` closes every provider's connection pool. Await it at the end of the `asyncio.run()` that
  made the calls; the live tests do, which removes their "Event loop is closed" log noise.
- `claude-sonnet-5.5` on the Claude provider ($2.00 / $10.00, cache read $0.10; all five effort
  levels). Thinking cannot be turned off: the API rejects `"disabled"`, and its `"between_tools"`
  mode is not supported by the harness.
- `claude-haiku-5.5` on the Claude provider ($0.10 / $0.50, cache read $0.01, for prompts up to 100k
  tokens; prompts over 100k cost $0.50 / $2.50 and are not modelled). All five effort levels; thinking
  can be turned off at `high` or below. The live tests use it instead of `claude-sonnet-5`.
- `gpt-6.1-sol` on the OpenAI provider ($2.00 / $10.00, cached input $0.10; `low` to `max`).
- `mistral-large-4` on the Mistral provider, at the sale price of $0.68 / $2.09 (cached $0.07).
  Mistral gives no end date for the sale; the list price is $1.36 / $4.18.
- A request timeout for every remote provider: 600 s by default, set per provider with
  `OPENAI_TIMEOUT`, `GROK_TIMEOUT`, `CLAUDE_TIMEOUT`, `GEMINI_TIMEOUT` or `MISTRAL_TIMEOUT` (seconds).
  OpenAI, Grok and Claude used to wait without limit.
- `FailureKind.REFUSAL`, raised by every provider that signals a declined request: a refusal item
  (OpenAI, Grok, Metacentrum), `stop_reason: "refusal"` (Claude) or a safety block (Gemini). Mistral
  has no such signal.
- `LLMCallError.response`: for `unparseable` and `refusal` failures, the answer that did arrive, with
  its text, reasoning and tokens.
- `LLM.served_models(provider)`: the model ids a provider's endpoint lists right now (free; every
  remote provider), to catch a retired or mistyped model before a run.
- `retired=True` on a registry model: it still resolves and costs, so recorded results load, but a new
  call fails with a clear message instead of the provider's 400. The five models e-INFRA no longer
  serves (`deepseek-v4-flash`, `deepseek-v3.2-thinking`, `qwen-3.5-122b`, `glm-5.2`,
  `mistral-small-4`) are marked retired.

### Changed

- **Breaking.** The LLM layer moved to its own package, [plyllm](https://pypi.org/project/plyllm/)
  (1.0.0), which PlyBench now depends on. Replace `from plybench.llm import ...` (and its submodules) with
  `from plyllm import ...`; the API is otherwise the same. The provider extras (`plybench[openai]`, ...,
  `plybench[all]`) install the matching plyllm extras. The LLM entries in this section describe the code
  as it moved, so they hold for plyllm 1.0.0. `make test-models` and `make test-live` moved with it.
- Metacentrum is configured only through `METACENTRUM_API_KEY` and `METACENTRUM_BASE_URL` (plyllm reads
  no `OS_API_KEY` / `OS_BASE_URL`).
- `PlyBench()` passes the prompt cache key `PlyBench` to plyllm (whose default is `PlyLLM`), so OpenAI,
  Grok and Mistral requests keep sharing the cache they used before.

- **Affects results.** `LLMPlayer` records an answer that does not fit the schema, or a refusal, as a
  failed move (`Wrong action format (...)` or `Refusal (...)`) instead of aborting the run. Before, a
  resumed run replayed the game until the model answered, so these failures never reached the results.
  This only applies to the `structured` output strategy and to refusals; no released benchmark uses
  either. With the `text` strategy, an OpenAI, Grok, Metacentrum or Gemini refusal used to be recorded
  as `Wrong action format ()`; it is now `Refusal (...)`.
- Structured output is checked in one place for every provider, and a mismatch raises
  `LLMCallError(unparseable)` with the raw answer attached. Providers send the schema themselves
  instead of using the SDKs' parse helpers; the requests are unchanged.
- Without an explicit concurrency, each provider now uses its own default: 4 in-flight requests for
  Metacentrum (was 10; the shared endpoint answered 429 to 10 parallel calls) and 10 for the rest.
  `LLMConfig.default_concurrency` is now `int | None`, with `None` as the default.
  `--concurrency N` and `PlyBench(concurrency=N)` work as before. Speed only; answers are unchanged.

- `claude-haiku-4.5` sends the pinned snapshot `claude-haiku-4-5-20251001` instead of the
  `claude-haiku-4-5` alias. It is the same model; the models endpoint lists only the snapshot.
- `grok-4.20-reasoning` no longer accepts `reasoning_effort`. xAI documents the parameter only for
  `grok-4.7`, `grok-4.6`, `grok-4.5` and `grok-4.3`; a config that sets it now fails before the request.

- One retry rule for every provider: only 408, 409, 429 and 5xx responses and transport failures are
  retried. OpenAI, Grok, Claude and Metacentrum used to retry every error, so a rejected request
  (400, 401, ...) was sent ten times before it failed.
- Claude sends one request instead of streaming, like every other provider. The timeout now caps the
  whole answer, so raise `CLAUDE_TIMEOUT` for long max-effort runs.
- An option a model cannot honour raises `ValueError` before the request instead of being dropped:
  - `temperature` on a model that rejects it: Grok, the effort-based Claude models, and OpenAI models
    while reasoning (OpenAI and Claude Sonnet 4.6 / Haiku 4.5 take it only with thinking off);
  - `reasoning_effort` with thinking off, except on the Claude models with an effort parameter, where
    it also sets answer length;
  - thinking on without an effort on models that would then not reason (`gpt-5.4`, `gpt-5.4-mini`,
    `gpt-5.4-nano`, whose default effort is `none`, and Metacentrum `gemma-4`);
  - thinking off on models that always reason: `gpt-6-astra`, `gpt-6.1-sol`, the Pro models,
    `gpt-5-mini`, `gpt-5-nano`, `grok-4.5`, `grok-4.20-reasoning`, Metacentrum `gpt-oss-120b` and
    `deepseek-v4.1-flash`.
    No benchmark config is affected: their request parameters are unchanged.
- Metacentrum `mistral-medium-3.5` no longer accepts `thinking_enabled=True`: with it, the model
  returned no reasoning (probe, 2026-10-09), so the flag claimed reasoning that did not happen.
- OpenAI: thinking on asks for the reasoning summary even without an explicit effort; before, the
  trace came back empty in that case.

### Fixed

- Claude: `claude-haiku-4.5` sends `max_tokens` 32000 by default, like the other Claude models, instead
  of 16000. At `reasoning_effort=high` the 16000 cap cut the thinking budget from 16384 to 14976 and left
  1024 tokens for the answer. **Affects results** of `claude-haiku-4.5` at `high`; it has not been run.
- Claude: cache writes are costed at 1.25x the input price, the 5-minute cache-write rate, instead of
  the plain input price. The system prompt is cached on every call, so the first call on a prompt was
  under-charged. `LLMTokens` has a new `cache_write_tokens` field (part of `input_tokens`), and
  `LLMModel` a `cache_write_cost` (`None` = the input price, as on every other provider). Recorded
  results carry no cache split, so their costs do not change.
- Claude: a refusal under a schema is reported as `refusal`. The SDK's parse helper used to fail on
  the refusal text first, so it surfaced as a schema failure.
- Metacentrum: the inline `<think>` block is stripped from schema-enforced answers too.
- Metacentrum: models that get the schema in the prompt (`gemma-4`, `glm-5.3`, `qwen-3.8-27b`) are told
  to fill in an instance of it. **Affects results** of the `structured` strategy on these models: with
  the old wording, `gemma-4` copied the schema back in 5 of 6 game prompts (2026-10-09, 10 prompts
  per wording); the new one answered all 10.
- Mistral: `reasoning_effort` accepts only `high`. The API rejects the other levels the SDK lists
  (`mistral-small-2603`: "Must be one of (none, high)"), so such a config now fails before the request.
- Gemini: connection failures and timeouts raised by the HTTP layer are retried and classified as
  `connection` or `timeout` instead of failing at once as `other`. The client now always uses httpx;
  genai used to switch to aiohttp whenever it was installed (the `anthropic` extra pulls it in).

- Thinking off now turns reasoning off. Before, these models kept reasoning at their default: OpenAI
  (sends effort `none`), `grok-4.3` (effort `none`), `gemini-2.5-flash` and `gemini-2.5-flash-lite`
  (`thinking_budget=0`), and Metacentrum `qwen-3.5`, `qwen-3.8-27b`, `qwen-3.8-flash-next`
  (`enable_thinking: false`; the `thinking: false` sent before had no effect) and `kimi-k3`
  (`thinking: false`). Checked on Metacentrum with reasoning-token counts on 2026-10-09. **Affects
  results** only of configs with thinking off; no benchmark config has one.
- Metacentrum: `temperature` is sent. It was dropped on every model.
- Gemini: cached input tokens are priced at the context-caching rate (for example $0.03 on
  `gemini-2.5-flash`). They were costed at $0. 3.7 Flash and 3.5 Flash stay at $0: Google's pricing page
  lists no price for them. Recorded results are not affected: their steps carry no cached-token split.

### Removed

- The `new_api` flag on OpenAI, Grok and Metacentrum models. It was set on every model, so the only
  thing it did was drop `temperature`.
- `grok-4.7` and `grok-4.6` from the Grok provider. xAI's docs still list them, but the API answers
  404 ("does not exist or your team does not have access to it") for this account, and no run used them.

### Deprecated

- `gpt-5-mini` and `gpt-5-nano` shut down on 2026-12-11; `gpt-5.4-nano` on 2027-04-01.
- `gemini-3.1-flash-lite` shuts down on 2027-05-07. Google recommends `gemini-3.5-flash-lite`.

## [2.1.2] - 2026-10-05

### Changed

- Require clankers >= 3.0.0. Notifications now use neutral labels (`Done`, `Info`, `Failed`); set
  `CLANKERS_THEME=starwars` to restore `Roger, roger`, `Blast them!` and `Uh-oh`.

## [2.1.1] - 2026-10-02

### Changed

- The paper's experiment definitions (`experiments/benchmarks/{ttt,nim,connect_four,connect_four_long}.json`)
  are no longer in the repository; `templates/benchmark.json` is the starting point for a new experiment.
  `experiments/` and `results/` are ignored.

## [2.1.0] - 2026-10-02

### Added

- `ModelConfig.from_string` / `to_string` / `slug`, using the `<provider>:<model>[:<options>]` tail of a
  player config, and `parse_options` / `options_to_string` exported from `plybench.llm`. An unknown
  `reasoning_effort` now fails when the config is parsed rather than at the provider.
- `ReplayedStep` carries the legal and optimal move strings of each replayed move; `TurnBasedReplayer`
  gains `reward_range` and `probe`, and `ReplayerCache` builds one replayer per game config.
- `CIBundle.fmt`, and `TurnBasedState.child` / `children`.

### Changed

- **Breaking:** `JudgedStep` is renamed to `ReplayedStep`; `TurnBasedReplayer.replay_steps` (which
  returned `StepStats`) is renamed to `replay_stats`, and `replay_judged` to `replay_steps`.
  `MoveRecord.from_replayed` replaces `collect_moves`.
- A pydantic `ValidationError` raised inside a provider SDK is now classified as
  `FailureKind.UNPARSEABLE`. New benchmark runs may therefore count some failures under a different
  kind than runs recorded before this release.
- `qwen-3.8-27b` on the Metacentrum provider is marked `weak_structured_output`, and the proxy's
  repeated pydantic serializer warnings are silenced.

### Removed

- **Breaking:** partitioned analysis (`stats/partition.py`, `stats/move_features.py`,
  `BenchmarkAnalysis.analyze_partition` / `analyze_recognition`, `--partition` / `--bins` in
  `scripts/analyze.py`), the `analysis/studies/` package (scaling and cross-game comparison) with
  `scripts/analyze_scaling.py` and `scripts/compare_games.py`, `statistics/regression.py`,
  `CombinedEstimate` / `combine_independent` / `combine_comparisons`, and `recognition.step_recognized`.
- The reasoning-trace and action-error analysis is no longer part of PlyBench; it lives in the
  separate `plybench_analysis` package, which depends on this one.

## [2.0.1] - 2026-09-24

### Added

- `claude-opus-5.5` and `claude-fable-5.1` on the Claude provider, `grok-4.7` and `grok-4.6` on the
  Grok provider (all four take the `xhigh` effort level; `grok-4.7`/`grok-4.6` are the first Grok
  models to do so), and `deepseek-v4-flash` on the Metacentrum provider.
- `max` reasoning effort on the `gpt-5.6-sol`, `gpt-5.6-terra` and `gpt-5.6-luna` models, which
  OpenAI documents but the repository did not accept.

### Changed

- `claude-sonnet-5` pricing corrected to $2.00 / $10.00 per 1M input / output tokens with a $0.20
  cache-read rate. Anthropic made the introductory price permanent instead of raising it to
  $3.00 / $15.00 on 2026-09-01, so recomputed costs for Sonnet 5 runs will drop.
- `gemini-3.6-flash` pricing corrected to $0.75 / $3.75 per 1M input / output tokens, the rate in
  force through 2026-12-31 (it rises to $1.50 / $7.50 on 2027-01-01).

### Removed

- `gemini-3-pro` (`gemini-3-pro-preview`), which Google shut down on 2026-03-09. Use `gemini-3.1-pro`.

### Deprecated

- `gemini-3-flash` (`gemini-3-flash-preview`) is deprecated by Google in favour of `gemini-3.6-flash`;
  it is still served and no shutdown date has been announced.
- `deepseek-v3.2-thinking`, `qwen-3.5-122b`, `glm-5.2` and `mistral-small-4` are no longer served by
  e-INFRA on the Metacentrum provider. The definitions are kept so existing experiment configs and
  recorded results still resolve, but requests against them will fail.

## [2.0.0] - 2026-09-22

### Added

- Training harness for learnable players: run combinations of games, trainees, trainers, training
  schedules and replicates, with an untrained baseline (epoch 0) and frozen evaluation against each
  tester after every training epoch. Checkpoints and game records are saved under `results/training/`
  so interrupted runs can resume.
- `LearnablePlayer` and `CheckpointedParams` extension points for custom players. Training games run
  sequentially on one learner, with per-game `observe` and end-of-epoch `update` hooks; evaluation
  games use frozen checkpoints and can run concurrently.
- `scripts/train.py` accepts a JSON experiment from `experiments/training/` or an inline run, with
  controls for per-provider requests, evaluation rounds and concurrent runs. It prints learning curves
  and supports console progress and optional epoch notifications.
- `TrainingAnalysis` and `LearningCurve` compute per-epoch matchup metrics and the change from the
  untrained baseline. `StepData` provides structured access to recorded player output, including a
  `thinking` fallback for reasoning stored in the full response.
- Pyright type checking in CI and through `make typecheck` (also included in `make lint`).

### Changed

- **Breaking:** Import `Benchmark` and `BenchmarkResults` from `plybench.harness.benchmark.benchmark`
  and `plybench.harness.benchmark.results`, respectively, instead of
  `plybench.harness.benchmark` and `plybench.harness.results`. The `BenchmarkResults` re-export from
  `plybench.harness` remains.
- **Breaking:** The matchup runner is now `run_matchup_concurrent` (with `matchup_callbacks` in place
  of `benchmark_callbacks`). `run_matchup_sequential` supports a shared player and an after-game hook
  for training. `BenchmarkCallbacks` inherits the shared matchup and round hooks from
  `MatchupCallbacks`.
- The LLM router imports provider clients only when their provider is configured. Game interfaces,
  engines and provider clients have more specific type annotations.

## [1.3.0] - 2026-09-19

### Changed

- Notifications are now delivered by [clankers](https://pypi.org/project/clankers/) (>= 2.0.0)
  instead of the in-repo `NotificationClient`. `NTFY_URL` is now the _server base_ url (e.g.
  `https://ntfy.sh`) and the new `NTFY_TOPIC` is required; a token still comes from `NTFY_TOKEN` and
  an optional request timeout from `NTFY_TIMEOUT`. clankers also reads
  `~/.config/clankers/config.toml`, and its `.env` values take precedence over the process
  environment (the reverse of the old client).
- `scripts/run.py --notify` wraps the run in `clankers.Engage`, which announces the start and reports
  the duration and outcome at the end. Both closing messages are built from the live progress, so a
  success reports the matchups and rounds completed and a crash reports how far the run got before
  the exception.
- Per-matchup progress is sent as a neutral `blastthem` message rather than a success one; only the
  finished run reports success.

### Removed

- `plybench.observability.notifications` (`NotificationClient`), the `PlyBench.notif` property and
  the `PlyBench(notif_enabled=...)` argument. Send notifications with `clankers` directly.
- `requests` as a direct dependency; it now arrives through clankers.

## [1.2.0]

### Added

- Mistral provider behind the `mistral` extra (also included in `all`), reading `MISTRAL_API_KEY`.
  Ships `mistral-medium-3.5` and `mistral-small-4`.
- Per-model rate limits: `ModelLimits(max_concurrent, rps, tpm)` installed with
  `LLM.set_model_limits(provider, model_name, limits)` (and `set_embedding_model_limits` for embedding
  endpoints). The gate sits in the shared dispatch path every client routes its API call through, so
  it applies to all providers. Token pacing reserves an estimate before each call (prompt plus
  `max_tokens`, or the model's `default_output_estimate`) and reconciles it against reported usage;
  `ModelLimits.scaled(factor)` leaves headroom when several processes share an account. No shipped
  model carries a quota — published allowances are account-specific — and the repo-local scripts keep
  theirs in `LIMITS` in `scripts/_shared.py`.
- Embeddings as a first-class capability next to generation: `EmbeddingModel`, `EmbeddingModelConfig`,
  `EmbeddingTask`, `EmbeddingBatch`, `EmbeddingTokens`, plus `LLM.embed`,
  `LLM.get_available_embedding_models`, `LLM.resolve_embedding_model` and
  `LLM.calculate_embedding_cost`. `LLMClient.embed` now owns task formatting, the context guard,
  batching to the model's `max_batch_size` and merging the batches; a provider only implements
  `_embed_batch`.
- Gemini embeddings (`gemini-embedding-2`, with the documented `task:`/`title:` input prefixes per
  `EmbeddingTask`) and OpenAI embeddings (`text-embedding-3-small`, `text-embedding-3-large`).
- Move-level analysis. `MoveRecord`/`collect_moves` pair every judged move with its verdict, branching
  factor and reasoning trace; `MoveMetric` and `MoveFeature` name what is measured and what it is
  binned by; `BenchmarkAnalysis.analyze_partition(partitioner)` and `.analyze_recognition()` split a
  matchup's moves into groups and compare each group against the baseline.
- Recognition analysis: `plybench.analysis.recognition` detects whether a reasoning trace names the
  real game behind an obfuscated variant, exposed as the `recognition_rate` metric and as the
  `by_recognition()` partitioner.
- Studies over a whole experiment: `analyze_scaling` (does token spend slope up with tactical
  sharpness, and does spending more buy accuracy within a difficulty bin) and `compare_games` (per
  model and per opponent, game A minus game B on move quality).
- Statistics: `two_proportion_test`, `mean_difference_test`, `compare_for_family`,
  `combine_independent`/`combine_comparisons`, `linear_fit` and `fit_difference`, plus
  `bundle_for_family` and observation-level pooling of a metric across matchups (`MetricPool`,
  `pooled_bundle`).
- Token accounting, re-exported from `plybench.analysis`: `benchmark_usage`, `matchup_usage`,
  `total_usage`, `group_by`, `entry_cost`, `total_cost` and `model_label` sum what an experiment spent
  from its recorded results, with USD for the providers this process has credentials for.
- Plotting behind the new `viz` extra (matplotlib, also included in `all`):
  `plybench.analysis.visual` with a domain-free core (`Figure`/`Panel`/`Layer`, axes, ticks, legend,
  palette, `render`) and the benchmark glue that feeds it (`build_series`, `StyleEncoder`, metric and
  player/game labels).
- Per-move progress: `BenchmarkCallbacks.move_complete_callback` (bridged to the game loop by
  `BenchmarkCallbacks.for_round`) and `GameTracker.steps_of`. The console callbacks now print which
  rounds are in flight versus queued and a running move count, throttled to one line per matchup every
  `MOVE_LOG_INTERVAL` seconds.
- `NotificationClient.wrap` sends a notification when the wrapped call raises, so a crashed run is
  reported and not only a finished one; `scripts/run.py --notify` wraps the benchmark with it.
- `gemini-3.7-flash`, and `qwen-3.8-27b` on the Metacentrum provider (low/medium/xhigh reasoning).
  The Mistral models and `qwen-3.8-27b` are enabled in the prepared `ttt`, `nim` and `connect_four`
  experiments.
- Scripts: `plot.py` (a metric across games, one line per model), `tokens.py` (token/USD totals for an
  experiment), `import.py` (restore an archive produced by `export.py`), `analyze_scaling.py` and
  `compare_games.py` (the two studies). `analyze.py` gained `--partition` and `--bins`, and `run.py`
  gained `--rounds-concurrency` alongside a `--concurrency` that now means in-flight requests per
  provider.
- README: the paper (arXiv) link, a citation block, PyPI/arXiv/license badges and a section on the two
  rate-limit layers; `Paper` was added to the project URLs.

### Changed

- **Breaking:** `LLMClient.__init__` takes `(models, embedding_models, concurrency)`, and `embed` is now a base-class
  template method — a custom client implements `_embed_batch(model, texts)` returning an
  `EmbeddingBatch` instead of overriding `embed`.
- **Breaking:** `LLM.embed(provider, model_name, texts)` became `LLM.embed(model_config, texts, task)`, taking an
  `EmbeddingModelConfig` and an `EmbeddingTask`.
- **Breaking:** The HuggingFace provider is embeddings-only: `HuggingFaceLLMModel` is now
  `HuggingFaceEmbeddingModel` and `huggingface_models()` is `huggingface_embedding_models()`. The
  supported alias (`sup-simcse-bert`) and the `hf_models=[...]` bootstrap are unchanged.
- `PlyBench(concurrency=...)` and `LLMConfig.from_env(default_concurrency=...)` set the per-provider
  ceiling, with `DEFAULT_CONCURRENCY` (10) exported from `plybench.llm`. The Metacentrum client
  defaults to 4.
- `safe_call` accepts `retry_if` to narrow `retry_errors` for SDKs that funnel every HTTP failure into
  one exception type.
- Public names that analysis callers need: `z_score` (was `_z`), `options_to_string` (was
  `_options_to_string`), and `JudgedStep` (was `_JudgedStep`), which now also carries the branching
  factor and the size of the optimal-action set and is reachable via
  `TurnBasedReplayer.replay_judged`.
- The per-matchup extractor suite moved behind `matchup_suite(tracker, registry, include_fails)`, which
  adds the extractor groups whose preconditions a matchup meets (recognition, optimality/regret).
- The website export writes every metric under its enum value instead of a hard-coded allow-list, so a
  newly added metric reaches the site without touching the exporter; only `moves_per_game` is renamed
  (to `player_moves_per_game`).
- The prepared `nim` experiment plays with the `state` observation type instead of `actions`, and the
  `ttt`/`nim` player lists are ordered by reasoning effort.

### Fixed

- `--concurrency` never reached the providers: it only paced rounds within a matchup, so provider
  semaphores kept their default. Rounds are now paced by `--rounds-concurrency` and `--concurrency`
  configures every provider.
- The Inverse Nim and Story Nim engines built their underlying game from inverse-space pile sizes
  instead of complementing them as `reset()` does, so replaying a recorded game (and therefore
  optimality/regret) started from the wrong position. `build_replayer` also resets the engine before
  the solver sees it.
- Metacentrum structured-output calls looked for a `reasoningreasoning` output item, so reasoning
  traces were silently dropped whenever an output schema was used.

## [1.1.0]

### Added

- Grok provider (xAI) behind the `grok` extra, reusing the OpenAI-compatible endpoint. Reads
  `GROK_API_KEY` and the optional `GROK_BASE_URL` (defaults to `https://api.x.ai/v1`). Ships
  `grok-4.5`, `grok-4.3` and `grok-4.20-reasoning`.
- Anthropic Claude provider behind the `anthropic` extra (also included in `all`), reading
  `CLAUDE_API_KEY`. Ships `claude-fable-5`, `claude-opus-5`, `claude-opus-4.8`, `claude-sonnet-5`,
  `claude-sonnet-4.6` and `claude-haiku-4.5`, mapping reasoning effort onto Anthropic's thinking
  budget (with a numeric budget for models that take no effort parameter).
- Progress notifications through [ntfy.sh](https://ntfy.sh): `NotificationClient` reads `NTFY_URL`
  and `NTFY_TOKEN`, is exposed as `PlyBench.notif` and enabled with `PlyBench(notif_enabled=True)`.
  `scripts/run.py --notify` pushes a message per finished matchup — elapsed time, rounds completed
  and an ETA derived from round throughput — plus a final summary. Send failures are logged as
  warnings instead of interrupting the run.
- Console progress logging during a benchmark: per-matchup start/end plus a running `done/total`
  round counter that skips rounds resumed from an earlier run.
- `max` reasoning effort, and `kimi-k3` on the Metacentrum provider (replacing `kimi-k2.5`).
- The Grok, Claude and Kimi K3 models in the prepared `ttt`, `nim` and `connect_four` experiments.
- `scripts/play.py` prints the player's reasoning trace when one is available.

### Changed

- `console_benchmark_callbacks` moved from `plybench.callbacks.benchmark_callbacks` to
  `plybench.callbacks.console_callbacks`.
- `requests` is now a runtime dependency (used by the notification client).

### Removed

- `plybench.harness` no longer re-exports `Benchmark`, `run_matchup`, `single_game` and
  `order_players_for_game`; import them from `plybench.harness.benchmark` and
  `plybench.harness.matchup` instead.

## [1.0.0]

Initial release of PlyBench.

- Benchmark harness for LLMs, MCTS, optimal solvers, random, and human players.
- Built-in games: tic-tac-toe family, nim family, connect four, breakthrough.
- Analysis pipeline with confidence intervals and minimax-based optimality/regret.
- Open registries for adding custom games and players.
- LLM providers as optional extras (`openai`, `gemini`, `metacentrum`, `huggingface`, and
  `all`); the core install pulls in no provider SDKs, and the router wires up only the providers
  whose dependency is installed (and configured).
- HuggingFace provider that runs models locally (downloading them to the HuggingFace cache) and
  exposes embeddings through `LLM.embed`. Declare the environment's models with
  `PlyBench(hf_models=[...])`; they are downloaded/verified at bootstrap, and requesting a model
  that was not bootstrapped raises a helpful error. Reads `HF_TOKEN` for gated/private models.
  Ships one supported model: `sup-simcse-bert` (`princeton-nlp/sup-simcse-bert-base-uncased`).

[Unreleased]: https://github.com/radajakub/plybench/compare/1.3.0...HEAD
[1.3.0]: https://github.com/radajakub/plybench/compare/1.2.0...1.3.0
[1.2.0]: https://github.com/radajakub/plybench/compare/v1.1.0...1.2.0
[1.1.0]: https://github.com/radajakub/plybench/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/radajakub/plybench/releases/tag/v1.0.0
