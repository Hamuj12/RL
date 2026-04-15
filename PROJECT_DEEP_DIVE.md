# NBV-via-RL Project Deep Dive

This document is a teaching-oriented explainer for the project in this repository:

- `README.md`
- `project_spec.md`
- `env/`
- `evaluation/`
- `policies/`
- `scripts/`
- `plots/`
- `reward_ablation/`
- `lambda_sweep_current_positive_delta/`
- `ppo_long_run/`
- `final_analysis/`
- `slides/main.tex`

The goal is to explain the project from the ground up for a reader who is comfortable with computer vision but new to reinforcement learning.

## 1. Executive summary

This project asks a very specific question:

Can we place a lightweight RL policy on top of a frozen object detector so that, instead of always processing only the full image once, the system sometimes chooses one more crop or zoom when that extra sensing is worth the budget?

The answer, in this repository, is "yes, but only modestly, and only when the policy is very conservative."

The core setup is not "train RL to replace YOLO." It is "keep YOLO fixed, and learn a budget-aware sensing policy around it." The detector is wrapped by `env/detector.py` and is treated as a frozen black box. The RL environment in `env/nbv_env.py` starts every episode with a full-frame detector call, then lets the agent decide whether to stop immediately or spend more sensing budget by moving or zooming the crop window. Each extra action triggers another crop render and another detector pass.

That framing matters because the baseline is already strong. The saved final analysis in `final_analysis/analysis_summary.json` shows that the immediate-stop full-frame baseline achieves about:

- mean final best IoU: `0.781`
- success rate at IoU >= 0.5: `0.88`
- processed area: `1.00`
- detector calls: `1.0`

So the RL policy is not starting from a weak detector that obviously needs help. It is starting from a detector that already works well most of the time. That makes this a "strong-baseline regime": extra actions only help on a minority of images, and unnecessary actions are expensive.

The best result in the repository is PPO with `lambda_cost = 0.10`, using the `current_positive_delta` reward. Its aggregate performance from `final_analysis/final_results_table.csv` is about:

- mean final best IoU: `0.787`
- success rate at IoU >= 0.5: `0.89`
- processed area: `1.07`
- detector calls: `1.11`

That is a real improvement, but it is a small one. The gain is roughly:

- `+0.005` mean IoU over the full-frame baseline
- `+0.01` success rate
- at the cost of about `+7%` more processed area on average

This is the most important conclusion of the whole project:

> RL helps here mainly by learning when not to act, and by occasionally spending one useful extra crop on hard examples.

The policy is valuable when it behaves like a conservative decision layer:

- most of the time, stop immediately because full-frame YOLO is already good
- sometimes, take one extra crop because the full-frame view missed the target or localized it poorly
- almost never keep acting blindly

The opposite behavior is disastrous. The lambda sweep in `lambda_sweep_current_positive_delta/lambda_sweep_summary.json` shows that low `lambda_cost` values such as `0.02` and `0.05` cause the PPO policy to over-act:

- mean steps: `5.0`
- mean processed area: `3.224`
- mean final best IoU: `0.484`

At the other extreme, high `lambda_cost = 0.20` makes the policy collapse to immediate stopping, which essentially reproduces the full-frame baseline:

- mean final best IoU: `0.781`
- success rate: `0.88`
- processed area: `1.00`

So the project does not show a dramatic "RL beats CV" story. Instead, it shows a narrower and more interesting lesson:

RL can learn a cost-sensitive active-perception policy, but in a regime where the detector is already strong, the best policy is conservative, the gains are incremental, and reward design matters more than algorithm novelty.

There is also a second important conclusion from the checkpoint analysis in `ppo_long_run/checkpoint_comparison_summary.json`: later PPO checkpoints got worse, not better. The best checkpoint was the `5000`-step model:

- `ppo_model_5000_steps`: IoU `0.787`, area `1.07`
- `ppo_model_10000_steps`: IoU `0.698`, area `1.38`
- `ppo_model_15000_steps`: IoU `0.230`, area `2.59`
- `ppo_model_20000_steps`: IoU `0.230`, area `2.59`

That means the final saved policy is not automatically the best policy. Validation-based checkpoint selection is essential in this project.

If you only remember one sentence, it should be this:

> This repository demonstrates a small but real active-perception gain from PPO, and the gain comes from learning a cautious "stop unless extra sensing is clearly worth it" policy rather than from aggressive exploration of the image.

## 2. Problem motivation

### 2.1 Why object detection can be framed as active perception here

In ordinary object detection, we usually assume a fixed input image and a fixed inference procedure: run the detector once on the whole frame, then accept the result.

This project asks whether that is the only reasonable choice when sensing is budgeted.

Suppose the system is allowed to do one of two things after the first detector pass:

1. Stop and accept the current result.
2. Spend additional budget to inspect a more focused crop.

That is an active-perception problem because the system is no longer passively consuming a fixed image. It is making sequential decisions about what visual evidence to acquire next.

In this repository, "next-best-view" is image-space NBV, not physical camera-motion NBV. The agent does not move a 3D camera in the world. Instead, it changes the crop window inside a static image:

- pan up/down/left/right
- stay
- zoom in
- zoom out
- stop

Those choices live in the image plane, but they still change what the detector sees next. Because the crop is always resized to a fixed detector input size (`256 x 256` in the saved experiments), zooming into a smaller region makes the target occupy more detector pixels. That can rescue detections that were too small, too cluttered, or too low-confidence in the original full-frame pass.

### 2.2 Why this is not about replacing YOLO

The detector is intentionally frozen.

`env/detector.py` wraps Ultralytics YOLO behind a small, stable interface:

- `predict_image(...)` returns standardized `boxes_xyxy`, `scores`, and `classes`
- the RL code never modifies detector weights
- the same detector weights are used for every policy and baseline

That means the comparison is not:

- "PPO detector" versus "YOLO detector"

It is:

- "the same YOLO detector with different sensing policies on top"

The RL policy only decides how many additional looks to buy and where to look. This isolates the question of action selection from the question of detector quality.

This distinction is one of the strongest design choices in the repo. It makes the project much easier to interpret:

- if PPO wins, it wins because of better sensing decisions
- if PPO loses, it loses because its sensing policy was not worth the cost

### 2.3 Why budgeted sensing matters

Every extra action is not free.

In the environment, each non-stop action does three expensive things:

1. render a new crop from the original image
2. resize it to detector input size
3. run the detector again

The project tracks that cost in several ways:

- crop area relative to the full image
- cumulative processed area
- detector calls
- runtime

The environment starts with one full-frame equivalent unit of cost at reset. Any extra crop adds more processed area. The more the agent acts, the more budget it spends.

This is exactly the setting where active perception makes sense. If sensing were free, the obvious strategy would be "keep looking forever." But in realistic systems, especially compute-constrained or onboard systems, extra detector calls, extra pixels processed, and extra runtime all matter. The policy must justify each additional action.

That is why the project is really about a tradeoff:

- improved localization on hard examples
- versus extra sensing cost

## 3. RL background for this project

### 3.1 RL intuition before formal definitions

Reinforcement learning is about learning by interaction.

An agent repeatedly:

1. observes the current situation
2. chooses an action
3. receives a reward
4. moves to a new situation
5. repeats until the episode ends

The agent is not directly told the correct action for every state the way a supervised classifier is told the correct label for every example. Instead, it has to discover which sequences of actions produce better long-term outcomes.

In this project, the "agent" is the crop-control policy. The "environment" is the image, crop renderer, detector, and reward logic wrapped together. The policy is trying to learn when extra sensing is useful.

### 3.2 MDPs from scratch

The standard mathematical language for this setup is the Markov Decision Process, or MDP.

An MDP has five core pieces:

| Term | Beginner-friendly meaning | What it is in this project |
| --- | --- | --- |
| State | The information the agent gets to make its next decision | The crop geometry plus a compact detector summary |
| Action | The choice the agent can make right now | Pan, stay, zoom, or stop |
| Transition | How the world changes after an action | The crop changes, the detector is rerun, and new summary features are produced |
| Reward | The score for what just happened | IoU change minus sensing cost, with some reward variants |
| Horizon | How long the episode can last | At most 5 actions after the initial full-frame pass |

The word "Markov" means that, in the ideal formulation, the current state contains all the information needed for deciding what to do next.

In practice, the project uses a compact engineered observation rather than the full image history. So strictly speaking, the implementation is closer to a compressed observation model than a perfect fully observed MDP. But RL projects often do this. The working assumption is:

the 11-dimensional observation vector is informative enough for the policy to make good decisions.

### 3.3 State, action, reward, transition, horizon in plain language

Here is the same idea in non-jargon language:

- State: "Where is my crop, how much budget do I have left, and what did the detector just say?"
- Action: "Do I stop, pan, or zoom?"
- Transition: "If I do that, what crop do I get next, and what does the detector say there?"
- Reward: "Was that action worth it after accounting for cost?"
- Horizon: "How many chances do I get before the episode ends?"

That is the entire project in one sentence.

### 3.4 PPO intuition first

PPO stands for Proximal Policy Optimization.

At an intuitive level, PPO does the following:

1. Run the current policy for a while and collect episodes.
2. Look at which actions led to better-than-expected outcomes.
3. Increase the probability of those actions.
4. Do not change the policy too aggressively in one update.
5. Repeat.

The last point is the big idea behind PPO. RL can become unstable if we change the policy too much at once. PPO tries to be a "careful optimizer": it nudges the policy toward better behavior while clipping updates so that the new policy does not move too far from the old one in a single step.

For this project, that makes PPO a natural first choice because:

- the action space is discrete
- Stable-Baselines3 provides a ready-made implementation
- the project question is about the environment and reward design, not about benchmarking many RL algorithms
- PPO is a reasonable default baseline for small discrete-control problems

### 3.5 PPO technical details, but only the ones that matter here

The implementation lives in `policies/ppo_train.py`.

The repo uses Stable-Baselines3 PPO with:

- `MlpPolicy`
- `n_steps = 256`
- `batch_size = 64`
- `learning_rate = 3e-4`
- `gamma = 0.99`
- `gae_lambda = 0.95`
- `clip_range = 0.2`
- `ent_coef = 0.01`
- `vf_coef = 0.5`

In PPO, the main optimization idea is to maximize a clipped policy objective. At a high level:

- if an action turned out better than expected, PPO wants to increase its probability
- if it turned out worse than expected, PPO wants to decrease its probability
- but the probability ratio is clipped so the policy update cannot explode

You do not need the exact formula to understand the project, but it helps to know the roles of three concepts:

- policy: maps observations to action probabilities
- value function: estimates expected future return from a state
- advantage: tells PPO whether an action was better or worse than expected

In this repo, PPO is just the learning machinery. The real scientific content is in the environment design and reward shaping.

### 3.6 Why PPO was chosen here instead of comparing many algorithms

There are two honest answers.

First, the project does not need a huge RL algorithm shootout to answer its main question. The question is whether active sensing can help at all in this strong-baseline setting.

Second, the action space is discrete and small, which already fits PPO well. Methods like SAC are more compelling when action spaces are continuous, which is why continuous control is listed as future work in `project_spec.md`.

So PPO is a sensible v1 choice because it is:

- standard
- easy to train with available tooling
- good enough to test the sensing-policy idea

## 4. Project formulation

### 4.1 The dataset and why it is suitable

The dataset loader in `env/dataset.py` expects a YOLO-format directory structure:

- `images/train`, `images/val`, `images/test`
- `labels/train`, `labels/val`, `labels/test`

The saved experiment metadata points to:

- dataset root: `/home/hm25936/datasets_for_yolo/midLighting_rmag_5m_to_100m`

From direct inspection in this environment:

- train split: `8000` images
- validation split: `1000` images
- test split: `1000` images
- every label file in all three splits has exactly one annotation
- at least the inspected images are `1024 x 1024`

That one-object-per-image fact is very important. It explains why the implementation uses:

- best matched IoU
- success rate at IoU >= `0.5`

instead of full detection mAP over many objects per image.

This dataset is a good fit for the project because:

- it is static and fully labeled, which makes reward computation easy
- one image naturally corresponds to one RL episode
- one-object-per-image makes the reward and evaluation signal simple
- the imagery contains hard cases where zooming can plausibly help
- the detector can be treated as fixed while the policy learns around it

### 4.2 Exact MDP mapping

#### State / observation

The actual observation vector is built in `ImageSpaceNBVEnv._build_observation()` inside `env/nbv_env.py`. It has size `11`:

| Index | Feature | Meaning |
| --- | --- | --- |
| 0 | `center_x` | Crop center x in normalized full-image coordinates |
| 1 | `center_y` | Crop center y in normalized full-image coordinates |
| 2 | `scale` | Crop scale relative to the full image |
| 3 | `normalized_remaining_budget` | Fraction of the budget still available |
| 4 | `previous_action_index` | Previous action as an integer, `-1` at reset |
| 5 | `num_pred_boxes` | Number of detector predictions in the current crop |
| 6 | `top_score` | Confidence score of the top prediction |
| 7 | `best_iou` | Best IoU between predicted boxes and the GT box in the current crop |
| 8 | `top_box_center_x_norm` | Top predicted box center x within the crop |
| 9 | `top_box_center_y_norm` | Top predicted box center y within the crop |
| 10 | `top_box_area_norm` | Top predicted box area relative to crop area |

This is a compact detector-summary state, not raw image pixels. That is an intentional engineering choice. It makes PPO training much easier and keeps the policy focused on "is another crop worth it?" rather than on learning visual features from scratch.

#### Action space

The actual action space in code is the tuple `NBV_ACTION_NAMES` in `env/nbv_env.py`:

- `up`
- `down`
- `left`
- `right`
- `stay`
- `zoom_in`
- `zoom_out`
- `stop`

Important note:

The slides in `slides/main.tex` simplify the action description to "stop, zoom in, or zoom out." That is a presentation simplification. The real environment supports 8 actions.

#### Transition

For a non-stop action, `ImageSpaceNBVEnv.step(...)` does this:

1. update the crop state with `apply_discrete_action(...)` from `env/crop_utils.py`
2. render the crop from the original full image using `render_crop(...)`
3. map the ground-truth full-image box into crop coordinates using `map_boxes_to_crop(...)`
4. run the frozen detector on the crop
5. compute new summary features
6. build the next observation

For `stop`, the environment terminates immediately and does not rerun the detector. The tests in `tests/test_nbv_env.py` explicitly check that stop does not recompute detector outputs.

#### Reward

There are three reward modes defined in `env/nbv_env.py`.

1. `current_positive_delta`

`reward = max(0, current_best_iou - previous_best_iou) - lambda_cost * crop_area`

This is the main reward used in the best run.

2. `signed_delta`

`reward = (current_best_iou - previous_best_iou) - lambda_cost * crop_area`

This penalizes regressions in IoU directly.

3. `signed_delta_plus_stop_bonus`

This is the same as `signed_delta`, plus a terminal bonus of `0.05` when the agent stops with IoU >= `0.8`.

Two subtleties matter a lot:

First, `lambda_cost` is the sensing-cost coefficient in the environment reward. This is the lambda discussed in the project results.

Second, `gae_lambda` in `PPOTrainingConfig` is a completely different PPO internal hyperparameter. They are unrelated. When the report says "lambda sweep," it means the environment reward coefficient `lambda_cost`, not PPO's `gae_lambda`.

#### Horizon and episode structure

Episodes are short.

The saved experiments use:

- `max_steps = 5`
- one full-frame detector pass at reset
- then up to 5 additional agent actions

So an episode can involve at most:

- `6` detector calls total
- `1` initial full-frame pass
- `5` action-conditioned follow-up passes

That detail shows up clearly in the low-lambda results where mean detector calls reach `6.0`.

### 4.3 Observation design: why this particular state makes sense

The observation mixes three kinds of information:

1. Geometry

- where the crop currently is
- how large it is

2. Budget

- how much sensing budget remains

3. Detector feedback

- whether the detector currently sees anything useful
- where the current top box is
- how good the current IoU is

This is a practical design for the project because the agent does not need to solve all of vision. It only needs enough information to decide between "stop now" and "look again."

The state effectively answers:

- "Am I already centered enough?"
- "Did the detector lose the target?"
- "Is the current crop too big or too small?"
- "Can I afford another action?"

### 4.4 Why fixed-size detector input makes zooming meaningful

`env/crop_utils.py` always resizes the chosen crop to a fixed `output_size`, which is `256 x 256` in the published runs.

That means:

- full-frame image -> resized to `256 x 256`
- smaller crop -> also resized to `256 x 256`

So zooming into a smaller crop effectively enlarges the object relative to detector input resolution. This is exactly why active perception can help a frozen detector: the detector sees a more focused view without changing its architecture.

Another important implementation detail is that crops are always rendered from the original full-resolution image, not recursively from previous crops. That avoids compounding interpolation artifacts.

### 4.5 Budget and evaluation metrics

The environment tracks:

- `crop_area`
- `cumulative_processed_area`
- `normalized_cumulative_processed_area`
- `detector_calls`

In the current implementation, one full-frame equivalent is treated as unit cost. So:

- full-frame reset alone costs `1.0`
- a smaller crop costs less than `1.0`
- cumulative processed area is the main budget accounting variable

The evaluator in `evaluation/evaluate_policy.py` aggregates:

- mean episode return
- mean final best IoU
- mean final top score
- mean steps
- mean runtime
- mean detector calls
- mean normalized cumulative processed area
- success rate at IoU threshold

For the saved experiments, the success threshold is `0.5`.

### 4.6 A note on the implementation-versus-spec details

The short spec in `README.md` and `project_spec.md` is directionally correct, but the implemented project is more concrete in two ways:

1. The action space is richer in code than in the slides.
2. The implemented evaluation is best-IoU and success@0.5 rather than mAP50.

That is not a bug in the project. It is just what happens when a broad idea becomes a working codebase. The code and saved artifacts are the authoritative source for what was actually run.

## 5. Codebase walkthrough

### 5.1 High-level repository map

The repository is organized around a clean pipeline:

- `env/`: dataset loading, geometry, detector wrapper, and the RL environment
- `evaluation/`: baseline policies and shared evaluation logic
- `policies/`: PPO training wrapper and adapters
- `scripts/`: experiment entry points
- `plots/`: plotting utilities for comparison figures and rollout visuals
- `tests/`: unit and integration-style tests
- `reward_ablation/`, `lambda_sweep_current_positive_delta/`, `ppo_long_run/`, `final_analysis/`: saved experiment outputs
- `slides/`: Beamer deck summarizing the final story

There are also several `tmp_*` directories that hold smoke-test or scratch outputs.

### 5.2 Major source files and what each one does

| Path | Role |
| --- | --- |
| `README.md` | Short project statement and intended formulation |
| `project_spec.md` | Same high-level spec in a compact form |
| `env/dataset.py` | Loads YOLO-format images and annotations, converts normalized `xywh` labels to absolute `xyxy` boxes |
| `env/box_utils.py` | Coordinate conversions, clipping, area computation, pairwise IoU, best IoU match |
| `env/crop_utils.py` | Crop state definition, discrete crop actions, rendering, and GT-box mapping into crop coordinates |
| `env/detector.py` | Frozen detector wrapper around Ultralytics YOLO; standardizes outputs to NumPy arrays |
| `env/nbv_env.py` | Main RL environment: reset, step, render, reward modes, observation construction |
| `evaluation/baselines.py` | Hand-coded baseline policies and a shared `PolicyContext` interface |
| `evaluation/evaluate_policy.py` | Shared evaluation loop for both baselines and PPO policies |
| `policies/ppo_train.py` | Gym wrapper, PPO training config, PPO save/load, PPO-to-evaluator adapter |
| `scripts/train_ppo.py` | CLI for training a PPO model |
| `scripts/eval_baselines.py` | CLI for evaluating baseline policies |
| `scripts/eval_ppo.py` | CLI for evaluating one PPO checkpoint or sweeping many checkpoints |
| `scripts/compare_policies.py` | Experiment orchestrator for baseline comparison, reward ablation, and lambda sweep |
| `scripts/visualize_rollout.py` | Replays one episode and saves step-by-step figures plus JSON summary |
| `scripts/generate_final_analysis.py` | Builds final tables, figures, and qualitative examples from saved outputs |
| `plots/compare_results.py` | Standard comparison plots like IoU-vs-area and success-rate bars |
| `plots/rollout_viz.py` | Full-image overview, per-step crop strips, and rollout metric plots |
| `plots/final_analysis.py` | Publication-style final plots and composite figures |
| `tests/*.py` | Validates geometry, environment behavior, baselines, PPO wrappers, and experiment scripts |

### 5.3 How data flows through the system

The core pipeline from image to PPO update looks like this:

```text
YOLO-format dataset on disk
  -> env/dataset.py loads image + GT box
  -> env/nbv_env.py reset() picks a sample
  -> env/crop_utils.py renders current crop at fixed 256x256
  -> env/crop_utils.py maps GT box into crop coordinates
  -> env/detector.py runs frozen YOLO on the crop
  -> env/box_utils.py computes best IoU against GT
  -> env/nbv_env.py builds 11D observation + reward
  -> policy picks next action
  -> env/nbv_env.py step() repeats the cycle
  -> policies/ppo_train.py hands trajectories to Stable-Baselines3 PPO
  -> PPO updates the action policy
```

That is the project in operational form.

### 5.4 File-by-file explanation of the main runtime path

#### `env/dataset.py`

`YoloDetectionDataset` is a minimal but important foundation:

- normalizes split names (`train`, `valid`, `test`)
- reads images from disk
- reads YOLO labels from text files
- converts normalized `xywh` boxes into absolute pixel `xyxy`
- returns a dictionary with image, boxes, classes, and metadata

Because the dataset is one-object-per-image, the downstream logic stays simple.

#### `env/box_utils.py`

This module does the geometric bookkeeping:

- `xywhn_to_xyxy(...)`
- `xyxy_to_xywhn(...)`
- `clip_boxes_xyxy(...)`
- `box_area_xyxy(...)`
- `pairwise_iou(...)`
- `best_iou_match(...)`

The last function is especially important because the reward and the main evaluation metrics depend on the best IoU between predicted boxes and the GT box.

#### `env/crop_utils.py`

This module defines the image-space action mechanics.

Key pieces:

- `CropState(center_x, center_y, scale)`
- `init_crop_state()` for the full-frame starting state
- `apply_discrete_action(...)` for pan/zoom transitions
- `render_crop(...)` for crop extraction and resize
- `map_boxes_to_crop(...)` for GT transformation into crop-local coordinates

One subtle design choice here is very good: pan step size scales with current crop size. That means movement becomes finer as the agent zooms in.

#### `env/detector.py`

This is the detector abstraction layer.

The rest of the repo never deals directly with Ultralytics result objects. Instead, everything downstream sees:

- `boxes_xyxy`
- `scores`
- `classes`

That is why the RL code stays clean and detector-agnostic.

#### `env/nbv_env.py`

This is the heart of the project.

Key responsibilities:

- define action names and reward modes
- choose an image at reset
- start from the full-frame crop
- evaluate the current crop through the frozen detector
- maintain crop state, step count, processed area, and detector calls
- construct the 11D observation
- compute rewards
- expose `render()` for plotting/debugging

This file is where the MDP becomes executable.

#### `evaluation/baselines.py`

The baseline policies share the same `PolicyContext` as PPO, which is good software design because it makes evaluation truly apples-to-apples.

The baselines are:

- `FullFrameStopPolicy`: immediately stop
- `RandomPolicy`: sample uniformly from the action space
- `GreedyTopBoxPolicy`: follow the top predicted box using simple heuristics

`GreedyTopBoxPolicy` is more interesting than it first appears. It:

- uses current detector output from `render()`
- zooms before panning when still at full frame
- stops if the top box seems large and centered enough
- stops if confidence is too low
- stops if improvement has stagnated

This makes it a meaningful heuristic baseline rather than a toy.

#### `evaluation/evaluate_policy.py`

This module is the shared rollout engine.

It:

- resets the environment
- repeatedly asks the policy for an action
- steps the environment until termination or truncation
- records per-episode metrics
- aggregates means and success rates
- writes `episode_results.csv` and `summary.json`

Because both hand-coded policies and PPO go through this same evaluator, the result tables are consistent.

#### `policies/ppo_train.py`

This file glues the lightweight environment to Stable-Baselines3.

Key pieces:

- `SB3ImageSpaceNBVEnv`: Gymnasium-compatible wrapper
- `PPOTrainingConfig`: explicit training hyperparameters
- `train_ppo(...)`: training entry point
- `load_ppo_policy_adapter(...)`: checkpoint loader
- `PPOPolicyAdapter`: converts a PPO model into the same `act(context)` interface used by baselines

This separation is elegant:

- the base environment does not require Gymnasium
- PPO support is added only when needed
- evaluation code does not care whether a policy is hand-coded or learned

### 5.5 Experiment and analysis scripts

#### `scripts/train_ppo.py`

Thin CLI wrapper around `train_ppo(...)`. It exposes:

- dataset path
- model path
- reward mode
- lambda cost
- PPO hyperparameters
- output directory

#### `scripts/eval_baselines.py`

Runs the three baseline policies on a dataset split and saves per-policy summaries.

#### `scripts/eval_ppo.py`

Evaluates:

- a single PPO checkpoint
- or many checkpoints from a directory

It can also build or reuse a fixed validation subset and select the best checkpoint by:

1. highest mean final best IoU
2. lower processed area as tie-breaker

#### `scripts/compare_policies.py`

This is the main experiment orchestrator. It has three modes:

- `baseline_compare`
- `reward_ablation`
- `lambda_sweep`

It handles:

- fixed validation indices
- training and evaluation reuse
- CSV/JSON summary writing
- automatic plot generation
- "best reward variant" and "best lambda" text reports

#### `scripts/visualize_rollout.py`

This replays one specific dataset index and saves:

- full-image overview
- step strip
- metric plot
- rollout JSON summary

It is the tool used to create the qualitative examples.

#### `scripts/generate_final_analysis.py`

This script is the report packager. It:

- loads baseline comparison, reward ablation, and lambda sweep summaries
- refreshes missing evaluations if needed
- builds the final results table
- generates report-ready plots
- automatically selects a representative success case
- automatically selects a representative low-lambda failure case
- saves `analysis_summary.json`

The automatic selection logic is worth noticing:

- success case = an image where PPO improves over full-frame and uses more than one step
- failure case = an image where low lambda hits max steps and does much worse than best PPO without best PPO being worse than the full-frame baseline

That is a thoughtful design because it prevents cherry-picking arbitrary examples.

### 5.6 Plotting modules

The plotting code is not just decoration. It is part of the scientific communication pipeline.

- `plots/compare_results.py` turns aggregate metrics into quick policy-comparison figures
- `plots/rollout_viz.py` shows how the crop evolves over time and what the detector saw at each step
- `plots/final_analysis.py` turns experiment results into report-quality tradeoff plots and composite rollout figures

This makes the repo easier to study because the saved PNGs are directly traceable to the code that generated them.

### 5.7 Tests

The tests are stronger than many small research repos.

They cover:

- geometry and IoU utilities in `tests/test_box_utils.py`
- crop-state transitions and crop rendering in `tests/test_crop_utils.py`
- environment reset/step/reward behavior in `tests/test_nbv_env.py`
- baseline policy behavior in `tests/test_baselines.py`
- PPO wrapper/training plumbing in `tests/test_ppo_pipeline.py`
- experiment scripts in `tests/test_ppo_scripts.py` and `tests/test_compare_policies.py`

Several tests use fake detectors and fake PPO runtimes, which is a good way to validate experiment plumbing without depending on expensive real inference.

## 6. Experiment design

### 6.1 Baselines and why each one was chosen

The baseline set is well chosen because it spans three useful reference points.

#### Full-frame stop

Implemented by `FullFrameStopPolicy`.

Why it matters:

- it is the "do nothing extra" baseline
- it measures how good frozen YOLO already is
- it defines the minimum sensing cost

This is the most important baseline because the whole project is about whether extra sensing beats this already-strong reference.

#### Random policy

Implemented by `RandomPolicy`.

Why it matters:

- it shows what happens if extra sensing is unguided
- it measures whether action freedom alone helps
- it helps separate "RL learned something" from "just do more crops"

#### Greedy top-box policy

Implemented by `GreedyTopBoxPolicy`.

Why it matters:

- it is a plausible non-learning heuristic
- it uses current detector confidence and box position
- it answers whether a simple hand-coded strategy is already enough

This is especially useful because it is the kind of heuristic a CV practitioner might build before reaching for RL.

### 6.2 Validation setup

The main comparisons use a fixed validation subset of `100` images from the `valid` split.

The fixed indices are saved in:

- `lambda_sweep_current_positive_delta/fixed_validation_indices.json`
- `reward_ablation/fixed_validation_indices.json`
- also embedded in `final_analysis/analysis_summary.json`

Using a fixed subset matters because otherwise:

- random image sampling would add noise
- lambda values would not be compared on the same episodes
- reward variants would not be compared fairly
- checkpoint selection would be unstable

This is good experiment hygiene.

### 6.3 PPO training setup

The published lambda sweep and reward ablation runs use:

- train split: `train`
- eval split: `valid`
- `max_steps = 5`
- `output_size = (256, 256)`
- `conf_threshold = 0.25`
- `total_timesteps = 5000`
- `learning_rate = 3e-4`
- `n_steps = 256`
- `batch_size = 64`
- `gamma = 0.99`
- `gae_lambda = 0.95`
- `clip_range = 0.2`
- `ent_coef = 0.01`
- `vf_coef = 0.5`
- `seed = 42`

These exact values are recorded in files like:

- `lambda_sweep_current_positive_delta/lambdas/lambda_0_1/train/training_request.json`
- `lambda_sweep_current_positive_delta/lambdas/lambda_0_1/train/training_metadata.json`

### 6.4 Checkpoint analysis

The repo includes a longer training run in `ppo_long_run/` and then evaluates checkpoints using `scripts/eval_ppo.py`.

This is important because RL performance is often non-monotonic over training time. The project explicitly checks that instead of assuming the last checkpoint is best.

The saved results show:

| Checkpoint | Mean IoU | Mean steps | Mean area | Success |
| --- | ---: | ---: | ---: | ---: |
| `5000` steps | `0.787` | `1.11` | `1.070` | `0.89` |
| `10000` steps | `0.698` | `1.96` | `1.381` | `0.78` |
| `15000` steps | `0.230` | `5.00` | `2.586` | `0.29` |
| `20000` steps | `0.230` | `5.00` | `2.586` | `0.29` |

This is one of the strongest pieces of evidence in the repo that PPO can drift into worse behavior if you keep training without checkpoint selection.

### 6.5 Reward ablation

The reward ablation in `reward_ablation/` compares:

- `current_positive_delta`
- `signed_delta`
- `signed_delta_plus_stop_bonus`

All three are evaluated on the same fixed validation subset.

The purpose of this ablation is not just "which reward is best?" It is more specific:

- does clipping negative IoU changes help or hurt?
- does directly penalizing regression make the policy more sensible?
- does a stop bonus encourage better stopping behavior?

### 6.6 Lambda sweep

The lambda sweep in `lambda_sweep_current_positive_delta/` holds the reward variant fixed at `current_positive_delta` and varies:

- `0.02`
- `0.05`
- `0.10`
- `0.20`

This is arguably the most informative experiment in the repo because the whole project is about the gain-versus-cost tradeoff.

Low lambda means:

- extra sensing is cheap

High lambda means:

- extra sensing is expensive

So the lambda sweep directly tests whether the policy learns to:

- over-act
- act selectively
- or stop immediately

### 6.7 Qualitative rollout analysis

The qualitative examples in `final_analysis/rollouts/` are not arbitrary screenshots. They are generated systematically by `scripts/generate_final_analysis.py`.

The saved representative cases are:

- success case: dataset index `893`, image `image_08950`
- failure case: dataset index `287`, image `image_02777`

This matters because the visuals are tightly connected to the quantitative results instead of being hand-picked anecdotes.

## 7. Results

### 7.1 Main quantitative comparison

From `final_analysis/final_results_table.csv`:

| Policy | Mean IoU | Success@0.5 | Mean steps | Mean area |
| --- | ---: | ---: | ---: | ---: |
| Full-frame YOLO | `0.781` | `0.88` | `1.00` | `1.000` |
| PPO lambda=0.10 | `0.787` | `0.89` | `1.11` | `1.070` |
| Greedy top-box | `0.687` | `0.77` | `3.94` | `2.914` |
| Random policy | `0.767` | `0.87` | `3.89` | `4.037` |

This table tells a clear story.

Full-frame YOLO is already very hard to beat.

PPO at `lambda=0.10` does beat it, but only slightly, and only with a very small amount of extra sensing. That is exactly the kind of result you would hope for from a good budget-aware controller: not dramatic behavior, just justified extra actions.

The hand-coded greedy policy is a particularly useful failure. It spends almost `3x` the processed area and still performs worse. That suggests detector confidence alone is not a good enough proxy for "another crop will improve final localization."

### 7.2 Reward ablation results

From `reward_ablation/reward_ablation_summary.json`:

| Reward variant | Mean IoU | Success@0.5 | Mean steps | Mean area |
| --- | ---: | ---: | ---: | ---: |
| `current_positive_delta` | `0.787` | `0.89` | `1.11` | `1.070` |
| `signed_delta` | `0.781` | `0.88` | `1.00` | `1.000` |
| `signed_delta_plus_stop_bonus` | `0.781` | `0.88` | `1.00` | `1.000` |

Interpretation:

- `current_positive_delta` is the only reward that produces a policy meaningfully different from immediate stop
- `signed_delta` is so conservative that it collapses back to the full-frame baseline
- adding a stop bonus does not change that behavior in this strong-baseline regime

This makes sense. If the detector is already good, then directly penalizing IoU regressions makes extra actions look risky. The safest policy becomes "stop immediately."

### 7.3 Lambda sweep results

From `lambda_sweep_current_positive_delta/lambda_sweep_summary.json`:

| Lambda cost | Mean IoU | Success@0.5 | Mean steps | Mean area |
| --- | ---: | ---: | ---: | ---: |
| `0.02` | `0.484` | `0.58` | `5.00` | `3.224` |
| `0.05` | `0.484` | `0.58` | `5.00` | `3.224` |
| `0.10` | `0.787` | `0.89` | `1.11` | `1.070` |
| `0.20` | `0.781` | `0.88` | `1.00` | `1.000` |

This is the clearest empirical finding in the project.

#### Low lambda over-acts

At `0.02` and `0.05`, sensing is too cheap. The agent learns that it can keep acting almost all the way to the horizon. That produces:

- too many steps
- too much processed area
- much worse final IoU

#### Medium lambda finds the sweet spot

At `0.10`, the policy becomes selective:

- usually stop immediately
- sometimes take one extra helpful action

That gives the best accuracy-cost balance.

#### High lambda collapses to stop

At `0.20`, the cost of extra sensing dominates. The policy learns that even potentially useful crops are not worth it, so it behaves like the full-frame baseline.

### 7.4 Why PPO at lambda = 0.10 is the best tradeoff

The best lambda is not the one that maximizes activity. It is the one that makes activity rare but worthwhile.

`lambda = 0.10` is best because it sits between two bad regimes:

- below it, the policy over-spends budget
- above it, the policy never spends budget

This is exactly what the slide deck in `slides/main.tex` emphasizes, and the saved numbers fully support it.

The best PPO policy has:

- only `0.11` extra steps on average beyond the immediate-stop baseline
- only `+7%` extra processed area
- a small but real improvement in final IoU and success rate

That is what "cost-sensitive active perception" should look like in a strong-baseline setting.

### 7.5 Success case: one zoom rescues a miss

The success example is dataset index `893`, image `image_08950`.

Saved artifacts:

- `final_analysis/rollouts/success_case/full_frame_stop/rollout_summary.json`
- `final_analysis/rollouts/success_case/ppo_lambda_0p10/rollout_summary.json`
- `final_analysis/rollout_success_case.png`

What happens:

- full-frame YOLO finds nothing: final IoU `0.000`
- PPO takes one `zoom_in`
- after that zoom, final IoU becomes `0.527`
- PPO then stops
- cumulative processed area becomes `1.640`

This is the ideal use case for the policy. The baseline failed, but one extra zoom made the object large enough or clean enough for the detector to recover it.

### 7.6 Failure case: repeated zooming loses the target

The failure example is dataset index `287`, image `image_02777`.

Saved artifacts:

- `final_analysis/rollouts/failure_case/ppo_lambda_0p10/rollout_summary.json`
- `final_analysis/rollouts/failure_case/ppo_lambda_0p02/rollout_summary.json`
- `final_analysis/rollout_failure_case.png`

What happens:

- the full-frame view already has excellent localization: IoU `0.975`
- best PPO (`lambda=0.10`) simply stops and preserves that result
- low-lambda PPO (`lambda=0.02`) alternates `zoom_in -> zoom_out -> zoom_in -> zoom_out -> zoom_in`
- it ends with final IoU `0.000`
- it spends `4.919` processed-area units
- it uses `6` detector calls

This example perfectly illustrates why cost sensitivity matters. Once the detector already has a strong full-frame solution, extra actions can only help if they are extremely selective. Otherwise the policy just throws away a good solution.

### 7.7 Why low lambda can have positive reward but poor final IoU

This is one of the most important technical lessons in the repo.

Look at the reward definition for `current_positive_delta`:

`max(0, delta_iou) - lambda_cost * crop_area`

That means:

- if the agent loses the target, negative `delta_iou` is clipped to `0`
- the agent only pays the crop-area cost
- if it later regains the target, it gets a large positive reward again

In the low-lambda failure case, that creates a loophole:

- `zoom_in` loses the target, but the penalty is small because lambda is small
- `zoom_out` regains the target and produces a large positive IoU jump
- repeating this can produce decent return during training even though the final state is bad

This helps explain the otherwise confusing result that low lambda has:

- positive mean episode return
- but terrible final IoU

So the problem is not just "too much acting." It is also "the reward becomes misaligned with the final metric when cost is too cheap."

### 7.8 Why high lambda collapses to stop

At `lambda = 0.20`, the cost of each extra crop is high enough that the expected value of acting becomes negative on average.

Given that full-frame YOLO already starts at IoU `0.781`, the safest policy is:

- keep the strong initial result
- stop immediately

That is why `lambda = 0.20` matches the full-frame baseline almost exactly.

### 7.9 Checkpoint analysis: why longer training was worse

The checkpoint sweep shows that PPO performance is not monotonic with training time.

That likely means the policy found a good conservative regime early, then drifted toward over-active behavior later. The metric pattern strongly suggests this:

- later checkpoints take more steps
- processed area rises
- IoU collapses

In other words, the later policies did not become "smarter explorers." They became worse at cost-sensitive stopping.

That is why the report should treat `ppo_model_5000_steps.zip` as the real best policy, not `ppo_long_run/ppo_model.zip`.

## 8. Lessons learned

### 8.1 What worked

Several parts of the project worked very well.

- The problem formulation is crisp. A frozen detector plus a budget-aware crop policy is easy to understand and evaluate.
- The environment design is strong. The 11D observation is compact but meaningful.
- The evaluation setup is disciplined. Fixed validation indices make comparisons credible.
- The qualitative analysis is useful. The saved rollout composites explain the numbers visually.
- PPO was sufficient to prove the concept. The project did not need a more exotic RL algorithm to learn the central behavior.

### 8.2 What failed

Several things also failed in instructive ways.

- Low `lambda_cost` values led to pathological over-acting.
- Signed-delta reward variants were too conservative and collapsed to immediate stop.
- Longer PPO training degraded the policy badly.
- The greedy top-box heuristic spent substantial budget without matching the full-frame baseline.

These are not accidental implementation bugs. They are informative failures that reveal what is hard about the problem.

### 8.3 Why the project did not become a dramatic RL win

The main reason is simple:

the baseline was already strong.

When full-frame YOLO already gets:

- IoU around `0.781`
- success around `0.88`

there is limited headroom for improvement. The policy only has room to help on a subset of difficult cases.

There are also structural reasons:

- the action space is still fairly coarse
- the state does not explicitly encode uncertainty
- the reward is only an indirect proxy for final utility
- the dataset is one-object-per-image, so many episodes are already easy

So the project should not be judged by "did RL crush the baseline?" It should be judged by "did RL learn a sensible cost-aware sensing rule?" On that question, the answer is yes.

### 8.4 What this teaches about RL in strong-baseline regimes

This project teaches a general lesson that goes beyond the specific dataset.

When a strong classical or CV baseline already performs well:

- RL gains will often be modest
- the main value of RL may be in conditional decision-making, not raw perception quality
- reward alignment becomes crucial
- checkpoint selection becomes crucial
- "act less, but act when it matters" can be the winning behavior

This is a useful mindset shift. RL does not have to deliver huge average gains to be valuable. Sometimes its role is to build a thin, cautious control layer around an already-good perception system.

## 9. Future improvements

### 9.1 Uncertainty-aware state features

The current state summarizes what the detector predicted, but not how uncertain it is in a rich way.

Useful additions could include:

- confidence margin between top detections
- detector entropy or logit spread
- disagreement across test-time augmentations
- detector calibration features
- a "target lost" indicator based on temporal consistency

This would help the policy distinguish:

- "the detector is confidently right"
- from
- "the detector is barely seeing something and another crop might help"

### 9.2 Richer action space

The current code already supports panning plus zooming, but the results suggest the learned policy mostly needs a better notion of where to zoom and when to stop.

Possible upgrades:

- variable zoom factors
- crop aspect-ratio changes
- detector-box-centered recrops
- actions that directly recentre on the current top detection
- multi-scale proposal actions

The more precisely the agent can reposition the crop, the more likely extra sensing becomes worthwhile.

### 9.3 Alternative reward ideas

The low-lambda failure makes it clear that reward design is the main bottleneck.

Promising reward directions:

- reward based on best IoU achieved so far rather than only current IoU
- explicit penalty for losing a previously visible target
- terminal reward based on final IoU only
- larger stop bonus when stopping after a meaningful improvement
- confidence-weighted rewards only when confidence is calibrated
- constrained formulations that directly optimize IoU under an area budget

A particularly useful variant would be "best-so-far IoU minus cumulative cost," which would remove some of the oscillation loophole seen with `current_positive_delta`.

### 9.4 Continuous control and SAC

Right now the environment uses discrete actions, so PPO is a natural fit.

If future versions move to continuous crop control, then methods like SAC become much more attractive. Continuous control would let the policy choose:

- exact crop center
- exact crop scale
- possibly exact aspect ratio

That could be much more expressive than the current fixed discrete move set.

### 9.5 Harder datasets or weaker initial observations

The current dataset is one-object-per-image and the full-frame detector is already strong. That makes the active-perception opportunity relatively narrow.

Future versions might benefit from:

- smaller or more cluttered targets
- heavier degradations
- more off-center objects
- multiple objects per image
- weaker initial full-frame resolution
- stricter sensing budgets

In harder regimes, the value of adaptive sensing may become much larger.

## 10. How to reproduce the project

### 10.1 Exact paths used by the saved experiments

The saved request metadata shows these paths:

```bash
DATASET_ROOT=/home/hm25936/datasets_for_yolo/midLighting_rmag_5m_to_100m
MODEL_PATH=/home/hm25936/mae/runs/yolov8_baseline/baseline/weights/best.pt
REPO_ROOT=/home/hm25936/RL
```

The published sweeps used:

- train split: `train`
- evaluation split: `valid`
- `max_steps = 5`
- `output_size = 256 256`
- `conf_threshold = 0.25`
- `success_iou_threshold = 0.5`
- seed `42`

### 10.2 Dependencies

From the code, you will need at least:

- Python
- `numpy`
- `Pillow`
- `matplotlib`
- `pytest`
- `ultralytics`
- `stable_baselines3`
- `gymnasium`

The slide build also needs a LaTeX installation. The existing slide logs show `pdflatex`, and the repo contains `main.fdb_latexmk`, so `latexmk -pdf` is a reasonable rebuild command.

### 10.3 Optional smoke tests

These are useful if you want to sanity-check the setup before running longer jobs.

```bash
cd /home/hm25936/RL

python3 scripts/smoke_dataset.py \
  --dataset-root "$DATASET_ROOT" \
  --split valid \
  --num-samples 5

python3 scripts/smoke_crops.py \
  --dataset-root "$DATASET_ROOT" \
  --split valid \
  --index 0 \
  --output-size 256 256

python3 scripts/smoke_detector.py \
  --dataset-root "$DATASET_ROOT" \
  --split valid \
  --index 0 \
  --model-path "$MODEL_PATH" \
  --output-size 256 256

python3 scripts/smoke_env.py \
  --dataset-root "$DATASET_ROOT" \
  --split valid \
  --model-path "$MODEL_PATH" \
  --max-steps 5 \
  --output-size 256 256 \
  --lambda-cost 0.1
```

### 10.4 Train a single PPO run

```bash
cd /home/hm25936/RL

python3 scripts/train_ppo.py \
  --dataset-root "$DATASET_ROOT" \
  --split train \
  --model-path "$MODEL_PATH" \
  --output-dir /home/hm25936/RL/my_ppo_run \
  --max-steps 5 \
  --output-size 256 256 \
  --lambda-cost 0.10 \
  --reward-mode current_positive_delta \
  --conf-threshold 0.25 \
  --total-timesteps 5000 \
  --learning-rate 3e-4 \
  --n-steps 256 \
  --batch-size 64 \
  --gamma 0.99 \
  --gae-lambda 0.95 \
  --clip-range 0.2 \
  --ent-coef 0.01 \
  --vf-coef 0.5 \
  --seed 42 \
  --ppo-device cpu \
  --device cpu \
  --verbose 0
```

### 10.5 Evaluate baseline policies

```bash
cd /home/hm25936/RL

python3 scripts/eval_baselines.py \
  --dataset-root "$DATASET_ROOT" \
  --split valid \
  --model-path "$MODEL_PATH" \
  --num-episodes 100 \
  --max-steps 5 \
  --output-size 256 256 \
  --lambda-cost 0.10 \
  --conf-threshold 0.25 \
  --device cpu \
  --seed 42 \
  --success-iou-threshold 0.5 \
  --output-dir /home/hm25936/RL/baseline_eval
```

If you want strict comparability with the saved report, pass the fixed validation list stored in:

- `lambda_sweep_current_positive_delta/fixed_validation_indices.json`

### 10.6 Evaluate a PPO checkpoint

```bash
cd /home/hm25936/RL

python3 scripts/eval_ppo.py \
  --dataset-root "$DATASET_ROOT" \
  --split valid \
  --model-path "$MODEL_PATH" \
  --ppo-checkpoint /home/hm25936/RL/lambda_sweep_current_positive_delta/lambdas/lambda_0_1/train/ppo_model.zip \
  --output-dir /home/hm25936/RL/my_ppo_eval \
  --num-episodes 100 \
  --fixed-indices-file /home/hm25936/RL/lambda_sweep_current_positive_delta/fixed_validation_indices.json \
  --max-steps 5 \
  --output-size 256 256 \
  --lambda-cost 0.10 \
  --reward-mode current_positive_delta \
  --conf-threshold 0.25 \
  --device cpu \
  --ppo-device cpu \
  --seed 42 \
  --success-iou-threshold 0.5 \
  --policy-name ppo_lambda_0p10
```

### 10.7 Build the policy-comparison summary used by the final report

`generate_final_analysis.py` expects a `comparison_summary.json` produced by `scripts/compare_policies.py --mode baseline_compare`.

```bash
cd /home/hm25936/RL

python3 scripts/compare_policies.py \
  --mode baseline_compare \
  --dataset-root "$DATASET_ROOT" \
  --split valid \
  --model-path "$MODEL_PATH" \
  --ppo-checkpoint /home/hm25936/RL/lambda_sweep_current_positive_delta/lambdas/lambda_0_1/train/ppo_model.zip \
  --output-dir /home/hm25936/RL/tmp_policy_compare \
  --num-episodes 100 \
  --max-steps 5 \
  --output-size 256 256 \
  --lambda-cost 0.10 \
  --reward-mode current_positive_delta \
  --conf-threshold 0.25 \
  --device cpu \
  --ppo-device cpu \
  --seed 42 \
  --success-iou-threshold 0.5 \
  --fixed-indices-file /home/hm25936/RL/lambda_sweep_current_positive_delta/fixed_validation_indices.json
```

This writes:

- `tmp_policy_compare/comparison_summary.json`
- `tmp_policy_compare/policy_comparison.csv`
- the comparison plots

### 10.8 Run the checkpoint analysis

This reproduces the "best checkpoint is not the final checkpoint" result.

```bash
cd /home/hm25936/RL

python3 scripts/eval_ppo.py \
  --dataset-root "$DATASET_ROOT" \
  --split valid \
  --model-path "$MODEL_PATH" \
  --checkpoint-dir /home/hm25936/RL/ppo_long_run/checkpoints \
  --output-dir /home/hm25936/RL/ppo_long_run \
  --num-episodes 100 \
  --fixed-indices-file /home/hm25936/RL/lambda_sweep_current_positive_delta/fixed_validation_indices.json \
  --max-steps 5 \
  --output-size 256 256 \
  --lambda-cost 0.10 \
  --reward-mode current_positive_delta \
  --conf-threshold 0.25 \
  --device cpu \
  --ppo-device cpu \
  --seed 42 \
  --success-iou-threshold 0.5
```

### 10.9 Reproduce the reward ablation

```bash
cd /home/hm25936/RL

python3 scripts/compare_policies.py \
  --mode reward_ablation \
  --dataset-root "$DATASET_ROOT" \
  --train-split train \
  --split valid \
  --model-path "$MODEL_PATH" \
  --output-dir /home/hm25936/RL/reward_ablation \
  --num-episodes 100 \
  --max-steps 5 \
  --output-size 256 256 \
  --lambda-cost 0.10 \
  --conf-threshold 0.25 \
  --total-timesteps 5000 \
  --learning-rate 3e-4 \
  --n-steps 256 \
  --batch-size 64 \
  --gamma 0.99 \
  --gae-lambda 0.95 \
  --clip-range 0.2 \
  --ent-coef 0.01 \
  --vf-coef 0.5 \
  --device cpu \
  --ppo-device cpu \
  --seed 42 \
  --success-iou-threshold 0.5
```

### 10.10 Reproduce the lambda sweep

```bash
cd /home/hm25936/RL

python3 scripts/compare_policies.py \
  --mode lambda_sweep \
  --dataset-root "$DATASET_ROOT" \
  --train-split train \
  --split valid \
  --model-path "$MODEL_PATH" \
  --output-dir /home/hm25936/RL/lambda_sweep_current_positive_delta \
  --lambda-sweep-reward-variant current_positive_delta \
  --lambda-value 0.02 \
  --lambda-value 0.05 \
  --lambda-value 0.10 \
  --lambda-value 0.20 \
  --num-episodes 100 \
  --max-steps 5 \
  --output-size 256 256 \
  --conf-threshold 0.25 \
  --total-timesteps 5000 \
  --learning-rate 3e-4 \
  --n-steps 256 \
  --batch-size 64 \
  --gamma 0.99 \
  --gae-lambda 0.95 \
  --clip-range 0.2 \
  --ent-coef 0.01 \
  --vf-coef 0.5 \
  --device cpu \
  --ppo-device cpu \
  --seed 42 \
  --success-iou-threshold 0.5
```

### 10.11 Regenerate the final report figures and tables

```bash
cd /home/hm25936/RL

python3 scripts/generate_final_analysis.py \
  --output-dir /home/hm25936/RL/final_analysis \
  --dataset-root "$DATASET_ROOT" \
  --split valid \
  --model-path "$MODEL_PATH" \
  --policy-compare-dir /home/hm25936/RL/tmp_policy_compare \
  --lambda-sweep-dir /home/hm25936/RL/lambda_sweep_current_positive_delta \
  --reward-ablation-dir /home/hm25936/RL/reward_ablation \
  --num-episodes 100 \
  --max-steps 5 \
  --output-size 256 256 \
  --conf-threshold 0.25 \
  --success-iou-threshold 0.5 \
  --seed 42
```

This produces:

- `final_analysis/final_results_table.csv`
- `final_analysis/tradeoff_iou_vs_area.png`
- `final_analysis/lambda_tradeoff.png`
- `final_analysis/rollout_success_case.png`
- `final_analysis/rollout_failure_case.png`
- `final_analysis/runtime_cost_comparison.png`
- `final_analysis/analysis_summary.json`

### 10.12 Visualize a specific rollout

```bash
cd /home/hm25936/RL

python3 scripts/visualize_rollout.py \
  --dataset-root "$DATASET_ROOT" \
  --split valid \
  --model-path "$MODEL_PATH" \
  --policy ppo \
  --ppo-checkpoint /home/hm25936/RL/lambda_sweep_current_positive_delta/lambdas/lambda_0_1/train/ppo_model.zip \
  --index 893 \
  --max-steps 5 \
  --output-dir /home/hm25936/RL/my_rollout_viz \
  --seed 42 \
  --output-size 256 256 \
  --lambda-cost 0.10 \
  --reward-mode current_positive_delta \
  --conf-threshold 0.25 \
  --device cpu \
  --ppo-device cpu
```

### 10.13 Regenerate the slides

The deck source is:

- `slides/main.tex`

It includes figures from `../final_analysis/`, so regenerate the final analysis first.

Then rebuild the slides:

```bash
cd /home/hm25936/RL/slides
latexmk -pdf main.tex
```

If `latexmk` is unavailable, a fallback is:

```bash
cd /home/hm25936/RL/slides
pdflatex main.tex
pdflatex main.tex
```

## 11. Glossary

**Active perception**: A setup where the system chooses what visual evidence to acquire next instead of passively accepting a fixed input.

**Action**: A choice the agent can make. Here: pan, stay, zoom, or stop.

**Advantage**: In PPO, a signal for whether an action turned out better or worse than expected.

**Baseline**: A comparison method. Here, full-frame stop, random, and greedy top-box are the main baselines.

**Best IoU**: The highest IoU between any predicted box and the GT box for the current crop.

**Checkpoint**: A saved model during training. This repo shows that the best checkpoint was earlier than the final checkpoint.

**Crop area**: The current crop size as a fraction of full-image area.

**Detector call**: One invocation of the frozen YOLO detector on an image or crop.

**Episode**: One full interaction sequence for a single image, from reset until stop or truncation.

**Final best IoU**: The best IoU at the final state of the episode. This is the main localization metric used in the report.

**Frozen detector**: A detector whose weights are not updated during RL training. In this repo, YOLO is frozen.

**GAE lambda**: PPO's internal trace parameter (`gae_lambda = 0.95`). It is not the same as `lambda_cost`.

**Gymnasium wrapper**: A compatibility layer that makes the custom environment look like a standard RL environment library expects.

**Horizon**: Maximum episode length. Here, at most 5 actions after reset.

**IoU**: Intersection over Union, the overlap ratio between a predicted box and a ground-truth box.

**Lambda cost (`lambda_cost`)**: The coefficient multiplying crop-area cost in the environment reward. This is the main lambda discussed in the experiments.

**MDP**: Markov Decision Process, the standard RL framework with state, action, transition, reward, and horizon.

**NBV**: Next-best-view. In this repo it means image-space crop control, not physical 3D camera motion.

**Observation**: The numeric input the policy receives. Here it is an 11D summary vector.

**PPO**: Proximal Policy Optimization, the RL algorithm used in the project.

**Policy**: A rule mapping observations to actions. PPO learns one; the baselines hand-code others.

**Processed area**: Cumulative image area processed by the detector, measured in full-frame-equivalent units.

**Reward shaping**: Designing intermediate rewards that guide learning, rather than relying only on final success/failure.

**State**: The information the agent uses to decide what to do. In practice this repo uses a compact engineered observation as the state representation.

**Success rate at IoU threshold**: Fraction of episodes whose final IoU is at least the chosen threshold, `0.5` in the saved experiments.

**Top score**: The confidence score of the highest-confidence predicted box in the current crop.

**Transition**: The environment's update after an action. Here it means crop update, crop rendering, detector rerun, and new summary construction.

**Truncation**: Episode ending because the maximum step limit was reached, not because the agent deliberately stopped.

**Value function**: PPO's estimate of expected future return from the current observation.

## Closing perspective

This repository is best understood as a careful study of when sequential sensing helps an already-good detector.

It does not show that RL magically solves object detection.

It does show something more realistic and, in many ways, more useful:

when the detector is fixed and strong, RL can still add value by learning a conservative "buy one more look only when it is worth it" policy.
