# Project Title

Image-space Next-Best-View via RL for Budgeted Object Detection in Synthetic Space Imagery

# Problem Statement

Learn an RL acquisition policy that chooses crop and zoom actions on a static labeled synthetic space image so a frozen detector can achieve better object localization under a fixed sensing budget.

# Motivation

Object detection in space-like imagery is difficult under limited compute and challenging sensor effects. Instead of processing the full frame once, the policy actively selects what region to inspect next so computation is spent on the most informative image content.

# MDP Definition

## State

The state at step `t` includes:

- current crop observation
- detector summary on current crop
- previous action
- normalized remaining budget

The detector summary should be implementation-oriented and compact, for example top detections, confidence statistics, and matched-box summary features derived from the frozen detector output on the current crop.

## Action

The discrete action space for v1 is:

- move crop up
- move crop down
- move crop left
- move crop right
- stay
- zoom in
- zoom out
- stop

## Transition

Apply the selected crop or zoom action to the current image, render the new crop, run the frozen detector on that crop, and construct the next state from the updated observation, detector summary, previous action, and remaining budget.

## Reward

For v1, reward is defined as the positive change in best matched IoU minus a crop-cost penalty:

`r_t = max(0, IoU_best_t - IoU_best_t_minus_1) - lambda_cost * crop_area`

This reward encourages the policy to move toward more informative views while discouraging unnecessarily expensive sensing decisions.

## Horizon

Episodes use a fixed maximum number of steps `T`, with the option for the agent to terminate early via the `stop` action.

# Dataset Description

The dataset consists of static labeled synthetic space imagery with bounding boxes available per image. Each episode operates on one image at a time, and all supervision required for evaluation is assumed to be available from these labels.

# Detector Assumption

The detector is frozen for v1. No detector fine-tuning, adaptation, or retraining is part of the v1 project scope.

# RL Method for v1

The v1 RL method is Proximal Policy Optimization (PPO) with a discrete action space.

# Action Space for v1

v1 includes only crop movement, zoom in, zoom out, stay, and stop. Exposure control, gain control, and any other sensor-parameter actions are out of scope for v1.

# Reward for v1

The step reward for v1 is:

`r_t = max(0, IoU_best_t - IoU_best_t_minus_1) - lambda_cost * crop_area`

Where:

- `IoU_best_t` is the best matched IoU achieved at step `t`
- `lambda_cost` is a tunable sensing-cost coefficient
- `crop_area` is the normalized area processed at the current step

# Episode Termination

An episode ends when either of the following occurs:

- the agent selects the `stop` action
- the maximum episode length is reached

# Primary Evaluation Metrics

The primary evaluation metrics are:

- mAP50 under fixed sensing budget
- average steps per episode
- average pixels processed

# Baselines

The initial baselines are:

- full-frame single-shot detector
- random crop policy
- greedy zoom-into-top-confidence-region policy

# Ablation Plan

The planned v1 ablations are:

- reward shaping
- cost coefficient `lambda_cost`
- action space variants
- degradation severity if synthetic nuisances are added

# Out-of-Scope Items for v1

The following items are explicitly out of scope for v1:

- live camera feed
- 3D camera motion or true next-best-view geometry
- continuous-control SAC
- detector retraining
- exposure control
- gain control
