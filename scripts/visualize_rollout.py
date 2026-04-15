"""Run one NBV rollout and save debugging figures plus a JSON summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.nbv_env import ImageSpaceNBVEnv
from env.nbv_env import (
    DEFAULT_STOP_BONUS,
    DEFAULT_STOP_IOU_THRESHOLD,
    NBV_REWARD_MODES,
    REWARD_MODE_CURRENT_POSITIVE_DELTA,
)
from evaluation.baselines import PolicyContext, build_baseline_policies, reset_policy, select_action
from plots.rollout_viz import RolloutStepRecord, save_rollout_artifacts
from policies.ppo_train import load_ppo_policy_adapter


POLICY_NAMES = (
    "full_frame_stop",
    "random_policy",
    "greedy_top_box_policy",
    "ppo",
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for a one-episode rollout visualization."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, help="Path to the YOLO dataset root.")
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to visualize. Supports train, valid, val, and test.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Detector weights path or model identifier passed to FrozenDetector.",
    )
    parser.add_argument(
        "--policy",
        required=True,
        choices=POLICY_NAMES,
        help="Policy used for the rollout.",
    )
    parser.add_argument(
        "--ppo-checkpoint",
        default=None,
        help="Required when --policy ppo. Path to the PPO checkpoint to replay.",
    )
    parser.add_argument(
        "--index",
        required=True,
        type=int,
        help="Dataset index to replay.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5,
        help="Maximum number of actions before truncation.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where PNG and JSON artifacts are saved.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed used for env reset and the random baseline policy.",
    )
    parser.add_argument(
        "--output-size",
        nargs=2,
        type=int,
        default=(256, 256),
        metavar=("WIDTH", "HEIGHT"),
        help="Rendered crop size for detector inference.",
    )
    parser.add_argument(
        "--lambda-cost",
        type=float,
        default=0.1,
        help="Crop-area cost coefficient used in the reward.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.25,
        help="Confidence threshold passed to FrozenDetector.",
    )
    parser.add_argument(
        "--reward-mode",
        choices=NBV_REWARD_MODES,
        default=REWARD_MODE_CURRENT_POSITIVE_DELTA,
        help="Reward formulation used by ImageSpaceNBVEnv.",
    )
    parser.add_argument(
        "--stop-iou-threshold",
        type=float,
        default=DEFAULT_STOP_IOU_THRESHOLD,
        help="IoU threshold required before the stop bonus is awarded.",
    )
    parser.add_argument(
        "--stop-bonus",
        type=float,
        default=DEFAULT_STOP_BONUS,
        help="Terminal reward bonus used by the stop-bonus reward variant.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional inference device such as cpu, cuda, or cuda:0.",
    )
    parser.add_argument(
        "--ppo-device",
        default="auto",
        help="Device passed when loading a PPO checkpoint, for example auto or cuda.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic PPO sampling instead of deterministic actions.",
    )
    args = parser.parse_args()
    if args.policy == "ppo" and not args.ppo_checkpoint:
        parser.error("--ppo-checkpoint is required when --policy ppo.")
    if args.policy != "ppo" and args.ppo_checkpoint:
        parser.error("--ppo-checkpoint can only be used together with --policy ppo.")
    return args


def main() -> int:
    """Run a one-episode rollout and save the requested visual outputs."""

    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    env = ImageSpaceNBVEnv(
        dataset_root=args.dataset_root,
        split=args.split,
        model_path=args.model_path,
        max_steps=int(args.max_steps),
        output_size=(int(args.output_size[0]), int(args.output_size[1])),
        lambda_cost=float(args.lambda_cost),
        conf_threshold=float(args.conf_threshold),
        reward_mode=str(args.reward_mode),
        stop_iou_threshold=float(args.stop_iou_threshold),
        stop_bonus=float(args.stop_bonus),
        device=args.device,
        seed=int(args.seed),
    )

    try:
        dataset_index = _validate_dataset_index(env=env, index=int(args.index))
        sample = env.dataset[dataset_index]
        policy = _build_policy(
            name=args.policy,
            seed=int(args.seed),
            ppo_checkpoint=args.ppo_checkpoint,
            deterministic=not bool(args.stochastic),
            ppo_device=str(args.ppo_device),
        )
        policy_name = getattr(policy, "name", args.policy)
        rollout = _run_single_rollout(
            env=env,
            policy=policy,
            dataset_index=dataset_index,
            seed=int(args.seed),
        )

        artifact_paths = save_rollout_artifacts(
            full_image=sample["image"],
            gt_boxes_xyxy_full=sample["boxes_xyxy"],
            steps=rollout["steps"],
            output_dir=output_dir,
        )
        summary_path = output_dir / "rollout_summary.json"
        summary_payload = _build_summary_payload(
            args=args,
            sample=sample,
            rollout=rollout,
            artifact_paths=artifact_paths,
            summary_path=summary_path,
            policy_name=policy_name,
        )
        _write_json(summary_path, summary_payload)
    finally:
        env.close()

    print("Rollout visualization")
    print(f"Dataset root: {Path(args.dataset_root).expanduser().resolve()}")
    print(f"Split: {args.split}")
    print(f"Policy: {policy_name}")
    print(f"Reward mode: {args.reward_mode}")
    if args.policy == "ppo":
        print(f"PPO checkpoint: {Path(args.ppo_checkpoint).expanduser().resolve()}")
    print(f"Dataset index: {args.index}")
    print(f"Image id: {summary_payload['image_id']}")
    print(
        "Initial state: "
        f"step={summary_payload['initial_state']['step_index']} "
        f"action={summary_payload['initial_state']['action']} "
        f"best_iou={summary_payload['initial_state']['best_iou']:.4f} "
        f"top_score={summary_payload['initial_state']['top_score']:.4f} "
        f"crop_area={summary_payload['initial_state']['crop_area']:.4f} "
        f"cumulative_area={summary_payload['initial_state']['cumulative_processed_area']:.4f}"
    )
    for step in summary_payload["steps"]:
        print(
            f"Step {step['step_index']}: "
            f"action={step['action']} "
            f"reward={step['reward']:.4f} "
            f"best_iou={step['best_iou']:.4f} "
            f"top_score={step['top_score']:.4f} "
            f"crop_area={step['crop_area']:.4f} "
            f"cumulative_area={step['cumulative_processed_area']:.4f} "
            f"terminated={step['terminated']} "
            f"truncated={step['truncated']}"
        )

    print(f"Saved full_image_overview.png: {artifact_paths['full_image_overview']}")
    print(f"Saved step_strip.png: {artifact_paths['step_strip']}")
    print(f"Saved metrics_plot.png: {artifact_paths['metrics_plot']}")
    print(f"Saved rollout_summary.json: {summary_path}")
    return 0


def _run_single_rollout(
    *,
    env: ImageSpaceNBVEnv,
    policy: Any,
    dataset_index: int,
    seed: int,
) -> dict[str, Any]:
    """Collect initial state plus per-step rollout records for one episode."""

    reset_policy(policy)
    observation, info = env.reset(seed=seed, options={"index": dataset_index})
    render_dict = env.render()

    initial_state = {
        "step_index": int(info["step_index"]),
        "action": str(info["action_name"]),
        "reward": float(info["reward"]),
        "best_iou": float(info["best_iou"]),
        "top_score": float(info["top_score"]),
        "crop_area": float(info["crop_area"]),
        "cumulative_processed_area": float(info["cumulative_processed_area"]),
        "normalized_cumulative_processed_area": float(
            info["normalized_cumulative_processed_area"]
        ),
        "terminated": bool(info["terminated"]),
        "truncated": bool(info["truncated"]),
        "crop_xyxy_full": [int(value) for value in info["crop_xyxy_full"]],
    }

    steps: list[RolloutStepRecord] = []
    action_names = tuple(getattr(env, "ACTION_NAMES", ()))

    while True:
        context = PolicyContext(
            observation=np.asarray(observation, dtype=np.float32),
            info=dict(info),
            render=render_dict,
            action_names=action_names,
            episode_index=0,
            step_index=int(info["step_index"]),
        )
        action = select_action(policy, context)
        observation, _, terminated, truncated, info = env.step(action)
        render_dict = env.render()
        steps.append(RolloutStepRecord.from_render_info(render=render_dict, info=info))

        if terminated or truncated:
            break

    return {
        "initial_state": initial_state,
        "steps": steps,
    }


def _build_policy(
    *,
    name: str,
    seed: int,
    ppo_checkpoint: str | None = None,
    deterministic: bool = True,
    ppo_device: str = "auto",
) -> Any:
    """Resolve either a baseline policy or a PPO checkpoint adapter."""

    if name == "ppo":
        if ppo_checkpoint is None:
            raise ValueError("ppo_checkpoint is required when name='ppo'.")
        resolved_checkpoint = _resolve_checkpoint_path(ppo_checkpoint)
        return load_ppo_policy_adapter(
            resolved_checkpoint,
            deterministic=bool(deterministic),
            device=str(ppo_device),
            policy_name=resolved_checkpoint.stem,
        )

    policies = build_baseline_policies(seed=seed)
    if name not in policies:
        raise KeyError(f"Unknown policy {name!r}. Expected one of {sorted(policies)}.")
    return policies[name]


def _resolve_checkpoint_path(raw_path: str | Path) -> Path:
    candidate = Path(raw_path).expanduser()
    candidates = [candidate]
    if candidate.suffix != ".zip":
        candidates.append(candidate.with_suffix(".zip"))

    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"PPO checkpoint does not exist: {candidate.resolve()}")


def _validate_dataset_index(*, env: ImageSpaceNBVEnv, index: int) -> int:
    """Ensure the requested dataset index is valid for the selected split."""

    if index < 0 or index >= len(env.dataset):
        raise IndexError(
            f"Dataset index {index} is out of range for split length {len(env.dataset)}."
        )
    return index


def _build_summary_payload(
    *,
    args: argparse.Namespace,
    sample: dict[str, Any],
    rollout: dict[str, Any],
    artifact_paths: dict[str, Path],
    summary_path: Path,
    policy_name: str,
) -> dict[str, Any]:
    """Create the structured JSON payload saved alongside the figures."""

    steps = [step.to_summary_dict() for step in rollout["steps"]]
    final_step = steps[-1] if steps else None
    return {
        "dataset_root": str(Path(args.dataset_root).expanduser().resolve()),
        "split": str(sample["split"]),
        "dataset_index": int(args.index),
        "image_id": str(sample["image_id"]),
        "image_path": str(sample["image_path"]),
        "policy_name": policy_name,
        "requested_policy": args.policy,
        "ppo_checkpoint": (
            str(Path(args.ppo_checkpoint).expanduser().resolve())
            if args.ppo_checkpoint is not None
            else None
        ),
        "deterministic": not bool(args.stochastic),
        "model_path": str(args.model_path),
        "max_steps": int(args.max_steps),
        "reward_mode": str(args.reward_mode),
        "stop_iou_threshold": float(args.stop_iou_threshold),
        "stop_bonus": float(args.stop_bonus),
        "seed": int(args.seed),
        "initial_state": dict(rollout["initial_state"]),
        "steps": steps,
        "num_steps": len(steps),
        "final_step": final_step,
        "saved_files": {
            "full_image_overview": str(artifact_paths["full_image_overview"]),
            "step_strip": str(artifact_paths["step_strip"]),
            "metrics_plot": str(artifact_paths["metrics_plot"]),
            "rollout_summary": str(summary_path.resolve()),
        },
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a nicely formatted JSON payload to disk."""

    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
