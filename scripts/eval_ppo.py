"""Evaluate one or many PPO checkpoints with the shared NBV rollout evaluator."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.dataset import YoloDetectionDataset
from env.nbv_env import (
    DEFAULT_STOP_BONUS,
    DEFAULT_STOP_IOU_THRESHOLD,
    NBV_REWARD_MODES,
    REWARD_MODE_CURRENT_POSITIVE_DELTA,
)
from policies.ppo_train import evaluate_ppo_checkpoint


CHECKPOINT_SUMMARY_FIELDNAMES = [
    "checkpoint_name",
    "checkpoint_path",
    "checkpoint_step",
    "mean_episode_return",
    "mean_final_best_iou",
    "mean_steps",
    "mean_normalized_cumulative_processed_area",
    "success_rate_at_iou_threshold",
]
CHECKPOINT_STEP_PATTERN = re.compile(r"_(\d+)_steps$")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for PPO evaluation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, help="Path to the YOLO dataset root.")
    parser.add_argument(
        "--split",
        default="valid",
        help="Dataset split to evaluate. Supports train, valid, val, and test.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Detector weights path or model identifier passed to FrozenDetector.",
    )
    parser.add_argument(
        "--ppo-checkpoint",
        action="append",
        default=None,
        help=(
            "Path to a trained PPO checkpoint saved by train_ppo.py. "
            "Repeat to evaluate multiple explicit checkpoints."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help=(
            "Optional directory of periodic checkpoints. Matching files are evaluated in "
            "addition to any --ppo-checkpoint paths. If ../ppo_model.zip exists beside "
            "this directory, it is included automatically."
        ),
    )
    parser.add_argument(
        "--checkpoint-glob",
        default="ppo_model_*_steps.zip",
        help="Glob used when collecting checkpoints from --checkpoint-dir.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help=(
            "Directory where evaluation outputs are saved. Single-checkpoint mode writes "
            "episode_results.csv and summary.json directly here. Multi-checkpoint mode "
            "also writes checkpoint_eval_summary.csv, checkpoint_metric_plot.png, "
            "best_checkpoint.txt, and per-checkpoint subdirectories."
        ),
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=20,
        help="Number of evaluation episodes to run.",
    )
    parser.add_argument(
        "--fixed-indices",
        nargs="*",
        type=int,
        default=None,
        help="Optional dataset indices to replay in a fixed order.",
    )
    parser.add_argument(
        "--fixed-indices-file",
        default=None,
        help=(
            "Optional JSON file containing a fixed validation index list. Accepts either "
            "a raw JSON list or an object with an 'indices' or 'fixed_indices' field."
        ),
    )
    parser.add_argument(
        "--save-fixed-indices-path",
        default=None,
        help=(
            "Optional JSON output path for the fixed validation index list that was used. "
            "If omitted, multi-checkpoint runs save fixed_validation_indices.json under "
            "the output directory."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5,
        help="Maximum number of actions before truncation.",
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
        help="Reward formulation used by ImageSpaceNBVEnv during evaluation.",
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
        help="Optional detector inference device such as cpu, cuda, or cuda:0.",
    )
    parser.add_argument(
        "--ppo-device",
        default="auto",
        help="Device passed when loading PPO checkpoints, for example auto or cuda.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--success-iou-threshold", type=float, default=0.5)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic PPO sampling instead of deterministic actions.",
    )
    parser.add_argument(
        "--policy-name",
        default="ppo_policy",
        help="Policy name saved into summary.json for single-checkpoint evaluation.",
    )
    args = parser.parse_args()
    if not args.ppo_checkpoint and args.checkpoint_dir is None:
        parser.error("Provide at least one --ppo-checkpoint or a --checkpoint-dir.")
    return args


def main() -> int:
    """Evaluate PPO checkpoints and print aggregate metrics."""

    args = parse_args()
    env_kwargs = {
        "dataset_root": args.dataset_root,
        "split": args.split,
        "model_path": args.model_path,
        "max_steps": int(args.max_steps),
        "output_size": (int(args.output_size[0]), int(args.output_size[1])),
        "lambda_cost": float(args.lambda_cost),
        "conf_threshold": float(args.conf_threshold),
        "reward_mode": str(args.reward_mode),
        "stop_iou_threshold": float(args.stop_iou_threshold),
        "stop_bonus": float(args.stop_bonus),
        "device": args.device,
        "seed": int(args.seed),
    }
    checkpoint_paths = _resolve_checkpoint_paths(args)
    multi_checkpoint_mode = args.checkpoint_dir is not None or len(checkpoint_paths) > 1

    if multi_checkpoint_mode:
        return _run_checkpoint_sweep(
            args=args,
            env_kwargs=env_kwargs,
            checkpoint_paths=checkpoint_paths,
        )

    checkpoint_path = checkpoint_paths[0]
    output_dir = Path(args.output_dir).expanduser().resolve()
    fixed_indices = _resolve_fixed_indices(
        args=args,
        num_episodes=int(args.num_episodes),
        auto_generate=bool(args.save_fixed_indices_path),
    )
    fixed_indices_path = _resolve_fixed_indices_output_path(
        args=args,
        output_dir=output_dir,
        multi_checkpoint_mode=False,
    )
    if fixed_indices is not None and fixed_indices_path is not None:
        _write_fixed_indices_payload(
            output_path=fixed_indices_path,
            dataset_root=args.dataset_root,
            split=args.split,
            seed=int(args.seed),
            num_episodes=int(args.num_episodes),
            fixed_indices=fixed_indices,
        )

    result = evaluate_ppo_checkpoint(
        env_kwargs=env_kwargs,
        checkpoint_path=checkpoint_path,
        num_episodes=int(args.num_episodes),
        fixed_indices=fixed_indices,
        seed=int(args.seed),
        success_iou_threshold=float(args.success_iou_threshold),
        output_dir=output_dir,
        deterministic=not bool(args.stochastic),
        policy_name=str(args.policy_name),
        device=str(args.ppo_device),
    )

    summary = result.summary
    print("PPO evaluation")
    print(f"Dataset root: {Path(args.dataset_root).expanduser().resolve()}")
    print(f"Split: {YoloDetectionDataset.normalize_split(args.split)}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Reward mode: {args.reward_mode}")
    print(
        f"mean_return={summary['mean_episode_return']:.4f} "
        f"mean_best_iou={summary['mean_final_best_iou']:.4f} "
        f"success@{summary['success_iou_threshold']:.2f}="
        f"{summary['success_rate_at_iou_threshold']:.3f} "
        f"mean_steps={summary['mean_steps']:.2f} "
        f"mean_norm_area={summary['mean_normalized_cumulative_processed_area']:.4f}"
    )
    if fixed_indices is not None:
        print(f"Fixed validation indices: {len(fixed_indices)} episodes")
    if fixed_indices_path is not None and fixed_indices_path.exists():
        print(f"Fixed index list: {fixed_indices_path}")
    if result.episode_results_path is not None:
        print(f"Episode results: {result.episode_results_path}")
    if result.summary_path is not None:
        print(f"Summary: {result.summary_path}")
    return 0


def _run_checkpoint_sweep(
    *,
    args: argparse.Namespace,
    env_kwargs: dict[str, Any],
    checkpoint_paths: list[Path],
) -> int:
    """Evaluate multiple checkpoints on one shared fixed validation subset."""

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fixed_indices = _resolve_fixed_indices(
        args=args,
        num_episodes=int(args.num_episodes),
        auto_generate=True,
    )
    fixed_indices_path = _resolve_fixed_indices_output_path(
        args=args,
        output_dir=output_dir,
        multi_checkpoint_mode=True,
    )
    if fixed_indices_path is not None:
        _write_fixed_indices_payload(
            output_path=fixed_indices_path,
            dataset_root=args.dataset_root,
            split=args.split,
            seed=int(args.seed),
            num_episodes=int(args.num_episodes),
            fixed_indices=fixed_indices,
        )

    print("PPO checkpoint sweep")
    print(f"Dataset root: {Path(args.dataset_root).expanduser().resolve()}")
    print(f"Split: {YoloDetectionDataset.normalize_split(args.split)}")
    print(f"Model path: {Path(args.model_path).expanduser().resolve()}")
    print(f"Output dir: {output_dir}")
    print(f"Reward mode: {args.reward_mode}")
    print(f"Num episodes: {int(args.num_episodes)}")
    print(f"Fixed validation indices: {len(fixed_indices)} episodes")
    print(f"Checkpoint count: {len(checkpoint_paths)}")
    if fixed_indices_path is not None:
        print(f"Fixed index list: {fixed_indices_path}")

    rows: list[dict[str, Any]] = []
    for checkpoint_path in checkpoint_paths:
        row = _ensure_checkpoint_evaluation(
            checkpoint_path=checkpoint_path,
            args=args,
            env_kwargs=env_kwargs,
            fixed_indices=fixed_indices,
            output_dir=output_dir,
        )
        rows.append(row)
        print(
            f"{row['checkpoint_name']}: "
            f"step={int(row['checkpoint_step']) if row['checkpoint_step'] is not None else 'unknown'} "
            f"mean_best_iou={float(row['mean_final_best_iou']):.4f} "
            f"success={float(row['success_rate_at_iou_threshold']):.3f} "
            f"mean_steps={float(row['mean_steps']):.2f} "
            f"mean_norm_area={float(row['mean_normalized_cumulative_processed_area']):.4f}"
        )

    rows.sort(key=_checkpoint_row_sort_key)
    csv_path = _write_checkpoint_summary_csv(rows=rows, output_dir=output_dir)
    plot_path = _save_checkpoint_metric_plot(
        rows=rows,
        output_path=output_dir / "checkpoint_metric_plot.png",
    )
    best_row = _select_best_checkpoint(rows)
    best_checkpoint_path = _write_best_checkpoint(
        best_row=best_row,
        output_path=output_dir / "best_checkpoint.txt",
    )
    summary_path = _write_checkpoint_sweep_summary(
        args=args,
        rows=rows,
        fixed_indices=fixed_indices,
        output_dir=output_dir,
        csv_path=csv_path,
        plot_path=plot_path,
        best_checkpoint_path=best_checkpoint_path,
    )

    print("Best checkpoint")
    print(
        f"  {best_row['checkpoint_name']} "
        f"(step={int(best_row['checkpoint_step']) if best_row['checkpoint_step'] is not None else 'unknown'}, "
        f"mean_best_iou={float(best_row['mean_final_best_iou']):.4f}, "
        f"mean_norm_area={float(best_row['mean_normalized_cumulative_processed_area']):.4f})"
    )
    print(f"Saved table: {csv_path}")
    print(f"Saved plot: {plot_path}")
    print(f"Saved best checkpoint: {best_checkpoint_path}")
    print(f"Saved summary: {summary_path}")
    return 0


def _resolve_fixed_indices(
    *,
    args: argparse.Namespace,
    num_episodes: int,
    auto_generate: bool,
) -> list[int] | None:
    if args.fixed_indices is not None:
        return _normalize_fixed_indices(args.fixed_indices, num_episodes=num_episodes)
    if args.fixed_indices_file is not None:
        return _load_fixed_indices_file(
            path=Path(args.fixed_indices_file).expanduser().resolve(),
            num_episodes=num_episodes,
        )
    if auto_generate:
        return _build_fixed_indices(
            dataset_root=args.dataset_root,
            split=args.split,
            num_episodes=num_episodes,
            seed=int(args.seed),
        )
    return None


def _normalize_fixed_indices(
    indices: list[int] | tuple[int, ...],
    *,
    num_episodes: int,
) -> list[int]:
    normalized = [int(index) for index in indices]
    if len(normalized) < int(num_episodes):
        raise ValueError("fixed_indices must provide at least one index per requested episode.")
    return normalized[: int(num_episodes)]


def _load_fixed_indices_file(*, path: Path, num_episodes: int) -> list[int]:
    payload = _read_json(path)
    if isinstance(payload, list):
        raw_indices = payload
    elif isinstance(payload, dict):
        if "indices" in payload:
            raw_indices = payload["indices"]
        elif "fixed_indices" in payload:
            raw_indices = payload["fixed_indices"]
        else:
            raise ValueError(
                f"Fixed index file {path} must contain either 'indices' or 'fixed_indices'."
            )
    else:
        raise ValueError(f"Unsupported fixed index payload in {path}: {type(payload)!r}")
    return _normalize_fixed_indices(list(raw_indices), num_episodes=num_episodes)


def _build_fixed_indices(
    *,
    dataset_root: str | Path,
    split: str,
    num_episodes: int,
    seed: int,
) -> list[int]:
    if int(num_episodes) < 1:
        raise ValueError("num_episodes must be positive.")

    dataset = YoloDetectionDataset(dataset_root=dataset_root, split=split, load_images=False)
    dataset_length = len(dataset)
    if dataset_length == 0:
        raise RuntimeError("Evaluation requires a non-empty dataset split.")

    rng = np.random.default_rng(int(seed))
    if int(num_episodes) <= dataset_length:
        indices = rng.choice(dataset_length, size=int(num_episodes), replace=False)
    else:
        indices = rng.integers(dataset_length, size=int(num_episodes))
    return [int(index) for index in np.asarray(indices, dtype=np.int64).reshape(-1)]


def _resolve_fixed_indices_output_path(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    multi_checkpoint_mode: bool,
) -> Path | None:
    if args.save_fixed_indices_path is not None:
        return Path(args.save_fixed_indices_path).expanduser().resolve()
    if multi_checkpoint_mode:
        return output_dir / "fixed_validation_indices.json"
    return None


def _write_fixed_indices_payload(
    *,
    output_path: Path,
    dataset_root: str | Path,
    split: str,
    seed: int,
    num_episodes: int,
    fixed_indices: list[int],
) -> None:
    payload = {
        "dataset_root": str(Path(dataset_root).expanduser().resolve()),
        "split": YoloDetectionDataset.normalize_split(split),
        "seed": int(seed),
        "num_episodes": int(num_episodes),
        "indices": [int(index) for index in fixed_indices],
    }
    _write_json(output_path, payload)


def _resolve_checkpoint_paths(args: argparse.Namespace) -> list[Path]:
    resolved_paths: list[Path] = []

    for raw_path in args.ppo_checkpoint or ():
        resolved_paths.append(_resolve_checkpoint_path(raw_path))

    if args.checkpoint_dir is not None:
        checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")

        checkpoint_glob_matches = sorted(
            path.resolve()
            for path in checkpoint_dir.glob(args.checkpoint_glob)
            if path.is_file()
        )
        resolved_paths.extend(checkpoint_glob_matches)

        final_checkpoint = checkpoint_dir.parent / "ppo_model.zip"
        if final_checkpoint.is_file():
            resolved_paths.append(final_checkpoint.resolve())

    deduped_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for path in resolved_paths:
        if path in seen_paths:
            continue
        seen_paths.add(path)
        deduped_paths.append(path)

    deduped_paths.sort(key=_checkpoint_path_sort_key)
    return deduped_paths


def _resolve_checkpoint_path(raw_path: str | Path) -> Path:
    candidate = Path(raw_path).expanduser()
    candidates = [candidate]
    if candidate.suffix != ".zip":
        candidates.append(candidate.with_suffix(".zip"))

    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"PPO checkpoint does not exist: {candidate.resolve()}")


def _checkpoint_path_sort_key(path: Path) -> tuple[int, int, str]:
    step = _infer_checkpoint_step(path)
    is_final_model = 1 if path.stem == "ppo_model" else 0
    step_key = int(step) if step is not None else sys.maxsize
    return (step_key, is_final_model, path.name)


def _infer_checkpoint_step(checkpoint_path: str | Path) -> int | None:
    resolved_path = Path(checkpoint_path).expanduser().resolve()
    match = CHECKPOINT_STEP_PATTERN.search(resolved_path.stem)
    if match is not None:
        return int(match.group(1))

    if resolved_path.stem == "ppo_model":
        return _load_total_timesteps_from_metadata(resolved_path)
    return None


def _load_total_timesteps_from_metadata(checkpoint_path: Path) -> int | None:
    candidate_paths = [
        checkpoint_path.parent / "training_metadata.json",
        checkpoint_path.parent.parent / "training_metadata.json",
    ]
    for candidate_path in candidate_paths:
        if not candidate_path.is_file():
            continue
        try:
            payload = _read_json(candidate_path)
        except (OSError, json.JSONDecodeError):
            continue

        training_config = payload.get("training_config", {})
        total_timesteps = training_config.get("total_timesteps")
        if total_timesteps is not None:
            return int(total_timesteps)
    return None


def _ensure_checkpoint_evaluation(
    *,
    checkpoint_path: Path,
    args: argparse.Namespace,
    env_kwargs: dict[str, Any],
    fixed_indices: list[int],
    output_dir: Path,
) -> dict[str, Any]:
    checkpoint_name = checkpoint_path.stem
    checkpoint_step = _infer_checkpoint_step(checkpoint_path)
    checkpoint_output_dir = output_dir / "evaluations" / checkpoint_name
    checkpoint_output_dir.mkdir(parents=True, exist_ok=True)

    request_payload = _checkpoint_request_payload(
        checkpoint_name=checkpoint_name,
        checkpoint_path=checkpoint_path,
        checkpoint_step=checkpoint_step,
        args=args,
        env_kwargs=env_kwargs,
        fixed_indices=fixed_indices,
        checkpoint_output_dir=checkpoint_output_dir,
    )
    request_path = checkpoint_output_dir / "evaluation_request.json"
    summary_path = checkpoint_output_dir / "summary.json"
    episode_results_path = checkpoint_output_dir / "episode_results.csv"

    if _can_reuse_evaluation(
        request_path=request_path,
        summary_path=summary_path,
        episode_results_path=episode_results_path,
        expected_request=request_payload,
    ):
        print(f"Reusing cached evaluation for {checkpoint_name}: {summary_path}")
    else:
        print(f"Running evaluation for {checkpoint_name}...")
        evaluate_ppo_checkpoint(
            env_kwargs=env_kwargs,
            checkpoint_path=checkpoint_path,
            num_episodes=int(args.num_episodes),
            fixed_indices=fixed_indices,
            seed=int(args.seed),
            success_iou_threshold=float(args.success_iou_threshold),
            output_dir=checkpoint_output_dir,
            deterministic=not bool(args.stochastic),
            policy_name=checkpoint_name,
            device=str(args.ppo_device),
        )
        _write_json(request_path, request_payload)

    summary = _read_json(summary_path)
    return {
        "checkpoint_name": checkpoint_name,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "mean_episode_return": float(summary["mean_episode_return"]),
        "mean_final_best_iou": float(summary["mean_final_best_iou"]),
        "mean_steps": float(summary["mean_steps"]),
        "mean_normalized_cumulative_processed_area": float(
            summary["mean_normalized_cumulative_processed_area"]
        ),
        "success_rate_at_iou_threshold": float(summary["success_rate_at_iou_threshold"]),
    }


def _checkpoint_request_payload(
    *,
    checkpoint_name: str,
    checkpoint_path: Path,
    checkpoint_step: int | None,
    args: argparse.Namespace,
    env_kwargs: dict[str, Any],
    fixed_indices: list[int],
    checkpoint_output_dir: Path,
) -> dict[str, Any]:
    normalized_split = YoloDetectionDataset.normalize_split(args.split)
    return {
        "checkpoint_name": checkpoint_name,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "dataset_root": str(Path(args.dataset_root).expanduser().resolve()),
        "split": normalized_split,
        "model_path": str(Path(args.model_path).expanduser().resolve()),
        "num_episodes": int(args.num_episodes),
        "max_steps": int(args.max_steps),
        "seed": int(args.seed),
        "success_iou_threshold": float(args.success_iou_threshold),
        "deterministic": not bool(args.stochastic),
        "ppo_device": str(args.ppo_device),
        "env_kwargs": {
            "dataset_root": str(Path(str(env_kwargs["dataset_root"])).expanduser().resolve()),
            "split": normalized_split,
            "model_path": str(Path(str(env_kwargs["model_path"])).expanduser().resolve()),
            "max_steps": int(env_kwargs["max_steps"]),
            "output_size": [int(value) for value in tuple(env_kwargs["output_size"])],
            "lambda_cost": float(env_kwargs["lambda_cost"]),
            "conf_threshold": float(env_kwargs["conf_threshold"]),
            "reward_mode": str(env_kwargs["reward_mode"]),
            "stop_iou_threshold": float(env_kwargs["stop_iou_threshold"]),
            "stop_bonus": float(env_kwargs["stop_bonus"]),
            "device": env_kwargs["device"],
            "seed": int(env_kwargs["seed"]),
        },
        "fixed_indices": [int(index) for index in fixed_indices],
        "checkpoint_output_dir": str(checkpoint_output_dir),
    }


def _can_reuse_evaluation(
    *,
    request_path: Path,
    summary_path: Path,
    episode_results_path: Path,
    expected_request: dict[str, Any],
) -> bool:
    if not request_path.exists() or not summary_path.exists() or not episode_results_path.exists():
        return False

    try:
        request_payload = _read_json(request_path)
        summary_payload = _read_json(summary_path)
    except (OSError, json.JSONDecodeError):
        return False

    if request_payload != expected_request:
        return False
    return str(summary_payload.get("policy_name", "")) == str(expected_request["checkpoint_name"])


def _checkpoint_row_sort_key(row: dict[str, Any]) -> tuple[int, int, str]:
    step = row["checkpoint_step"]
    step_key = int(step) if step is not None else sys.maxsize
    is_final_model = 1 if str(row["checkpoint_name"]) == "ppo_model" else 0
    return (step_key, is_final_model, str(row["checkpoint_name"]))


def _write_checkpoint_summary_csv(
    *,
    rows: list[dict[str, Any]],
    output_dir: Path,
) -> Path:
    csv_path = output_dir / "checkpoint_eval_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CHECKPOINT_SUMMARY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def _save_checkpoint_metric_plot(
    *,
    rows: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    resolved_output_path = output_path.expanduser().resolve()
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)

    ordered_rows = sorted(rows, key=_checkpoint_row_sort_key)
    use_checkpoint_steps = all(row["checkpoint_step"] is not None for row in ordered_rows)
    if use_checkpoint_steps:
        x_values = np.asarray([int(row["checkpoint_step"]) for row in ordered_rows], dtype=np.int64)
        x_label = "Checkpoint step"
    else:
        x_values = np.arange(len(ordered_rows), dtype=np.int64)
        x_label = "Checkpoint order"

    mean_best_iou = np.asarray(
        [float(row["mean_final_best_iou"]) for row in ordered_rows],
        dtype=np.float64,
    )
    success_rate = np.asarray(
        [float(row["success_rate_at_iou_threshold"]) for row in ordered_rows],
        dtype=np.float64,
    )

    fig, ax_iou = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    iou_line = ax_iou.plot(
        x_values,
        mean_best_iou,
        color="C0",
        marker="o",
        linewidth=2.0,
        label="Mean final best IoU",
    )[0]
    ax_iou.set_xlabel(x_label)
    ax_iou.set_ylabel("Mean final best IoU", color="C0")
    ax_iou.set_ylim(0.0, 1.02)
    ax_iou.tick_params(axis="y", labelcolor="C0")
    ax_iou.grid(True, alpha=0.3)

    ax_success = ax_iou.twinx()
    success_line = ax_success.plot(
        x_values,
        success_rate,
        color="C1",
        marker="s",
        linewidth=2.0,
        label="Success rate",
    )[0]
    ax_success.set_ylabel("Success rate", color="C1")
    ax_success.set_ylim(0.0, 1.02)
    ax_success.tick_params(axis="y", labelcolor="C1")

    if not use_checkpoint_steps:
        ax_iou.set_xticks(x_values)
        ax_iou.set_xticklabels(
            [str(row["checkpoint_name"]) for row in ordered_rows],
            rotation=20,
            ha="right",
        )

    best_row = _select_best_checkpoint(ordered_rows)
    best_x = (
        int(best_row["checkpoint_step"])
        if best_row["checkpoint_step"] is not None and use_checkpoint_steps
        else int(ordered_rows.index(best_row))
    )
    ax_iou.scatter(
        [best_x],
        [float(best_row["mean_final_best_iou"])],
        s=90,
        color="gold",
        edgecolors="black",
        linewidths=0.8,
        zorder=4,
        label="Best checkpoint",
    )

    ax_iou.set_title("PPO checkpoint performance over training")
    ax_iou.legend(
        handles=[iou_line, success_line],
        labels=["Mean final best IoU", "Success rate"],
        loc="lower right",
    )
    fig.savefig(resolved_output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return resolved_output_path


def _select_best_checkpoint(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return min(
        rows,
        key=lambda row: (
            -float(row["mean_final_best_iou"]),
            float(row["mean_normalized_cumulative_processed_area"]),
            int(row["checkpoint_step"]) if row["checkpoint_step"] is not None else sys.maxsize,
            str(row["checkpoint_name"]),
        ),
    )


def _write_best_checkpoint(*, best_row: dict[str, Any], output_path: Path) -> Path:
    resolved_output_path = output_path.expanduser().resolve()
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"checkpoint_name: {best_row['checkpoint_name']}",
        f"checkpoint_path: {best_row['checkpoint_path']}",
        f"checkpoint_step: {best_row['checkpoint_step']}",
        f"mean_episode_return: {float(best_row['mean_episode_return']):.6f}",
        f"mean_final_best_iou: {float(best_row['mean_final_best_iou']):.6f}",
        f"mean_steps: {float(best_row['mean_steps']):.6f}",
        (
            "mean_normalized_cumulative_processed_area: "
            f"{float(best_row['mean_normalized_cumulative_processed_area']):.6f}"
        ),
        (
            "success_rate_at_iou_threshold: "
            f"{float(best_row['success_rate_at_iou_threshold']):.6f}"
        ),
        (
            "selection_rule: highest mean_final_best_iou, then lower "
            "mean_normalized_cumulative_processed_area"
        ),
    ]
    resolved_output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return resolved_output_path


def _write_checkpoint_sweep_summary(
    *,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    fixed_indices: list[int],
    output_dir: Path,
    csv_path: Path,
    plot_path: Path,
    best_checkpoint_path: Path,
) -> Path:
    summary_path = output_dir / "checkpoint_comparison_summary.json"
    payload = {
        "dataset_root": str(Path(args.dataset_root).expanduser().resolve()),
        "split": YoloDetectionDataset.normalize_split(args.split),
        "model_path": str(Path(args.model_path).expanduser().resolve()),
        "num_episodes": int(args.num_episodes),
        "seed": int(args.seed),
        "success_iou_threshold": float(args.success_iou_threshold),
        "deterministic": not bool(args.stochastic),
        "ppo_device": str(args.ppo_device),
        "reward_mode": str(args.reward_mode),
        "stop_iou_threshold": float(args.stop_iou_threshold),
        "stop_bonus": float(args.stop_bonus),
        "fixed_indices": [int(index) for index in fixed_indices],
        "rows": rows,
        "artifacts": {
            "checkpoint_eval_summary_csv": str(csv_path),
            "checkpoint_metric_plot_png": str(plot_path),
            "best_checkpoint_txt": str(best_checkpoint_path),
        },
    }
    _write_json(summary_path, payload)
    return summary_path


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
