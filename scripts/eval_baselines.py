"""Evaluate baseline NBV policies over a dataset split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.nbv_env import ImageSpaceNBVEnv
from evaluation.baselines import build_baseline_policies
from evaluation.evaluate_policy import evaluate_policy


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, help="Path to the YOLO dataset root.")
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to evaluate. Supports train, valid, val, and test.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Detector weights path or model identifier passed to FrozenDetector.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=10,
        help="Number of episodes to evaluate per policy.",
    )
    parser.add_argument(
        "--fixed-indices",
        nargs="*",
        type=int,
        default=None,
        help="Optional dataset indices to replay in a fixed order.",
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
        "--device",
        default=None,
        help="Optional inference device such as cpu, cuda, or cuda:0.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed used for reproducible episode sampling and random actions.",
    )
    parser.add_argument(
        "--success-iou-threshold",
        type=float,
        default=0.5,
        help="Final IoU threshold used to compute success_rate_at_iou_threshold.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where per-policy episode_results.csv and summary.json files are saved.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the requested baseline evaluations."""

    args = parse_args()
    output_root = Path(args.output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    env_kwargs = {
        "dataset_root": args.dataset_root,
        "split": args.split,
        "model_path": args.model_path,
        "max_steps": int(args.max_steps),
        "output_size": (int(args.output_size[0]), int(args.output_size[1])),
        "lambda_cost": float(args.lambda_cost),
        "conf_threshold": float(args.conf_threshold),
        "device": args.device,
        "seed": int(args.seed),
    }
    policies = build_baseline_policies(seed=int(args.seed))

    print("Baseline evaluation")
    print(f"Dataset root: {Path(args.dataset_root).expanduser().resolve()}")
    print(f"Split: {args.split}")
    print(f"Model path: {args.model_path}")
    print(f"Output root: {output_root}")

    for policy_name, policy in policies.items():
        policy_output_dir = output_root / policy_name
        result = evaluate_policy(
            env_kwargs,
            policy,
            num_episodes=int(args.num_episodes),
            fixed_indices=args.fixed_indices,
            seed=int(args.seed),
            success_iou_threshold=float(args.success_iou_threshold),
            output_dir=policy_output_dir,
            policy_name=policy_name,
            env_class=ImageSpaceNBVEnv,
        )
        summary = result.summary
        print(
            f"{policy_name}: "
            f"mean_return={summary['mean_episode_return']:.4f} "
            f"mean_best_iou={summary['mean_final_best_iou']:.4f} "
            f"success@{summary['success_iou_threshold']:.2f}="
            f"{summary['success_rate_at_iou_threshold']:.3f} "
            f"mean_steps={summary['mean_steps']:.2f} "
            f"mean_norm_area={summary['mean_normalized_cumulative_processed_area']:.4f} "
            f"output={policy_output_dir}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
