"""Train a PPO policy for the image-space next-best-view environment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.nbv_env import (
    DEFAULT_STOP_BONUS,
    DEFAULT_STOP_IOU_THRESHOLD,
    NBV_REWARD_MODES,
    REWARD_MODE_CURRENT_POSITIVE_DELTA,
)
from policies.ppo_train import PPOTrainingConfig, train_ppo


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for PPO training."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, help="Path to the YOLO dataset root.")
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to train on. Supports train, valid, val, and test.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Detector weights path or model identifier passed to FrozenDetector.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where checkpoints, logs, and metadata are saved.",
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
    parser.add_argument("--total-timesteps", type=int, default=20_000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ppo-device",
        default="auto",
        help="Device passed to Stable-Baselines3 PPO, for example auto, cpu, or cuda.",
    )
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=None,
        help="Optional checkpoint frequency in environment steps.",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        help="Stable-Baselines3 verbosity level.",
    )
    return parser.parse_args()


def main() -> int:
    """Train PPO and print the key output artifact paths."""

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
    training_config = PPOTrainingConfig(
        total_timesteps=int(args.total_timesteps),
        learning_rate=float(args.learning_rate),
        n_steps=int(args.n_steps),
        batch_size=int(args.batch_size),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        clip_range=float(args.clip_range),
        ent_coef=float(args.ent_coef),
        vf_coef=float(args.vf_coef),
        seed=int(args.seed),
        device=str(args.ppo_device),
        verbose=int(args.verbose),
        checkpoint_freq=args.checkpoint_freq,
    )

    result = train_ppo(
        env_kwargs=env_kwargs,
        output_dir=args.output_dir,
        training_config=training_config,
    )

    print("PPO training")
    print(f"Dataset root: {Path(args.dataset_root).expanduser().resolve()}")
    print(f"Split: {args.split}")
    print(f"Model path: {args.model_path}")
    print(f"Reward mode: {args.reward_mode}")
    print(f"Output dir: {result.output_dir}")
    print(f"Checkpoint: {result.model_path}")
    print(f"Metadata: {result.metadata_path}")
    print(f"Logs: {result.log_dir}")
    print(f"TensorBoard: {result.tensorboard_dir}")
    print(f"Periodic checkpoints: {result.checkpoint_dir}")
    print(f"Duration (s): {result.metadata['duration_seconds']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
