"""Smoke test for the image-space next-best-view environment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.nbv_env import ImageSpaceNBVEnv


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, help="Path to the YOLO dataset root.")
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to inspect. Supports train, valid, val, and test.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Detector weights path or model identifier passed to FrozenDetector.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help="Optional fixed dataset sample index for reset().",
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
        help="Seed used for deterministic sample selection when --index is omitted.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the environment smoke test."""

    args = parse_args()
    env = ImageSpaceNBVEnv(
        dataset_root=args.dataset_root,
        split=args.split,
        model_path=args.model_path,
        max_steps=args.max_steps,
        output_size=(int(args.output_size[0]), int(args.output_size[1])),
        lambda_cost=args.lambda_cost,
        conf_threshold=args.conf_threshold,
        device=args.device,
        seed=args.seed,
    )

    try:
        reset_options = {"index": args.index} if args.index is not None else None
        observation, info = env.reset(options=reset_options)

        print("Environment smoke test")
        print(f"Dataset root: {Path(args.dataset_root).expanduser().resolve()}")
        print(f"Split: {args.split}")
        print(f"Model path: {args.model_path}")
        print(f"Reset options: {reset_options}")
        print(f"Action names: {ImageSpaceNBVEnv.ACTION_NAMES}")
        print(f"Initial observation: {np.array2string(observation, precision=4, separator=', ')}")
        print(f"Initial info: {_format_info(info)}")
        print(f"Initial render: {_format_render_summary(env.render())}")

        action_sequence = ["zoom_in", "right", "down", "stop"]
        for action_name in action_sequence:
            observation, reward, terminated, truncated, step_info = env.step(action_name)
            render_dict = env.render()

            print(
                f"Step {step_info['step_index']}: "
                f"action={action_name} "
                f"reward={reward:.4f} "
                f"best_iou={step_info['best_iou']:.4f} "
                f"top_score={step_info['top_score']:.4f} "
                f"crop_state={_format_crop_state(step_info['crop_state'])} "
                f"crop_area={step_info['crop_area']:.4f} "
                f"cumulative_processed_area={step_info['cumulative_processed_area']:.4f} "
                f"terminated={terminated} "
                f"truncated={truncated}"
            )
            print(
                "  Observation: "
                f"{np.array2string(observation, precision=4, separator=', ')}"
            )
            print(f"  Render: {_format_render_summary(render_dict)}")

            if terminated or truncated:
                break

        return 0
    finally:
        env.close()


def _format_info(info: dict[str, object]) -> str:
    """Format the key reset/step fields for readable smoke logs."""

    return (
        f"image_id={info['image_id']} "
        f"step_index={info['step_index']} "
        f"action_name={info['action_name']} "
        f"crop_state={_format_crop_state(info['crop_state'])} "
        f"crop_xyxy_full={info['crop_xyxy_full']} "
        f"num_gt_boxes_crop={info['num_gt_boxes_crop']} "
        f"num_pred_boxes={info['num_pred_boxes']} "
        f"best_iou={float(info['best_iou']):.4f} "
        f"top_score={float(info['top_score']):.4f} "
        f"crop_area={float(info['crop_area']):.4f} "
        f"cumulative_processed_area={float(info['cumulative_processed_area']):.4f} "
        f"normalized_cumulative_processed_area="
        f"{float(info['normalized_cumulative_processed_area']):.4f}"
    )


def _format_crop_state(crop_state: object) -> str:
    """Format crop-state dictionaries for logs."""

    state_dict = dict(crop_state)
    return (
        f"(center_x={float(state_dict['center_x']):.3f}, "
        f"center_y={float(state_dict['center_y']):.3f}, "
        f"scale={float(state_dict['scale']):.3f})"
    )


def _format_render_summary(render_dict: dict[str, object]) -> str:
    """Describe render keys and array shapes without dumping large arrays."""

    shape_summary = {
        key: value.shape
        for key, value in render_dict.items()
        if isinstance(value, np.ndarray)
    }
    return (
        f"keys={sorted(render_dict.keys())} "
        f"array_shapes={shape_summary} "
        f"crop_xyxy_full={render_dict['crop_xyxy_full']} "
        f"crop_area={float(render_dict['crop_area']):.4f} "
        f"cumulative_processed_area={float(render_dict['cumulative_processed_area']):.4f}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
