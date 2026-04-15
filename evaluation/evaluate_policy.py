"""Reusable rollout evaluation for NBV policies."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.baselines import (
    PolicyContext,
    PolicyLike,
    infer_policy_name,
    reset_policy,
    select_action,
)


EPISODE_FIELDNAMES = [
    "episode_index",
    "image_id",
    "episode_return",
    "final_best_iou",
    "final_top_score",
    "steps_taken",
    "runtime_seconds",
    "detector_calls",
    "terminated",
    "truncated",
    "cumulative_processed_area",
    "normalized_cumulative_processed_area",
]


@dataclass(slots=True)
class EvaluationResult:
    """In-memory and on-disk artifacts for one evaluation run."""

    policy_name: str
    episode_results: list[dict[str, Any]]
    summary: dict[str, Any]
    episode_results_path: Path | None = None
    summary_path: Path | None = None


def evaluate_policy(
    env_source: Any,
    policy: PolicyLike,
    *,
    num_episodes: int,
    fixed_indices: Sequence[int] | None = None,
    seed: int | None = None,
    success_iou_threshold: float = 0.5,
    output_dir: str | Path | None = None,
    policy_name: str | None = None,
    env_class: type[Any] | None = None,
) -> EvaluationResult:
    """Run a policy over many episodes and aggregate rollout metrics."""

    if int(num_episodes) < 1:
        raise ValueError(f"num_episodes must be positive, got {num_episodes!r}.")
    if not 0.0 <= float(success_iou_threshold) <= 1.0:
        raise ValueError(
            "success_iou_threshold must be between 0 and 1, "
            f"got {success_iou_threshold!r}."
        )

    resolved_fixed_indices = _normalize_fixed_indices(
        fixed_indices=fixed_indices,
        num_episodes=int(num_episodes),
    )

    env, should_close = _resolve_env(env_source, env_class=env_class)
    resolved_policy_name = policy_name or infer_policy_name(policy)

    try:
        episode_results = _rollout_episodes(
            env=env,
            policy=policy,
            num_episodes=int(num_episodes),
            fixed_indices=resolved_fixed_indices,
            seed=seed,
        )
    finally:
        if should_close and hasattr(env, "close"):
            env.close()

    summary = _aggregate_results(
        episode_results=episode_results,
        policy_name=resolved_policy_name,
        success_iou_threshold=float(success_iou_threshold),
    )

    result = EvaluationResult(
        policy_name=resolved_policy_name,
        episode_results=episode_results,
        summary=summary,
    )
    if output_dir is not None:
        result.episode_results_path, result.summary_path = save_evaluation_result(
            result=result,
            output_dir=output_dir,
        )
    return result


def save_evaluation_result(
    result: EvaluationResult,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write the episode table and summary JSON for one evaluation run."""

    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    episode_results_path = output_path / "episode_results.csv"
    summary_path = output_path / "summary.json"

    with episode_results_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EPISODE_FIELDNAMES)
        writer.writeheader()
        writer.writerows(result.episode_results)

    summary_payload = dict(result.summary)
    summary_payload["policy_name"] = result.policy_name
    summary_payload["episode_results_path"] = str(episode_results_path)
    summary_payload["summary_path"] = str(summary_path)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    return episode_results_path, summary_path


def _rollout_episodes(
    *,
    env: Any,
    policy: PolicyLike,
    num_episodes: int,
    fixed_indices: Sequence[int] | None,
    seed: int | None,
) -> list[dict[str, Any]]:
    episode_results: list[dict[str, Any]] = []
    action_names = tuple(getattr(env, "ACTION_NAMES", ()))

    for episode_index in range(num_episodes):
        started_at = time.perf_counter()
        reset_seed = None if seed is None else int(seed) + episode_index
        reset_options: dict[str, Any] | None = None
        if fixed_indices is not None:
            reset_options = {"index": int(fixed_indices[episode_index])}

        reset_policy(policy)
        observation, info = env.reset(seed=reset_seed, options=reset_options)
        render_dict = _maybe_render(env)

        episode_return = 0.0
        steps_taken = 0
        terminated = False
        truncated = False
        final_info = dict(info)

        while True:
            context = PolicyContext(
                observation=np.asarray(observation, dtype=np.float32),
                info=final_info,
                render=render_dict,
                action_names=action_names,
                episode_index=episode_index,
                step_index=steps_taken,
            )
            action = select_action(policy, context)
            observation, reward, terminated, truncated, step_info = env.step(action)
            final_info = dict(step_info)
            episode_return += float(reward)
            steps_taken += 1

            if terminated or truncated:
                break

            render_dict = _maybe_render(env)

        runtime_seconds = float(time.perf_counter() - started_at)
        episode_results.append(
            {
                "episode_index": int(episode_index),
                "image_id": str(final_info["image_id"]),
                "episode_return": float(episode_return),
                "final_best_iou": float(final_info["best_iou"]),
                "final_top_score": float(final_info["top_score"]),
                "steps_taken": int(steps_taken),
                "runtime_seconds": runtime_seconds,
                "detector_calls": int(
                    final_info.get(
                        "detector_calls",
                        _infer_detector_calls(
                            steps_taken=steps_taken,
                            terminated=terminated,
                            truncated=truncated,
                        ),
                    )
                ),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "cumulative_processed_area": float(final_info["cumulative_processed_area"]),
                "normalized_cumulative_processed_area": float(
                    final_info["normalized_cumulative_processed_area"]
                ),
            }
        )

    return episode_results


def _aggregate_results(
    *,
    episode_results: Sequence[Mapping[str, Any]],
    policy_name: str,
    success_iou_threshold: float,
) -> dict[str, Any]:
    episode_returns = np.asarray(
        [float(result["episode_return"]) for result in episode_results],
        dtype=np.float64,
    )
    final_best_ious = np.asarray(
        [float(result["final_best_iou"]) for result in episode_results],
        dtype=np.float64,
    )
    final_top_scores = np.asarray(
        [float(result["final_top_score"]) for result in episode_results],
        dtype=np.float64,
    )
    steps_taken = np.asarray(
        [float(result["steps_taken"]) for result in episode_results],
        dtype=np.float64,
    )
    runtime_seconds = np.asarray(
        [float(result["runtime_seconds"]) for result in episode_results],
        dtype=np.float64,
    )
    detector_calls = np.asarray(
        [float(result["detector_calls"]) for result in episode_results],
        dtype=np.float64,
    )
    normalized_processed_area = np.asarray(
        [float(result["normalized_cumulative_processed_area"]) for result in episode_results],
        dtype=np.float64,
    )

    success_rate = float(np.mean(final_best_ious >= float(success_iou_threshold)))
    return {
        "policy_name": policy_name,
        "num_episodes": int(len(episode_results)),
        "success_iou_threshold": float(success_iou_threshold),
        "mean_episode_return": float(np.mean(episode_returns)),
        "mean_final_best_iou": float(np.mean(final_best_ious)),
        "mean_top_score_final": float(np.mean(final_top_scores)),
        "mean_steps": float(np.mean(steps_taken)),
        "mean_runtime_seconds": float(np.mean(runtime_seconds)),
        "mean_detector_calls": float(np.mean(detector_calls)),
        "mean_normalized_cumulative_processed_area": float(
            np.mean(normalized_processed_area)
        ),
        "success_rate_at_iou_threshold": success_rate,
    }


def _resolve_env(
    env_source: Any,
    *,
    env_class: type[Any] | None,
) -> tuple[Any, bool]:
    if hasattr(env_source, "reset") and hasattr(env_source, "step"):
        return env_source, False

    if isinstance(env_source, Mapping):
        if env_class is None:
            raise TypeError("Passing env constructor settings requires an env_class.")
        return env_class(**dict(env_source)), True

    if isinstance(env_source, Callable):
        return env_source(), True

    raise TypeError(
        "env_source must be an env instance, a factory callable, or constructor settings."
    )


def _normalize_fixed_indices(
    *,
    fixed_indices: Sequence[int] | None,
    num_episodes: int,
) -> tuple[int, ...] | None:
    if fixed_indices is None:
        return None
    if len(fixed_indices) < num_episodes:
        raise ValueError(
            "fixed_indices must provide at least one index per requested episode."
        )
    return tuple(int(index) for index in fixed_indices[:num_episodes])


def _maybe_render(env: Any) -> Mapping[str, Any] | None:
    if not hasattr(env, "render"):
        return None
    return env.render()


def _infer_detector_calls(
    *,
    steps_taken: int,
    terminated: bool,
    truncated: bool,
) -> int:
    if terminated and not truncated:
        return int(steps_taken)
    return int(steps_taken) + 1


__all__ = [
    "EPISODE_FIELDNAMES",
    "EvaluationResult",
    "evaluate_policy",
    "save_evaluation_result",
]
