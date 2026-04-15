"""Tests for the policy-comparison entry points."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.evaluate_policy import EvaluationResult, save_evaluation_result
from scripts import compare_policies


def test_reward_ablation_writes_expected_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    train_calls: list[tuple[str, str]] = []
    eval_calls: list[tuple[str, str]] = []

    def fake_train_ppo(
        *,
        env_kwargs: dict[str, object],
        output_dir: str | Path,
        training_config: object,
    ) -> SimpleNamespace:
        del training_config
        reward_variant = str(env_kwargs["reward_mode"])
        train_calls.append((reward_variant, str(env_kwargs["split"])))

        resolved_output_dir = Path(output_dir).expanduser().resolve()
        resolved_output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = resolved_output_dir / "ppo_model.zip"
        checkpoint_path.write_text(f"{reward_variant}\n", encoding="utf-8")
        (resolved_output_dir / "training_metadata.json").write_text(
            json.dumps({"checkpoint_path": str(checkpoint_path)}),
            encoding="utf-8",
        )
        return SimpleNamespace(model_path=checkpoint_path)

    def fake_evaluate_ppo_checkpoint(
        *,
        env_kwargs: dict[str, object],
        checkpoint_path: str | Path,
        num_episodes: int,
        fixed_indices: list[int] | None,
        seed: int | None,
        success_iou_threshold: float,
        output_dir: str | Path,
        deterministic: bool,
        policy_name: str,
        device: str,
    ) -> EvaluationResult:
        del checkpoint_path, seed, deterministic, device
        reward_variant = str(env_kwargs["reward_mode"])
        eval_calls.append((reward_variant, str(env_kwargs["split"])))
        assert fixed_indices == [11, 7]

        summary_by_variant = {
            compare_policies.REWARD_MODE_CURRENT_POSITIVE_DELTA: (0.10, 0.32, 4.8, 1.80, 0.35),
            compare_policies.REWARD_MODE_SIGNED_DELTA: (0.18, 0.44, 4.0, 1.55, 0.52),
            compare_policies.REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS: (
                0.20,
                0.44,
                3.2,
                1.30,
                0.52,
            ),
        }
        mean_return, mean_iou, mean_steps, mean_area, success_rate = summary_by_variant[
            reward_variant
        ]
        episode_results = [
            {
                "episode_index": episode_index,
                "image_id": f"image_{index:04d}",
                "episode_return": mean_return,
                "final_best_iou": mean_iou,
                "final_top_score": 0.9,
                "steps_taken": mean_steps,
                "terminated": True,
                "truncated": False,
                "cumulative_processed_area": mean_area,
                "normalized_cumulative_processed_area": mean_area,
            }
            for episode_index, index in enumerate(fixed_indices[: int(num_episodes)])
        ]
        result = EvaluationResult(
            policy_name=policy_name,
            episode_results=episode_results,
            summary={
                "policy_name": policy_name,
                "num_episodes": int(num_episodes),
                "success_iou_threshold": float(success_iou_threshold),
                "mean_episode_return": mean_return,
                "mean_final_best_iou": mean_iou,
                "mean_steps": mean_steps,
                "mean_normalized_cumulative_processed_area": mean_area,
                "success_rate_at_iou_threshold": success_rate,
            },
        )
        result.episode_results_path, result.summary_path = save_evaluation_result(
            result=result,
            output_dir=output_dir,
        )
        return result

    monkeypatch.setattr(compare_policies, "train_ppo", fake_train_ppo)
    monkeypatch.setattr(compare_policies, "evaluate_ppo_checkpoint", fake_evaluate_ppo_checkpoint)
    monkeypatch.setattr(compare_policies, "_resolve_fixed_indices", lambda **kwargs: [11, 7])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_policies.py",
            "--mode",
            "reward_ablation",
            "--dataset-root",
            str(tmp_path / "dataset"),
            "--train-split",
            "train",
            "--split",
            "valid",
            "--model-path",
            str(tmp_path / "detector.pt"),
            "--output-dir",
            str(tmp_path / "reward_ablation"),
            "--num-episodes",
            "2",
            "--total-timesteps",
            "32",
            "--seed",
            "42",
        ],
    )

    exit_code = compare_policies.main()
    assert exit_code == 0

    output_dir = (tmp_path / "reward_ablation").resolve()
    summary_csv = output_dir / "reward_ablation_summary.csv"
    plot_path = output_dir / "reward_ablation_plot.png"
    best_variant_path = output_dir / "best_reward_variant.txt"
    fixed_index_path = output_dir / "fixed_validation_indices.json"
    summary_json = output_dir / "reward_ablation_summary.json"

    assert summary_csv.exists()
    assert plot_path.exists()
    assert best_variant_path.exists()
    assert fixed_index_path.exists()
    assert summary_json.exists()

    with summary_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["reward_variant"] for row in rows] == list(compare_policies.DEFAULT_REWARD_VARIANTS)

    best_variant_contents = best_variant_path.read_text(encoding="utf-8")
    assert "reward_variant: signed_delta_plus_stop_bonus" in best_variant_contents
    assert "mean_final_best_iou: 0.440000" in best_variant_contents
    assert "mean_normalized_cumulative_processed_area: 1.300000" in best_variant_contents

    with fixed_index_path.open("r", encoding="utf-8") as handle:
        fixed_payload = json.load(handle)
    assert fixed_payload["indices"] == [11, 7]

    assert train_calls == [
        ("current_positive_delta", "train"),
        ("signed_delta", "train"),
        ("signed_delta_plus_stop_bonus", "train"),
    ]
    assert eval_calls == [
        ("current_positive_delta", "valid"),
        ("signed_delta", "valid"),
        ("signed_delta_plus_stop_bonus", "valid"),
    ]


def test_lambda_sweep_writes_expected_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    train_calls: list[tuple[float, str, str]] = []
    eval_calls: list[tuple[float, str, str]] = []

    def fake_train_ppo(
        *,
        env_kwargs: dict[str, object],
        output_dir: str | Path,
        training_config: object,
    ) -> SimpleNamespace:
        del training_config
        reward_variant = str(env_kwargs["reward_mode"])
        lambda_cost = float(env_kwargs["lambda_cost"])
        train_calls.append((lambda_cost, reward_variant, str(env_kwargs["split"])))

        resolved_output_dir = Path(output_dir).expanduser().resolve()
        resolved_output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = resolved_output_dir / "ppo_model.zip"
        checkpoint_path.write_text(f"{reward_variant}:{lambda_cost}\n", encoding="utf-8")
        (resolved_output_dir / "training_metadata.json").write_text(
            json.dumps({"checkpoint_path": str(checkpoint_path)}),
            encoding="utf-8",
        )
        return SimpleNamespace(model_path=checkpoint_path)

    def fake_evaluate_ppo_checkpoint(
        *,
        env_kwargs: dict[str, object],
        checkpoint_path: str | Path,
        num_episodes: int,
        fixed_indices: list[int] | None,
        seed: int | None,
        success_iou_threshold: float,
        output_dir: str | Path,
        deterministic: bool,
        policy_name: str,
        device: str,
    ) -> EvaluationResult:
        del checkpoint_path, seed, deterministic, device
        reward_variant = str(env_kwargs["reward_mode"])
        lambda_cost = float(env_kwargs["lambda_cost"])
        eval_calls.append((lambda_cost, reward_variant, str(env_kwargs["split"])))
        assert fixed_indices == [11, 7]

        summary_by_lambda = {
            0.02: (0.01, 0.41, 4.50, 2.40, 0.48),
            0.05: (0.02, 0.49, 3.00, 1.80, 0.61),
            0.1: (0.01, 0.49, 1.30, 1.10, 0.60),
            0.2: (0.00, 0.44, 1.00, 1.00, 0.54),
        }
        mean_return, mean_iou, mean_steps, mean_area, success_rate = summary_by_lambda[
            round(lambda_cost, 2)
        ]
        episode_results = [
            {
                "episode_index": episode_index,
                "image_id": f"image_{index:04d}",
                "episode_return": mean_return,
                "final_best_iou": mean_iou,
                "final_top_score": 0.9,
                "steps_taken": mean_steps,
                "terminated": True,
                "truncated": False,
                "cumulative_processed_area": mean_area,
                "normalized_cumulative_processed_area": mean_area,
            }
            for episode_index, index in enumerate(fixed_indices[: int(num_episodes)])
        ]
        result = EvaluationResult(
            policy_name=policy_name,
            episode_results=episode_results,
            summary={
                "policy_name": policy_name,
                "num_episodes": int(num_episodes),
                "success_iou_threshold": float(success_iou_threshold),
                "mean_episode_return": mean_return,
                "mean_final_best_iou": mean_iou,
                "mean_steps": mean_steps,
                "mean_normalized_cumulative_processed_area": mean_area,
                "success_rate_at_iou_threshold": success_rate,
            },
        )
        result.episode_results_path, result.summary_path = save_evaluation_result(
            result=result,
            output_dir=output_dir,
        )
        return result

    monkeypatch.setattr(compare_policies, "train_ppo", fake_train_ppo)
    monkeypatch.setattr(compare_policies, "evaluate_ppo_checkpoint", fake_evaluate_ppo_checkpoint)
    monkeypatch.setattr(compare_policies, "_resolve_fixed_indices", lambda **kwargs: [11, 7])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_policies.py",
            "--mode",
            "lambda_sweep",
            "--dataset-root",
            str(tmp_path / "dataset"),
            "--train-split",
            "train",
            "--split",
            "valid",
            "--model-path",
            str(tmp_path / "detector.pt"),
            "--lambda-sweep-reward-variant",
            "current_positive_delta",
            "--lambda-value",
            "0.02",
            "--lambda-value",
            "0.05",
            "--lambda-value",
            "0.1",
            "--lambda-value",
            "0.2",
            "--output-dir",
            str(tmp_path / "lambda_sweep"),
            "--num-episodes",
            "2",
            "--total-timesteps",
            "32",
            "--seed",
            "42",
        ],
    )

    exit_code = compare_policies.main()
    assert exit_code == 0

    output_dir = (tmp_path / "lambda_sweep").resolve()
    summary_csv = output_dir / "lambda_sweep_summary.csv"
    plot_path = output_dir / "lambda_sweep_plot.png"
    best_lambda_path = output_dir / "best_lambda.txt"
    fixed_index_path = output_dir / "fixed_validation_indices.json"
    summary_json = output_dir / "lambda_sweep_summary.json"

    assert summary_csv.exists()
    assert plot_path.exists()
    assert best_lambda_path.exists()
    assert fixed_index_path.exists()
    assert summary_json.exists()

    with summary_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [float(row["lambda_cost"]) for row in rows] == [0.02, 0.05, 0.1, 0.2]
    assert all(row["reward_variant"] == "current_positive_delta" for row in rows)

    best_lambda_contents = best_lambda_path.read_text(encoding="utf-8")
    assert "reward_variant: current_positive_delta" in best_lambda_contents
    assert "lambda_cost: 0.100000" in best_lambda_contents
    assert "mean_final_best_iou: 0.490000" in best_lambda_contents
    assert "mean_normalized_cumulative_processed_area: 1.100000" in best_lambda_contents

    with fixed_index_path.open("r", encoding="utf-8") as handle:
        fixed_payload = json.load(handle)
    assert fixed_payload["indices"] == [11, 7]

    assert train_calls == [
        (0.02, "current_positive_delta", "train"),
        (0.05, "current_positive_delta", "train"),
        (0.1, "current_positive_delta", "train"),
        (0.2, "current_positive_delta", "train"),
    ]
    assert eval_calls == [
        (0.02, "current_positive_delta", "valid"),
        (0.05, "current_positive_delta", "valid"),
        (0.1, "current_positive_delta", "valid"),
        (0.2, "current_positive_delta", "valid"),
    ]
