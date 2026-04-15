"""Tests for the PPO evaluation and rollout entry-point helpers."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.evaluate_policy import EvaluationResult, save_evaluation_result
from scripts import eval_ppo as eval_ppo_script
from scripts import visualize_rollout


def test_eval_ppo_checkpoint_sweep_writes_summary_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "ppo_run"
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True)

    periodic_checkpoint_1 = checkpoints_dir / "ppo_model_5000_steps.zip"
    periodic_checkpoint_2 = checkpoints_dir / "ppo_model_10000_steps.zip"
    final_checkpoint = run_dir / "ppo_model.zip"
    periodic_checkpoint_1.write_text("checkpoint 5000\n", encoding="utf-8")
    periodic_checkpoint_2.write_text("checkpoint 10000\n", encoding="utf-8")
    final_checkpoint.write_text("checkpoint final\n", encoding="utf-8")
    (run_dir / "training_metadata.json").write_text(
        json.dumps({"training_config": {"total_timesteps": 20000}}),
        encoding="utf-8",
    )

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
        del env_kwargs, seed, deterministic, device
        checkpoint_step = eval_ppo_script._infer_checkpoint_step(checkpoint_path)
        assert checkpoint_step is not None
        assert fixed_indices == [7, 3]

        summary_by_step = {
            5000: (0.10, 0.31, 1.0, 0.42),
            10000: (0.20, 0.41, 0.9, 0.61),
            20000: (0.19, 0.41, 0.7, 0.61),
        }
        mean_return, mean_iou, mean_area, success_rate = summary_by_step[checkpoint_step]
        episode_results = [
            {
                "episode_index": episode_index,
                "image_id": f"image_{index:04d}",
                "episode_return": mean_return,
                "final_best_iou": mean_iou,
                "final_top_score": 0.9,
                "steps_taken": 1,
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
                "mean_steps": 1.0,
                "mean_normalized_cumulative_processed_area": mean_area,
                "success_rate_at_iou_threshold": success_rate,
            },
        )
        result.episode_results_path, result.summary_path = save_evaluation_result(
            result=result,
            output_dir=output_dir,
        )
        return result

    monkeypatch.setattr(eval_ppo_script, "evaluate_ppo_checkpoint", fake_evaluate_ppo_checkpoint)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_ppo.py",
            "--dataset-root",
            str(tmp_path / "dataset"),
            "--split",
            "valid",
            "--model-path",
            str(tmp_path / "detector.pt"),
            "--checkpoint-dir",
            str(checkpoints_dir),
            "--output-dir",
            str(tmp_path / "eval_output"),
            "--num-episodes",
            "2",
            "--fixed-indices",
            "7",
            "3",
            "--seed",
            "42",
        ],
    )

    exit_code = eval_ppo_script.main()
    assert exit_code == 0

    output_dir = (tmp_path / "eval_output").resolve()
    summary_csv = output_dir / "checkpoint_eval_summary.csv"
    best_checkpoint_txt = output_dir / "best_checkpoint.txt"
    metric_plot = output_dir / "checkpoint_metric_plot.png"
    fixed_index_file = output_dir / "fixed_validation_indices.json"

    assert summary_csv.exists()
    assert best_checkpoint_txt.exists()
    assert metric_plot.exists()
    assert fixed_index_file.exists()

    with summary_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["checkpoint_step"]) for row in rows] == [5000, 10000, 20000]
    assert rows[1]["checkpoint_name"] == "ppo_model_10000_steps"
    assert rows[2]["checkpoint_name"] == "ppo_model"

    best_checkpoint_contents = best_checkpoint_txt.read_text(encoding="utf-8")
    assert "checkpoint_name: ppo_model" in best_checkpoint_contents
    assert "mean_final_best_iou: 0.410000" in best_checkpoint_contents
    assert "mean_normalized_cumulative_processed_area: 0.700000" in best_checkpoint_contents

    with fixed_index_file.open("r", encoding="utf-8") as handle:
        fixed_payload = json.load(handle)
    assert fixed_payload["indices"] == [7, 3]


def test_visualize_rollout_build_policy_loads_ppo_adapter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "ppo_model_5000_steps.zip"
    checkpoint_path.write_text("checkpoint\n", encoding="utf-8")
    calls: dict[str, object] = {}

    def fake_load_ppo_policy_adapter(
        checkpoint_path: str | Path,
        *,
        deterministic: bool,
        device: str,
        policy_name: str | None,
    ) -> SimpleNamespace:
        calls["checkpoint_path"] = Path(checkpoint_path)
        calls["deterministic"] = deterministic
        calls["device"] = device
        calls["policy_name"] = policy_name
        return SimpleNamespace(name=policy_name)

    monkeypatch.setattr(
        visualize_rollout,
        "load_ppo_policy_adapter",
        fake_load_ppo_policy_adapter,
    )

    policy = visualize_rollout._build_policy(
        name="ppo",
        seed=13,
        ppo_checkpoint=str(checkpoint_path.with_suffix("")),
        deterministic=False,
        ppo_device="cuda:0",
    )

    assert policy.name == "ppo_model_5000_steps"
    assert calls == {
        "checkpoint_path": checkpoint_path.resolve(),
        "deterministic": False,
        "device": "cuda:0",
        "policy_name": "ppo_model_5000_steps",
    }
