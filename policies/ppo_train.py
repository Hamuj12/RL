"""PPO training helpers and evaluator adapters for ImageSpaceNBVEnv."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from env.nbv_env import ImageSpaceNBVEnv
from evaluation.baselines import PolicyContext
from evaluation.evaluate_policy import EvaluationResult, evaluate_policy


class StableBaselinesDependencyError(ImportError):
    """Raised when the active Python environment is missing PPO dependencies."""


class _FallbackEnv:
    """Small stand-in used so this module stays importable without Gymnasium."""

    metadata: dict[str, Any] = {}

    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None):
        del seed, options
        return None


class _FallbackBox:
    """Minimal Box space used by unit tests when Gymnasium is unavailable."""

    def __init__(self, low: Any, high: Any, *, dtype: np.dtype[Any]) -> None:
        self.low = np.asarray(low, dtype=dtype)
        self.high = np.asarray(high, dtype=dtype)
        self.shape = self.low.shape
        self.dtype = np.dtype(dtype)


class _FallbackDiscrete:
    """Minimal Discrete space used by unit tests when Gymnasium is unavailable."""

    def __init__(self, n: int) -> None:
        self.n = int(n)


try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover - exercised indirectly in tests via fallbacks.
    gym = type("_FallbackGymnasiumModule", (), {"Env": _FallbackEnv})()
    spaces = type(
        "_FallbackSpacesModule",
        (),
        {"Box": _FallbackBox, "Discrete": _FallbackDiscrete},
    )()


@dataclass(slots=True)
class PPOTrainingConfig:
    """Configurable PPO hyperparameters for reproducible smoke runs."""

    total_timesteps: int = 20_000
    learning_rate: float = 3e-4
    n_steps: int = 256
    batch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    seed: int = 42
    device: str = "auto"
    verbose: int = 1
    checkpoint_freq: int | None = None
    tensorboard_log_name: str = "ppo_nbv"


@dataclass(slots=True)
class PPOTrainingArtifacts:
    """Paths and metadata produced by one PPO training run."""

    output_dir: Path
    model_path: Path
    metadata_path: Path
    log_dir: Path
    tensorboard_dir: Path
    checkpoint_dir: Path
    metadata: dict[str, Any]


class SB3ImageSpaceNBVEnv(gym.Env):
    """Gymnasium-compatible wrapper around the lightweight NBV environment."""

    metadata = {"render_modes": ["dict"]}
    ACTION_NAMES = ImageSpaceNBVEnv.ACTION_NAMES
    STOP_ACTION_INDEX = ImageSpaceNBVEnv.STOP_ACTION_INDEX
    OBSERVATION_SIZE = ImageSpaceNBVEnv.OBSERVATION_SIZE

    def __init__(self, **env_kwargs: Any) -> None:
        self.base_env = ImageSpaceNBVEnv(**env_kwargs)
        self.action_space = spaces.Discrete(len(self.base_env.ACTION_NAMES))
        self.observation_space = _build_observation_space(self.action_space.n)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        try:
            super().reset(seed=seed)
        except TypeError:
            pass
        except AttributeError:
            pass

        observation, info = self.base_env.reset(seed=seed, options=options)
        return np.asarray(observation, dtype=np.float32), dict(info)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.base_env.step(int(action))
        return (
            np.asarray(observation, dtype=np.float32),
            float(reward),
            bool(terminated),
            bool(truncated),
            dict(info),
        )

    def render(self) -> dict[str, Any]:
        return self.base_env.render()

    def close(self) -> None:
        self.base_env.close()

    @property
    def unwrapped(self) -> ImageSpaceNBVEnv:
        """Expose the original environment for debugging."""

        return self.base_env

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base_env, name)


@dataclass(slots=True)
class PPOPolicyAdapter:
    """Stable-baselines policy adapter that plugs into the baseline evaluator."""

    model: Any
    deterministic: bool = True
    name: str = "ppo_policy"

    def reset(self) -> None:
        """Evaluator hook for per-episode stateful policies."""

    def act(self, context: PolicyContext) -> int:
        action, _ = self.model.predict(
            np.asarray(context.observation, dtype=np.float32),
            deterministic=self.deterministic,
        )
        return _coerce_action(action)


def train_ppo(
    *,
    env_kwargs: Mapping[str, Any],
    output_dir: str | Path,
    training_config: PPOTrainingConfig | None = None,
) -> PPOTrainingArtifacts:
    """Train a PPO policy and save the final checkpoint plus metadata."""

    runtime = _load_sb3_runtime()
    config = training_config or PPOTrainingConfig()
    if int(config.total_timesteps) < 1:
        raise ValueError("total_timesteps must be positive.")

    resolved_output_dir = Path(output_dir).expanduser().resolve()
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = resolved_output_dir / "logs"
    tensorboard_dir = resolved_output_dir / "tensorboard"
    checkpoint_dir = resolved_output_dir / "checkpoints"
    for directory in (log_dir, tensorboard_dir, checkpoint_dir):
        directory.mkdir(parents=True, exist_ok=True)

    checkpoint_freq = int(config.checkpoint_freq or max(1, int(config.total_timesteps) // 4))
    env = runtime["Monitor"](
        SB3ImageSpaceNBVEnv(**dict(env_kwargs)),
        filename=str(log_dir / "monitor.csv"),
    )

    _set_global_seed(int(config.seed))
    started_at = time.time()

    try:
        model = runtime["PPO"](
            "MlpPolicy",
            env,
            learning_rate=float(config.learning_rate),
            n_steps=int(config.n_steps),
            batch_size=int(config.batch_size),
            gamma=float(config.gamma),
            gae_lambda=float(config.gae_lambda),
            clip_range=float(config.clip_range),
            ent_coef=float(config.ent_coef),
            vf_coef=float(config.vf_coef),
            seed=int(config.seed),
            verbose=int(config.verbose),
            tensorboard_log=str(tensorboard_dir),
            device=config.device,
        )
        callback = runtime["CheckpointCallback"](
            save_freq=checkpoint_freq,
            save_path=str(checkpoint_dir),
            name_prefix="ppo_model",
        )
        model.learn(
            total_timesteps=int(config.total_timesteps),
            callback=callback,
            progress_bar=False,
        )

        model_path = resolved_output_dir / "ppo_model"
        model.save(str(model_path))
        resolved_model_path = model_path.with_suffix(".zip")
    finally:
        env.close()

    metadata = {
        "algorithm": "PPO",
        "checkpoint_path": str(resolved_model_path),
        "checkpoint_dir": str(checkpoint_dir),
        "log_dir": str(log_dir),
        "tensorboard_dir": str(tensorboard_dir),
        "env_class": "ImageSpaceNBVEnv",
        "action_names": list(ImageSpaceNBVEnv.ACTION_NAMES),
        "observation_size": int(ImageSpaceNBVEnv.OBSERVATION_SIZE),
        "env_kwargs": _json_ready_mapping(env_kwargs),
        "training_config": asdict(config),
        "duration_seconds": float(time.time() - started_at),
        "completed_at_unix": float(time.time()),
    }

    metadata_path = resolved_output_dir / "training_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")

    return PPOTrainingArtifacts(
        output_dir=resolved_output_dir,
        model_path=resolved_model_path,
        metadata_path=metadata_path,
        log_dir=log_dir,
        tensorboard_dir=tensorboard_dir,
        checkpoint_dir=checkpoint_dir,
        metadata=metadata,
    )


def load_ppo_policy_adapter(
    checkpoint_path: str | Path,
    *,
    deterministic: bool = True,
    device: str = "auto",
    policy_name: str | None = None,
) -> PPOPolicyAdapter:
    """Load a trained PPO checkpoint and adapt it to the evaluator interface."""

    runtime = _load_sb3_runtime()
    resolved_checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    model = runtime["PPO"].load(str(resolved_checkpoint_path), device=device)
    return PPOPolicyAdapter(
        model=model,
        deterministic=bool(deterministic),
        name=policy_name or resolved_checkpoint_path.stem,
    )


def evaluate_ppo_checkpoint(
    *,
    env_kwargs: Mapping[str, Any],
    checkpoint_path: str | Path,
    num_episodes: int,
    fixed_indices: list[int] | tuple[int, ...] | None = None,
    seed: int | None = None,
    success_iou_threshold: float = 0.5,
    output_dir: str | Path | None = None,
    deterministic: bool = True,
    policy_name: str = "ppo_policy",
    device: str = "auto",
) -> EvaluationResult:
    """Evaluate a trained PPO policy through the existing rollout evaluator."""

    policy = load_ppo_policy_adapter(
        checkpoint_path,
        deterministic=deterministic,
        device=device,
        policy_name=policy_name,
    )
    return evaluate_policy(
        env_kwargs,
        policy,
        num_episodes=int(num_episodes),
        fixed_indices=fixed_indices,
        seed=seed,
        success_iou_threshold=float(success_iou_threshold),
        output_dir=output_dir,
        policy_name=policy.name,
        env_class=ImageSpaceNBVEnv,
    )


def stable_baselines3_is_available() -> bool:
    """Return whether the active environment can import Stable-Baselines3."""

    try:
        _load_sb3_runtime()
    except StableBaselinesDependencyError:
        return False
    return True


def _build_observation_space(num_actions: int) -> Any:
    low = np.array(
        [0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    high = np.array(
        [1.0, 1.0, 1.0, 1.0, float(num_actions - 1), np.inf, 1.0, 1.0, 1.0, 1.0, 1.0],
        dtype=np.float32,
    )
    return spaces.Box(low=low, high=high, dtype=np.float32)


def _coerce_action(action: Any) -> int:
    if isinstance(action, np.ndarray):
        return int(np.asarray(action).reshape(-1)[0])
    if isinstance(action, (list, tuple)):
        return int(np.asarray(action).reshape(-1)[0])
    return int(action)


def _json_ready_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _json_ready_value(value) for key, value in mapping.items()}


def _json_ready_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return _json_ready_mapping(value)
    if isinstance(value, tuple):
        return [_json_ready_value(item) for item in value]
    if isinstance(value, list):
        return [_json_ready_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _load_sb3_runtime() -> dict[str, Any]:
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.monitor import Monitor
    except ImportError as exc:  # pragma: no cover - covered by smoke/install behavior.
        raise StableBaselinesDependencyError(
            "Stable-Baselines3 PPO requires 'stable_baselines3' and 'gymnasium' in the "
            "active Python environment. Install them in gpu_test before training, for "
            "example with: pip install stable-baselines3 gymnasium shimmy"
        ) from exc

    return {
        "PPO": PPO,
        "Monitor": Monitor,
        "CheckpointCallback": CheckpointCallback,
    }


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


__all__ = [
    "PPOPolicyAdapter",
    "PPOTrainingArtifacts",
    "PPOTrainingConfig",
    "SB3ImageSpaceNBVEnv",
    "StableBaselinesDependencyError",
    "evaluate_ppo_checkpoint",
    "load_ppo_policy_adapter",
    "stable_baselines3_is_available",
    "train_ppo",
]
