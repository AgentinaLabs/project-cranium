"""A small discrete-action PPO controller for controlled-call experiments.

This is an experimental M4 controller. It deliberately keeps model-call
parameters fixed and learns only among high-level control actions. It is not a
claim that the current heuristic evaluator is a semantic quality metric.

PyTorch is an optional dependency. Install with ``pip install -e '.[rl]'``.
"""

from __future__ import annotations

import math
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
    from torch.distributions import Categorical
except ImportError as exc:  # pragma: no cover - exercised in core-only installations
    raise ImportError(
        "PPOController requires the optional PyTorch dependency. "
        "Install it with: pip install -e '.[rl]'"
    ) from exc

from cranium.controller.base import PolicyEngine
from cranium.reward import RewardVector, RewardWeights
from cranium.types import (
    ControlAction,
    ControlDecision,
    ObservableState,
    OutgoingModelRequest,
)

OBSERVATION_SIZE = 12
ACTION_COUNT = 3
_ACTION_TO_INDEX = {
    ControlAction.CALL_MODEL: 0,
    ControlAction.ACCEPT_RESPONSE: 1,
    ControlAction.REJECT_REQUEST: 2,
}
_INDEX_TO_ACTION = {index: action for action, index in _ACTION_TO_INDEX.items()}


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for the initial discrete-action PPO controller."""

    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    update_epochs: int = 4
    minibatch_size: int = 64
    max_gradient_norm: float = 0.5
    hidden_size: int = 64

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or not math.isfinite(self.learning_rate):
            raise ValueError("learning_rate must be finite and positive")
        if not 0 < self.gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")
        if not 0 < self.gae_lambda <= 1:
            raise ValueError("gae_lambda must be in (0, 1]")
        if not 0 < self.clip_epsilon < 1:
            raise ValueError("clip_epsilon must be in (0, 1)")
        if self.update_epochs < 1 or self.minibatch_size < 1:
            raise ValueError("update_epochs and minibatch_size must be positive")
        if self.hidden_size < 8:
            raise ValueError("hidden_size must be at least 8")
        if self.value_coefficient < 0 or not math.isfinite(self.value_coefficient):
            raise ValueError("value_coefficient must be finite and non-negative")
        if self.entropy_coefficient < 0 or not math.isfinite(self.entropy_coefficient):
            raise ValueError("entropy_coefficient must be finite and non-negative")
        if self.max_gradient_norm <= 0 or not math.isfinite(self.max_gradient_norm):
            raise ValueError("max_gradient_norm must be finite and positive")


class _ActorCritic(nn.Module):
    def __init__(self, observation_size: int, action_count: int, hidden_size: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, action_count)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.shared(observations)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


def encode_observation(state: ObservableState) -> list[float]:
    """Encode only externally observable control features into a bounded vector."""
    constraints = state.active_constraints
    max_calls = max(1, int(constraints.get("max_permitted_calls", 1)))
    timeout = max(1e-6, float(constraints.get("timeout_seconds", 30.0)))
    max_tokens = constraints.get("max_cumulative_tokens")
    token_record = state.cumulative_token_usage
    response = state.latest_model_response
    evaluation = state.latest_evaluation

    response_length = len(response.content) if response is not None else 0
    latency_ms = response.latency_ms if response is not None else 0.0
    total_tokens = token_record.total_tokens or 0
    token_ratio = (
        min(1.0, max(0.0, total_tokens / max(1, int(max_tokens))))
        if max_tokens is not None
        else 0.0
    )
    remaining_token_ratio = (
        min(1.0, max(0.0, state.remaining_token_budget / max(1, int(max_tokens))))
        if state.remaining_token_budget is not None and max_tokens is not None
        else 0.0
    )
    score = evaluation.score if evaluation is not None and evaluation.score is not None else 0.0

    values = [
        min(1.0, max(0.0, state.step / max(1, int(constraints.get("max_loop_iterations", 5))))),
        min(1.0, max(0.0, state.total_calls_made / max_calls)),
        min(1.0, max(0.0, state.remaining_call_budget / max_calls)),
        min(1.0, max(0.0, state.elapsed_time_seconds / timeout)),
        1.0 if response is not None else 0.0,
        min(1.0, max(-1.0, float(score))),
        1.0 if evaluation is not None and evaluation.accepted else 0.0,
        min(1.0, response_length / 4000.0),
        min(1.0, max(0.0, float(latency_ms) / (timeout * 1000.0))),
        token_ratio,
        1.0 if token_record.is_unknown else 0.0,
        remaining_token_ratio,
    ]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("ObservableState produced a non-finite policy feature")
    return values


def legal_action_mask(state: ObservableState) -> tuple[bool, bool, bool]:
    """Return legal actions in CALL_MODEL, ACCEPT_RESPONSE, REJECT_REQUEST order."""
    constraints = state.active_constraints
    max_calls = int(constraints.get("max_permitted_calls", 1))
    allowed_models = constraints.get("allowed_models", [])
    token_ceiling_active = constraints.get("max_cumulative_tokens") is not None
    unknown_usage_blocks_call = token_ceiling_active and state.cumulative_token_usage.is_unknown
    no_token_budget_left = (
        state.remaining_token_budget is not None and state.remaining_token_budget <= 0
    )
    evaluator_already_accepted = (
        state.latest_evaluation is not None and state.latest_evaluation.accepted
    )
    call_legal = (
        state.total_calls_made < max_calls
        and bool(allowed_models)
        and not unknown_usage_blocks_call
        and not no_token_budget_left
        and not evaluator_already_accepted
    )
    accept_legal = (
        state.latest_model_response is not None
        and state.latest_evaluation is not None
        and state.latest_evaluation.accepted
    )
    return (call_legal, accept_legal, True)


class PPOPolicy(PolicyEngine):
    """PPO policy implementing Cranium's existing PolicyEngine interface.

    The initial experiment learns only the three high-level actions. Model
    choice, prompt strategy and generation parameters remain fixed.
    """

    def __init__(
        self,
        default_model: str = "mock-model",
        temperature: float | None = 0.7,
        max_tokens: int = 1024,
        config: PPOConfig | None = None,
        seed: int | None = None,
        device: str | torch.device = "cpu",
        collect_rollouts: bool = True,
    ) -> None:
        if not default_model.strip():
            raise ValueError("default_model must be non-empty")
        if temperature is not None and (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or not 0.0 <= float(temperature) <= 2.0
        ):
            raise ValueError("temperature must be None or finite and between 0 and 2")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if seed is not None:
            torch.manual_seed(seed)
        self.default_model = default_model
        self.temperature = None if temperature is None else float(temperature)
        self.max_tokens = int(max_tokens)
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.network = _ActorCritic(OBSERVATION_SIZE, ACTION_COUNT, self.config.hidden_size).to(
            self.device
        )
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate)
        self.training = True
        self.collect_rollouts = collect_rollouts
        self._pending_episode: list[dict[str, Any]] = []
        self._pending_episode_request_id: str | None = None
        self.completed_episodes: list[list[dict[str, Any]]] = []
        self.training_steps = 0

    @property
    def policy_id(self) -> str:
        return "ppo-discrete-executive-control"

    @property
    def policy_version(self) -> str:
        return "0.1.0-experimental"

    def set_training(self, training: bool, collect_rollouts: bool | None = None) -> None:
        self.training = bool(training)
        if collect_rollouts is not None:
            self.collect_rollouts = bool(collect_rollouts)
        self.network.train(self.training)

    def select_action(self, state: ObservableState) -> ControlDecision:
        features = encode_observation(state)
        mask_values = legal_action_mask(state)
        observation = torch.tensor(features, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask = torch.tensor(mask_values, dtype=torch.bool, device=self.device)
        self.network.eval()
        with torch.no_grad():
            logits, value = self.network(observation)
            distribution = Categorical(logits=logits.squeeze(0).masked_fill(~mask, -1e9))
            if self.training:
                action_tensor = distribution.sample()
            else:
                action_tensor = torch.argmax(distribution.logits)
            log_probability = distribution.log_prob(action_tensor)

        action_index = int(action_tensor.item())
        action = _INDEX_TO_ACTION[action_index]
        if self.training and self.collect_rollouts:
            if self._pending_episode_request_id is None:
                self._pending_episode_request_id = state.request_id
            elif self._pending_episode_request_id != state.request_id:
                raise RuntimeError(
                    "A PPO rollout is still open for another request. Finish or discard "
                    "the prior episode before selecting actions for a new request."
                )
            self._pending_episode.append(
                {
                    "observation": features,
                    "action": action_index,
                    "log_probability": float(log_probability.item()),
                    "value": float(value.item()),
                    "mask": list(mask_values),
                }
            )

        metadata = {
            "policy": self.policy_id,
            "policy_version": self.policy_version,
            "action_index": action_index,
            "action_probabilities": [
                float(probability) for probability in distribution.probs.squeeze(0).cpu().tolist()
            ],
        }
        if action == ControlAction.CALL_MODEL:
            constraints = state.active_constraints
            allowed_models = constraints.get("allowed_models", [])
            model_id = allowed_models[0] if allowed_models else self.default_model
            timeout = float(constraints.get("timeout_seconds", 30.0))
            return ControlDecision(
                action=action,
                model_request=OutgoingModelRequest(
                    call_id=f"call-{uuid.uuid4().hex[:10]}",
                    request_id=state.request_id,
                    model_id=model_id,
                    prompt=state.current_prompt,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout_seconds=timeout,
                    metadata={"policy_id": self.policy_id},
                ),
                decision_metadata=metadata,
            )
        if action == ControlAction.ACCEPT_RESPONSE:
            # The legal-action mask guarantees an accepted response is present.
            assert state.latest_model_response is not None
            return ControlDecision(
                action=action,
                final_output=state.latest_model_response.content,
                decision_metadata=metadata,
            )
        return ControlDecision(
            action=ControlAction.REJECT_REQUEST,
            rejection_reason="PPO policy selected request termination.",
            decision_metadata=metadata,
        )

    def finish_episode(self, terminal_reward: float, *, request_id: str | None = None) -> None:
        """Store a completed current-policy episode with a terminal-only reward.

        ``request_id`` is optional for compatibility with the synthetic simulator.
        New outcome-driven integrations should always supply it.
        """
        if not math.isfinite(terminal_reward):
            raise ValueError("terminal_reward must be finite")
        if request_id is not None and self._pending_episode_request_id not in (None, request_id):
            raise ValueError("Reward request_id does not match the pending PPO rollout")
        if not self.collect_rollouts:
            self._pending_episode.clear()
            self._pending_episode_request_id = None
            return
        if self._pending_episode:
            episode = [dict(item, reward=0.0) for item in self._pending_episode]
            episode[-1]["reward"] = float(terminal_reward)
            self.completed_episodes.append(episode)
        self._pending_episode.clear()
        self._pending_episode_request_id = None

    def finish_episode_from_reward_vector(
        self,
        reward_vector: RewardVector,
        weights: RewardWeights,
        *,
        request_id: str,
    ) -> float:
        """Scalarize independent episode evidence and finish its live PPO rollout.

        This method accepts only an eligible RewardVector and explicit experiment
        weights. It binds the reward to the request whose on-policy rollout is
        currently pending. It does not replay persisted/historical trajectories.
        """
        if not isinstance(reward_vector, RewardVector):
            raise TypeError("reward_vector must be a RewardVector")
        if not isinstance(weights, RewardWeights):
            raise TypeError("weights must be an explicit RewardWeights instance")
        if self._pending_episode_request_id != request_id:
            raise ValueError("No pending PPO rollout matches the supplied request_id")
        if reward_vector.request_id != request_id:
            raise ValueError("RewardVector request_id does not match the pending PPO rollout")
        terminal_reward = reward_vector.scalarize(weights)
        self.finish_episode(terminal_reward, request_id=request_id)
        return terminal_reward

    def discard_pending_episode(self, *, request_id: str) -> None:
        """Discard an unlabelled or invalid current rollout without training on it."""
        if self._pending_episode_request_id not in (None, request_id):
            raise ValueError("Cannot discard a PPO rollout belonging to another request")
        self._pending_episode.clear()
        self._pending_episode_request_id = None

    def save(self, path: str | Path) -> None:
        """Save network weights and reproducibility metadata atomically."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "default_model": self.default_model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "config": asdict(self.config),
            "training_steps": self.training_steps,
            "state_dict": self.network.state_dict(),
        }
        handle, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
        os.close(handle)
        try:
            torch.save(payload, temporary_name)
            os.replace(temporary_name, target)
        except Exception:
            Path(temporary_name).unlink(missing_ok=True)
            raise

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        collect_rollouts: bool = False,
    ) -> PPOPolicy:
        payload = torch.load(path, map_location=device, weights_only=True)
        if (
            not isinstance(payload, dict)
            or payload.get("policy_id") != "ppo-discrete-executive-control"
        ):
            raise ValueError("Invalid Cranium PPO checkpoint")
        policy = cls(
            default_model=payload["default_model"],
            temperature=payload["temperature"],
            max_tokens=payload["max_tokens"],
            config=PPOConfig(**payload["config"]),
            device=device,
            collect_rollouts=collect_rollouts,
        )
        policy.network.load_state_dict(payload["state_dict"])
        policy.training_steps = int(payload.get("training_steps", 0))
        policy.set_training(False, collect_rollouts=collect_rollouts)
        return policy


class PPOTrainer:
    """Clipped-surrogate PPO optimizer for collected Cranium episodes."""

    def __init__(self, config: PPOConfig | None = None) -> None:
        self.config = config or PPOConfig()

    def update(self, policy: PPOPolicy) -> dict[str, float]:
        episodes = policy.completed_episodes
        if not episodes:
            return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        observations: list[list[float]] = []
        actions: list[int] = []
        old_log_probs: list[float] = []
        old_values: list[float] = []
        masks: list[list[bool]] = []
        advantages: list[float] = []
        returns: list[float] = []

        for episode in episodes:
            episode_advantages = [0.0] * len(episode)
            episode_returns = [0.0] * len(episode)
            gae = 0.0
            next_value = 0.0
            for index in reversed(range(len(episode))):
                item = episode[index]
                delta = (
                    float(item["reward"]) + self.config.gamma * next_value - float(item["value"])
                )
                gae = delta + self.config.gamma * self.config.gae_lambda * gae
                episode_advantages[index] = gae
                episode_returns[index] = gae + float(item["value"])
                next_value = float(item["value"])
            for index, item in enumerate(episode):
                observations.append(item["observation"])
                actions.append(item["action"])
                old_log_probs.append(item["log_probability"])
                old_values.append(item["value"])
                masks.append(item["mask"])
                advantages.append(episode_advantages[index])
                returns.append(episode_returns[index])

        device = policy.device
        obs_tensor = torch.tensor(observations, dtype=torch.float32, device=device)
        action_tensor = torch.tensor(actions, dtype=torch.long, device=device)
        old_log_tensor = torch.tensor(old_log_probs, dtype=torch.float32, device=device)
        mask_tensor = torch.tensor(masks, dtype=torch.bool, device=device)
        advantage_tensor = torch.tensor(advantages, dtype=torch.float32, device=device)
        return_tensor = torch.tensor(returns, dtype=torch.float32, device=device)
        if advantage_tensor.numel() > 1:
            advantage_tensor = (advantage_tensor - advantage_tensor.mean()) / (
                advantage_tensor.std(unbiased=False) + 1e-8
            )

        sample_count = len(observations)
        batch_size = min(self.config.minibatch_size, sample_count)
        metric_totals = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        update_count = 0
        policy.network.train(True)
        for _ in range(self.config.update_epochs):
            permutation = torch.randperm(sample_count, device=device)
            for start in range(0, sample_count, batch_size):
                indices = permutation[start : start + batch_size]
                logits, values = policy.network(obs_tensor[indices])
                masked_logits = logits.masked_fill(~mask_tensor[indices], -1e9)
                distribution = Categorical(logits=masked_logits)
                log_probs = distribution.log_prob(action_tensor[indices])
                ratios = torch.exp(log_probs - old_log_tensor[indices])
                batch_advantages = advantage_tensor[indices]
                unclipped = ratios * batch_advantages
                clipped = (
                    torch.clamp(
                        ratios, 1.0 - self.config.clip_epsilon, 1.0 + self.config.clip_epsilon
                    )
                    * batch_advantages
                )
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = torch.nn.functional.mse_loss(values, return_tensor[indices])
                entropy = distribution.entropy().mean()
                loss = (
                    policy_loss
                    + self.config.value_coefficient * value_loss
                    - self.config.entropy_coefficient * entropy
                )
                policy.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.network.parameters(), self.config.max_gradient_norm)
                policy.optimizer.step()
                metric_totals["loss"] += float(loss.detach().cpu())
                metric_totals["policy_loss"] += float(policy_loss.detach().cpu())
                metric_totals["value_loss"] += float(value_loss.detach().cpu())
                metric_totals["entropy"] += float(entropy.detach().cpu())
                update_count += 1
        policy.training_steps += sample_count
        policy.completed_episodes.clear()
        policy.network.eval()
        return {name: value / max(1, update_count) for name, value in metric_totals.items()}
