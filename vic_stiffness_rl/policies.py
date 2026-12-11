from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from stable_baselines3.common.policies import BaseModel, ContinuousCritic
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import PyTorchObs
from stable_baselines3.sac.policies import LOG_STD_MAX, LOG_STD_MIN, Actor, SACPolicy
from torch import nn


def _build_layernorm_mlp(
    input_dim: int,
    output_dim: int,
    net_arch: list[int],
    activation_fn: type[nn.Module],
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev_dim = input_dim
    for hidden_dim in net_arch:
        layers.append(nn.Linear(prev_dim, hidden_dim))
        layers.append(nn.LayerNorm(hidden_dim))
        layers.append(activation_fn())
        prev_dim = hidden_dim
    if output_dim > 0:
        layers.append(nn.Linear(prev_dim, output_dim))
    return nn.Sequential(*layers)


class MergedSquashedActor(Actor):

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not self.use_sde:
            action_dim = get_action_dim(self.action_space)
            last_dim = int(self.mu.in_features)
            self.mu_log_std = nn.Linear(last_dim, 2 * action_dim)
            del self.mu
            del self.log_std

    def get_action_dist_params(
        self, obs: PyTorchObs
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if self.use_sde:
            return super().get_action_dist_params(obs)
        features = self.extract_features(obs, self.features_extractor)
        latent_pi = self.latent_pi(features)
        mean_actions, log_std = self.mu_log_std(latent_pi).chunk(2, dim=-1)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mean_actions, log_std, {}


class BatchedLinear(nn.Module):
    """Batched parallel Linear layers storing contiguous [n_heads, in, out] weights
    so both forward (x @ W) and backward weight-grad (x^T @ dY) keep contiguous RHS
    operands for MPS bmm performance.
    """

    def __init__(self, n_heads: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((n_heads, in_features, out_features)))
        self.bias = nn.Parameter(torch.empty((n_heads, 1, out_features)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features) if self.in_features > 0 else 0.0
        for idx in range(self.n_heads):
            w_tmp = torch.empty((self.out_features, self.in_features))
            nn.init.kaiming_uniform_(w_tmp, a=math.sqrt(5))
            with torch.no_grad():
                self.weight[idx].copy_(w_tmp.t())
                self.bias[idx].uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class BatchedLayerNorm(nn.Module):

    def __init__(self, n_heads: int, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones((n_heads, 1, normalized_shape)))
        self.bias = nn.Parameter(torch.zeros((n_heads, 1, normalized_shape)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            F.layer_norm(x, (self.normalized_shape,), eps=self.eps) * self.weight
            + self.bias
        )


def _build_batched_layernorm_mlp(
    n_heads: int,
    input_dim: int,
    output_dim: int,
    net_arch: list[int],
    activation_fn: type[nn.Module],
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev_dim = input_dim
    for hidden_dim in net_arch:
        layers.append(BatchedLinear(n_heads, prev_dim, hidden_dim))
        layers.append(BatchedLayerNorm(n_heads, hidden_dim))
        layers.append(activation_fn())
        prev_dim = hidden_dim
    if output_dim > 0:
        layers.append(BatchedLinear(n_heads, prev_dim, output_dim))
    return nn.Sequential(*layers)


class BatchedContinuousCritic(ContinuousCritic):

    def __init__(
        self,
        observation_space,
        action_space,
        net_arch: list[int],
        features_extractor: BaseFeaturesExtractor,
        features_dim: int,
        activation_fn: type[nn.Module] = nn.ReLU,
        normalize_images: bool = True,
        n_critics: int = 2,
        share_features_extractor: bool = True,
    ) -> None:
        BaseModel.__init__(
            self,
            observation_space,
            action_space,
            features_extractor=features_extractor,
            normalize_images=normalize_images,
        )
        action_dim = get_action_dim(self.action_space)
        self.share_features_extractor = share_features_extractor
        self.n_critics = n_critics
        self.q_networks = []
        self.net = _build_batched_layernorm_mlp(
            n_heads=n_critics,
            input_dim=features_dim + action_dim,
            output_dim=1,
            net_arch=net_arch,
            activation_fn=activation_fn,
        )

    def forward_stacked(self, obs: PyTorchObs, actions: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(not self.share_features_extractor):
            features = self.extract_features(obs, self.features_extractor)
        qvalue_input = torch.cat([features, actions], dim=1)
        x = qvalue_input.unsqueeze(0).repeat(self.n_critics, 1, 1)
        return self.net(x)

    def forward(
        self, obs: PyTorchObs, actions: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return tuple(self.forward_stacked(obs, actions).unbind(0))

    def q1_forward(self, obs: PyTorchObs, actions: torch.Tensor) -> torch.Tensor:
        return self.forward_stacked(obs, actions)[0]


class LayerNormSACPolicy(SACPolicy):

    def make_actor(
        self, features_extractor: BaseFeaturesExtractor | None = None
    ) -> Actor:
        actor_kwargs = self._update_features_extractor(
            self.actor_kwargs, features_extractor
        )
        actor = Actor(**actor_kwargs)
        actor.latent_pi = _build_layernorm_mlp(
            input_dim=int(actor_kwargs["features_dim"]),
            output_dim=-1,
            net_arch=list(actor_kwargs["net_arch"]),
            activation_fn=actor_kwargs["activation_fn"],
        )
        return actor.to(self.device)

    def make_critic(
        self, features_extractor: BaseFeaturesExtractor | None = None
    ) -> ContinuousCritic:
        critic_kwargs = self._update_features_extractor(
            self.critic_kwargs, features_extractor
        )
        critic = ContinuousCritic(**critic_kwargs)
        input_dim = int(critic_kwargs["features_dim"]) + get_action_dim(
            self.action_space
        )
        net_arch = list(critic_kwargs["net_arch"])
        activation_fn = critic_kwargs["activation_fn"]

        new_q_nets: list[nn.Sequential] = []
        for idx in range(len(critic.q_networks)):
            q_net = _build_layernorm_mlp(
                input_dim=input_dim,
                output_dim=1,
                net_arch=net_arch,
                activation_fn=activation_fn,
            )
            setattr(critic, f"qf{idx}", q_net)
            new_q_nets.append(q_net)
        critic.q_networks = new_q_nets
        return critic.to(self.device)


class BatchedLayerNormSACPolicy(LayerNormSACPolicy):

    def make_actor(
        self, features_extractor: BaseFeaturesExtractor | None = None
    ) -> Actor:
        actor_kwargs = self._update_features_extractor(
            self.actor_kwargs, features_extractor
        )
        actor = MergedSquashedActor(**actor_kwargs)
        actor.latent_pi = _build_layernorm_mlp(
            input_dim=int(actor_kwargs["features_dim"]),
            output_dim=-1,
            net_arch=list(actor_kwargs["net_arch"]),
            activation_fn=actor_kwargs["activation_fn"],
        )
        return actor.to(self.device)

    def make_critic(
        self, features_extractor: BaseFeaturesExtractor | None = None
    ) -> ContinuousCritic:
        critic_kwargs = self._update_features_extractor(
            self.critic_kwargs, features_extractor
        )
        return BatchedContinuousCritic(**critic_kwargs).to(self.device)
