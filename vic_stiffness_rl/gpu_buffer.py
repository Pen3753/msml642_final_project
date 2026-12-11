from __future__ import annotations

from typing import Any, override

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.buffers import BaseBuffer, ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.vec_env import VecNormalize


class GPUReplayBuffer(ReplayBuffer):

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        device: torch.device | str = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        compile_mps: bool = True,
    ) -> None:
        if optimize_memory_usage:
            raise ValueError(
                "GPUReplayBuffer does not support optimize_memory_usage=True."
            )

        BaseBuffer.__init__(
            self,
            buffer_size,
            observation_space,
            action_space,
            device,
            n_envs=n_envs,
        )

        self.buffer_size = max(buffer_size // n_envs, 1)

        self.optimize_memory_usage = False
        self.handle_timeout_termination = handle_timeout_termination

        self._gpu_observations = torch.zeros(
            (self.buffer_size, self.n_envs, *self.obs_shape),
            dtype=torch.float32,
            device=self.device,
        )
        self._gpu_next_observations = torch.zeros(
            (self.buffer_size, self.n_envs, *self.obs_shape),
            dtype=torch.float32,
            device=self.device,
        )
        self._gpu_actions = torch.zeros(
            (self.buffer_size, self.n_envs, self.action_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self._gpu_rewards = torch.zeros(
            (self.buffer_size, self.n_envs),
            dtype=torch.float32,
            device=self.device,
        )
        self._gpu_dones = torch.zeros(
            (self.buffer_size, self.n_envs),
            dtype=torch.float32,
            device=self.device,
        )
        self._gpu_timeouts = torch.zeros(
            (self.buffer_size, self.n_envs),
            dtype=torch.float32,
            device=self.device,
        )

        self._cached_obs_count: float = -1.0
        self._obs_mean = torch.zeros(
            self.obs_shape, dtype=torch.float32, device=self.device
        )
        self._obs_inv_std = torch.ones(
            self.obs_shape, dtype=torch.float32, device=self.device
        )

        self._cached_ret_count: float = -1.0
        self._rew_inv_std = torch.ones((), dtype=torch.float32, device=self.device)
        self._upper_bound_t = torch.ones((), dtype=torch.float32, device=self.device)

        total_slots = self.buffer_size * self.n_envs
        self._flat_obs = self._gpu_observations.view(total_slots, *self.obs_shape)
        self._flat_next_obs = self._gpu_next_observations.view(
            total_slots, *self.obs_shape
        )
        self._flat_actions = self._gpu_actions.view(total_slots, self.action_dim)
        self._flat_rewards = self._gpu_rewards.view(total_slots)
        self._flat_dones = self._gpu_dones.view(total_slots)
        self._flat_timeouts = self._gpu_timeouts.view(total_slots)

        self._compiled_sample_mps = (
            torch.compile(self._sample_gpu_mps_impl, dynamic=False)
            if (self.device.type == "mps" and compile_mps)
            else None
        )

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: list[dict[str, Any]],
    ) -> None:
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        next_obs_t = torch.as_tensor(np.asarray(next_obs, dtype=np.float32))
        act_t = torch.as_tensor(
            np.asarray(action, dtype=np.float32).reshape(self.n_envs, self.action_dim)
        )
        rew_t = torch.as_tensor(np.asarray(reward, dtype=np.float32))
        done_t = torch.as_tensor(np.asarray(done, dtype=np.float32))

        self._gpu_observations[self.pos].copy_(obs_t, non_blocking=True)
        self._gpu_next_observations[self.pos].copy_(next_obs_t, non_blocking=True)
        self._gpu_actions[self.pos].copy_(act_t, non_blocking=True)
        self._gpu_rewards[self.pos].copy_(rew_t, non_blocking=True)
        self._gpu_dones[self.pos].copy_(done_t, non_blocking=True)

        if self.handle_timeout_termination:
            timeouts_np = np.array(
                [float(info.get("TimeLimit.truncated", False)) for info in infos],
                dtype=np.float32,
            )
            self._gpu_timeouts[self.pos].copy_(
                torch.as_tensor(timeouts_np), non_blocking=True
            )

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

    def _sample_gpu_mps_impl(
        self,
        batch_size: int,
        norm_obs: bool,
        clip_obs: float,
        norm_reward: bool,
        clip_reward: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u = torch.rand((batch_size,), dtype=torch.float32, device=self.device)
        flat_inds = (
            (u * (self._upper_bound_t * float(self.n_envs)))
            .to(torch.int64)
            .clamp_(max=self.buffer_size * self.n_envs - 1)
        )
        obs = torch.index_select(self._flat_obs, 0, flat_inds)
        next_obs = torch.index_select(self._flat_next_obs, 0, flat_inds)
        if norm_obs:
            obs = torch.clamp(
                (obs - self._obs_mean) * self._obs_inv_std, -clip_obs, clip_obs
            )
            next_obs = torch.clamp(
                (next_obs - self._obs_mean) * self._obs_inv_std, -clip_obs, clip_obs
            )
        actions = torch.index_select(self._flat_actions, 0, flat_inds)
        if self.handle_timeout_termination:
            dones = (
                torch.index_select(self._flat_dones, 0, flat_inds)
                * (1.0 - torch.index_select(self._flat_timeouts, 0, flat_inds))
            ).unsqueeze(-1)
        else:
            dones = torch.index_select(self._flat_dones, 0, flat_inds).unsqueeze(-1)
        rewards = torch.index_select(self._flat_rewards, 0, flat_inds)
        if norm_reward:
            rewards = torch.clamp(
                rewards * self._rew_inv_std, -clip_reward, clip_reward
            )
        rewards = rewards.unsqueeze(-1)
        return obs, actions, next_obs, dones, rewards

    @override
    def sample(
        self,
        batch_size: int,
        env: VecNormalize | None = None,
        sync_state: bool = True,
    ) -> ReplayBufferSamples:
        if sync_state:
            self.sync_runtime_state(env)
        if self._compiled_sample_mps is not None:
            norm_obs = bool(env is not None and env.norm_obs)
            clip_obs = float(env.clip_obs) if env is not None else 0.0
            norm_reward = bool(env is not None and env.norm_reward)
            clip_reward = float(env.clip_reward) if env is not None else 0.0
            obs, actions, next_obs, dones, rewards = self._compiled_sample_mps(
                batch_size, norm_obs, clip_obs, norm_reward, clip_reward
            )
            return ReplayBufferSamples(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                dones=dones,
                rewards=rewards,
            )

        u = torch.rand((batch_size,), dtype=torch.float32, device=self.device)
        flat_inds = (
            (u * (self._upper_bound_t * float(self.n_envs)))
            .to(torch.int64)
            .clamp_(max=self.buffer_size * self.n_envs - 1)
        )
        return self._sample_gpu(flat_inds, env=env)

    def _normalize_obs_gpu(
        self, obs: torch.Tensor, env: VecNormalize | None
    ) -> torch.Tensor:
        if env is None or not env.norm_obs:
            return obs
        return torch.clamp(
            (obs - self._obs_mean) * self._obs_inv_std,
            -env.clip_obs,
            env.clip_obs,
        )

    def _normalize_reward_gpu(
        self, rewards: torch.Tensor, env: VecNormalize | None
    ) -> torch.Tensor:
        if env is None or not env.norm_reward:
            return rewards
        return torch.clamp(
            rewards * self._rew_inv_std, -env.clip_reward, env.clip_reward
        )

    def _sample_gpu(
        self, flat_inds: torch.Tensor, env: VecNormalize | None = None
    ) -> ReplayBufferSamples:
        obs = self._normalize_obs_gpu(
            torch.index_select(self._flat_obs, 0, flat_inds), env
        )
        next_obs = self._normalize_obs_gpu(
            torch.index_select(self._flat_next_obs, 0, flat_inds), env
        )
        actions = torch.index_select(self._flat_actions, 0, flat_inds)
        if self.handle_timeout_termination:
            dones = (
                torch.index_select(self._flat_dones, 0, flat_inds)
                * (1.0 - torch.index_select(self._flat_timeouts, 0, flat_inds))
            ).unsqueeze(-1)
        else:
            dones = torch.index_select(self._flat_dones, 0, flat_inds).unsqueeze(-1)
        rewards = self._normalize_reward_gpu(
            torch.index_select(self._flat_rewards, 0, flat_inds), env
        ).unsqueeze(-1)

        return ReplayBufferSamples(
            observations=obs,
            actions=actions,
            next_observations=next_obs,
            dones=dones,
            rewards=rewards,
        )

    def sync_runtime_state(self, env: VecNormalize | None) -> None:
        upper_bound = self.buffer_size if self.full else self.pos
        self._upper_bound_t.fill_(float(max(upper_bound, 1)))

        if env is None:
            return
        if env.norm_obs:
            count = float(env.obs_rms.count)
            if count != self._cached_obs_count:
                self._obs_mean.copy_(
                    torch.as_tensor(env.obs_rms.mean, dtype=torch.float32),
                    non_blocking=True,
                )
                self._obs_inv_std.copy_(
                    torch.as_tensor(env.obs_rms.var, dtype=torch.float32),
                    non_blocking=True,
                ).add_(env.epsilon).rsqrt_()
                self._cached_obs_count = count
        if env.norm_reward:
            count = float(env.ret_rms.count)
            if count != self._cached_ret_count:
                self._rew_inv_std.copy_(
                    torch.as_tensor(env.ret_rms.var, dtype=torch.float32),
                    non_blocking=True,
                ).add_(env.epsilon).rsqrt_()
                self._cached_ret_count = count
