from __future__ import annotations

import contextlib
import math
import os
import time
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from torch.distributions import Distribution

from vic_stiffness_rl.gpu_buffer import GPUReplayBuffer
from vic_stiffness_rl.policies import BatchedContinuousCritic

if TYPE_CHECKING:
    import torch as th
    from stable_baselines3.common.buffers import ReplayBuffer
    from stable_baselines3.common.noise import ActionNoise
    from stable_baselines3.common.type_aliases import GymEnv, Schedule
    from stable_baselines3.sac.policies import SACPolicy

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


class FastSAC(SAC):
    """Mathematically equivalent SB3 SAC optimized to eliminate CPU-GPU syncs
    and optional Triton-free HIP/CUDA Graph capture for small MLPs.
    """

    if TYPE_CHECKING:

        def __init__(
            self,
            policy: str | type[SACPolicy],
            env: GymEnv | str,
            learning_rate: float | Schedule = 3e-4,
            buffer_size: int = 1_000_000,
            learning_starts: int = 100,
            batch_size: int = 256,
            tau: float = 0.005,
            gamma: float = 0.99,
            train_freq: int | tuple[int, str] = 1,
            gradient_steps: int = 1,
            action_noise: ActionNoise | None = None,
            replay_buffer_class: type[ReplayBuffer] | None = None,
            replay_buffer_kwargs: dict[str, Any] | None = None,
            optimize_memory_usage: bool = False,
            ent_coef: str | float = "auto",
            target_update_interval: int = 1,
            target_entropy: str | float = "auto",
            use_sde: bool = False,
            sde_sample_freq: int = -1,
            use_sde_at_warmup: bool = False,
            stats_window_size: int = 100,
            tensorboard_log: str | None = None,
            policy_kwargs: dict[str, Any] | None = None,
            verbose: int = 0,
            seed: int | None = None,
            device: th.device | str = "auto",
            _init_setup_model: bool = True,
            *,
            use_hip_graph: bool = True,
            graph_chunk_steps: int = 8,
            compile_mps: bool = True,
        ) -> None: ...
    else:

        def __init__(
            self,
            *args: Any,
            use_hip_graph: bool = True,
            graph_chunk_steps: int = 8,
            compile_mps: bool = True,
            **kwargs: Any,
        ) -> None:
            self._use_hip_graph_requested: bool = use_hip_graph
            self._graph_chunk_steps = max(1, int(graph_chunk_steps))
            self._compile_mps_requested: bool = compile_mps
            self._hip_graph_enabled: bool = False
            self._hip_graph: torch.cuda.CUDAGraph | None = None
            self._captured_signature: tuple[int, int] | None = None

            self._critic_params: list[torch.Tensor] = []
            self._target_params: list[torch.Tensor] = []
            self._bn_stats: list[torch.Tensor] = []
            self._bn_target_stats: list[torch.Tensor] = []

            self._acc_ent_loss: torch.Tensor | None = None
            self._acc_actor_loss: torch.Tensor | None = None
            self._acc_critic_loss: torch.Tensor | None = None
            self._acc_ent_coef: torch.Tensor | None = None

            self._use_fast_squashed_gaussian: bool = False
            self._compiled_actor_sample: Any = None
            self._compiled_target_q: Any = None
            self._compiled_critic_loss: Any = None
            self._compiled_actor_loss: Any = None
            self._mps_warmed_signature: tuple[int, bool, bool, bool, bool] | None = None
            self._mps_warmup_calls: int = 0

            super().__init__(*args, **kwargs)

            Distribution.set_default_validate_args(False)

    def _setup_model(self) -> None:
        if self.device.type == "mps":
            opt_kwargs = dict(self.policy_kwargs.get("optimizer_kwargs") or {})
            opt_class = self.policy_kwargs.get("optimizer_class", torch.optim.Adam)
            if isinstance(opt_class, type) and issubclass(
                opt_class, (torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD)
            ):
                opt_kwargs.setdefault("fused", True)
                self.policy_kwargs = {
                    **self.policy_kwargs,
                    "optimizer_kwargs": opt_kwargs,
                }

        super()._setup_model()

        if (
            self.device.type == "mps"
            and self.ent_coef_optimizer is not None
            and isinstance(
                self.ent_coef_optimizer, (torch.optim.Adam, torch.optim.AdamW)
            )
        ):
            lr = self.ent_coef_optimizer.defaults["lr"]
            self.ent_coef_optimizer = type(self.ent_coef_optimizer)(
                [self.log_ent_coef], lr=lr, fused=True
            )

    def _init_fast_state(self) -> None:
        if self._acc_actor_loss is None:
            self._critic_params = list(self.critic.parameters())
            self._target_params = list(self.critic_target.parameters())
            self._bn_stats = list(self.batch_norm_stats)
            self._bn_target_stats = list(self.batch_norm_stats_target)

            self._acc_ent_loss = torch.zeros(
                (), dtype=torch.float32, device=self.device
            )
            self._acc_actor_loss = torch.zeros(
                (), dtype=torch.float32, device=self.device
            )
            self._acc_critic_loss = torch.zeros(
                (), dtype=torch.float32, device=self.device
            )
            self._acc_ent_coef = torch.zeros(
                (), dtype=torch.float32, device=self.device
            )

            self._use_fast_squashed_gaussian = not self.use_sde and isinstance(
                self.actor.action_dist, SquashedDiagGaussianDistribution
            )

        if (
            self.device.type == "mps"
            and self._compile_mps_requested
            and self._compiled_target_q is None
        ):
            self._compiled_actor_sample = torch.compile(
                self._actor_sample_impl, dynamic=False
            )
            self._compiled_target_q = torch.compile(self._target_q_impl, dynamic=False)
            self._compiled_critic_loss = torch.compile(
                self._critic_loss_impl, dynamic=False
            )
            self._compiled_actor_loss = torch.compile(
                self._actor_loss_impl, dynamic=False
            )

    def _squashed_action_log_prob(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean_actions, log_std, _ = self.actor.get_action_dist_params(obs)
        action_std = torch.exp(log_std)
        gaussian_actions = mean_actions + action_std * torch.randn_like(mean_actions)
        actions = torch.tanh(gaussian_actions)
        var = action_std * action_std
        log_prob_gauss = (
            -0.5 * ((gaussian_actions - mean_actions) ** 2) / var
            - log_std
            - _HALF_LOG_2PI
        ).sum(dim=1)
        squash_eps = float(getattr(self.actor.action_dist, "epsilon", 1e-6))
        log_prob = log_prob_gauss - torch.log(1.0 - actions * actions + squash_eps).sum(
            dim=1
        )
        return actions, log_prob.reshape(-1, 1)

    def _actor_sample_impl(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._use_fast_squashed_gaussian:
            return self._squashed_action_log_prob(obs)
        actions_pi, log_prob = self.actor.action_log_prob(obs)
        return actions_pi, log_prob.reshape(-1, 1)

    def _target_q_impl(
        self,
        next_obs: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        ent_coef: torch.Tensor,
    ) -> torch.Tensor:
        if self._use_fast_squashed_gaussian:
            next_actions, next_log_prob = self._squashed_action_log_prob(next_obs)
        else:
            next_actions, next_log_prob = self.actor.action_log_prob(next_obs)
            next_log_prob = next_log_prob.reshape(-1, 1)

        if isinstance(self.critic_target, BatchedContinuousCritic):
            next_q_values = self.critic_target.forward_stacked(
                next_obs, next_actions
            ).amin(dim=0)
        else:
            next_q_values = torch.cat(self.critic_target(next_obs, next_actions), dim=1)
            next_q_values, _ = torch.min(next_q_values, dim=1, keepdim=True)
        next_q_values = next_q_values - ent_coef * next_log_prob
        return rewards + (1.0 - dones) * self.gamma * next_q_values

    def _critic_loss_impl(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        target_q_values: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(self.critic, BatchedContinuousCritic):
            q_pred = self.critic.forward_stacked(obs, actions)
            return (
                0.5
                * (q_pred - target_q_values.unsqueeze(0))
                .square()
                .mean(dim=(1, 2))
                .sum()
            )
        current_q_values = self.critic(obs, actions)
        losses = torch.stack(
            [
                (current_q - target_q_values).square().mean()
                for current_q in current_q_values
            ]
        )
        return 0.5 * losses.sum()

    def _actor_loss_impl(
        self,
        obs: torch.Tensor,
        actions_pi: torch.Tensor,
        log_prob: torch.Tensor,
        ent_coef: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(self.critic, BatchedContinuousCritic):
            min_qf_pi = self.critic.forward_stacked(obs, actions_pi).amin(dim=0)
        else:
            q_values_pi = torch.cat(self.critic(obs, actions_pi), dim=1)
            min_qf_pi, _ = torch.min(q_values_pi, dim=1, keepdim=True)
        return (ent_coef * log_prob - min_qf_pi).mean()

    def _polyak_update_fused(self) -> None:
        with torch.no_grad():
            torch._foreach_lerp_(self._target_params, self._critic_params, self.tau)
            if self._bn_stats:
                torch._foreach_copy_(self._bn_target_stats, self._bn_stats)

    def _one_gradient_step(
        self,
        batch_size: int,
        zero_set_to_none: bool,
        sync_buffer: bool,
    ) -> None:
        if isinstance(self.replay_buffer, GPUReplayBuffer):
            replay_data = self.replay_buffer.sample(
                batch_size, env=self._vec_normalize_env, sync_state=sync_buffer
            )
        else:
            replay_data = self.replay_buffer.sample(
                batch_size, env=self._vec_normalize_env
            )

        if self.use_sde:
            self.actor.reset_noise(batch_size)

        use_compiled = self._compiled_target_q is not None
        if use_compiled:
            actions_pi, log_prob = self._compiled_actor_sample(replay_data.observations)
        else:
            actions_pi, log_prob = self._actor_sample_impl(replay_data.observations)

        if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
            ent_coef = torch.exp(self.log_ent_coef.detach())
            assert isinstance(self.target_entropy, float)
            ent_coef_loss = -(
                self.log_ent_coef * (log_prob + self.target_entropy).detach()
            ).mean()
            self.ent_coef_optimizer.zero_grad(set_to_none=zero_set_to_none)
            ent_coef_loss.backward()
            self.ent_coef_optimizer.step()
            self._acc_ent_loss.add_(ent_coef_loss.detach())  # type: ignore[union-attr]
        else:
            ent_coef = self.ent_coef_tensor

        self._acc_ent_coef.add_(ent_coef.detach().reshape(()))  # type: ignore[union-attr]

        if use_compiled:
            with torch.no_grad():
                target_q_values = self._compiled_target_q(
                    replay_data.next_observations,
                    replay_data.rewards,
                    replay_data.dones,
                    ent_coef,
                )
            critic_loss = self._compiled_critic_loss(
                replay_data.observations, replay_data.actions, target_q_values
            )
        else:
            with torch.no_grad():
                target_q_values = self._target_q_impl(
                    replay_data.next_observations,
                    replay_data.rewards,
                    replay_data.dones,
                    ent_coef,
                )

            if isinstance(self.critic, BatchedContinuousCritic):
                q_pred = self.critic.forward_stacked(
                    replay_data.observations, replay_data.actions
                )
                critic_loss = (
                    0.5
                    * (q_pred - target_q_values.unsqueeze(0))
                    .square()
                    .mean(dim=(1, 2))
                    .sum()
                )
            else:
                current_q_values = self.critic(
                    replay_data.observations, replay_data.actions
                )
                critic_loss = 0.5 * sum(
                    F.mse_loss(current_q, target_q_values)
                    for current_q in current_q_values
                )

        self.critic.optimizer.zero_grad(set_to_none=zero_set_to_none)
        critic_loss.backward()
        self.critic.optimizer.step()
        self._acc_critic_loss.add_(critic_loss.detach())  # type: ignore[union-attr]

        for p in self._critic_params:
            p.requires_grad_(False)
        try:
            if use_compiled:
                actor_loss = self._compiled_actor_loss(
                    replay_data.observations, actions_pi, log_prob, ent_coef
                )
            else:
                actor_loss = self._actor_loss_impl(
                    replay_data.observations, actions_pi, log_prob, ent_coef
                )

            self.actor.optimizer.zero_grad(set_to_none=zero_set_to_none)
            actor_loss.backward()
        finally:
            for p in self._critic_params:
                p.requires_grad_(True)

        self.actor.optimizer.step()
        self._acc_actor_loss.add_(actor_loss.detach())  # type: ignore[union-attr]

        self._polyak_update_fused()

    def _maybe_capture_hip_graph(self, batch_size: int, gradient_steps: int) -> None:
        chunk_steps = min(gradient_steps, self._graph_chunk_steps)
        signature = (batch_size, chunk_steps)
        if self._hip_graph is not None and self._captured_signature == signature:
            return
        can_capture = (
            self._use_hip_graph_requested
            and self.device.type == "cuda"
            and isinstance(self.replay_buffer, GPUReplayBuffer)
            and not self.use_sde
            and self.target_update_interval == 1
            and gradient_steps >= 1
        )
        if not can_capture:
            self._hip_graph_enabled = False
            return

        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers.append(self.ent_coef_optimizer)
        for opt in optimizers:
            for group in opt.param_groups:
                group["capturable"] = True

        try:
            capture_stream = torch.cuda.Stream(device=self.device)
            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    self._one_gradient_step(
                        batch_size, zero_set_to_none=False, sync_buffer=False
                    )
                self._acc_ent_loss.zero_()  # type: ignore[union-attr]
                self._acc_actor_loss.zero_()  # type: ignore[union-attr]
                self._acc_critic_loss.zero_()  # type: ignore[union-attr]
                self._acc_ent_coef.zero_()  # type: ignore[union-attr]

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                for _ in range(chunk_steps):
                    self._one_gradient_step(
                        batch_size, zero_set_to_none=False, sync_buffer=False
                    )
            torch.cuda.current_stream(self.device).wait_stream(capture_stream)

            self._hip_graph = graph
            self._captured_signature = signature
            self._hip_graph_enabled = True
            print(
                f"[FastSAC] HIP/CUDA Graph captured for "
                f"batch_size={batch_size}, gradient_steps={chunk_steps}."
            )
        except Exception as exc:
            self._hip_graph = None
            self._hip_graph_enabled = False
            print(
                f"[FastSAC] Graph capture unavailable ({exc}); "
                "using sync-free eager loop."
            )

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        profile_mode = os.environ.get("PROFILE_FASTSAC") == "1"
        if profile_mode:
            self._prof_train(gradient_steps, batch_size)
            return

        self.policy.set_training_mode(True)
        self._init_fast_state()

        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers.append(self.ent_coef_optimizer)
        self._update_learning_rate(optimizers)

        if isinstance(self.replay_buffer, GPUReplayBuffer):
            self.replay_buffer.sync_runtime_state(self._vec_normalize_env)

        self._maybe_capture_hip_graph(batch_size, gradient_steps)

        self._acc_ent_loss.zero_()  # type: ignore[union-attr]
        self._acc_actor_loss.zero_()  # type: ignore[union-attr]
        self._acc_critic_loss.zero_()  # type: ignore[union-attr]
        self._acc_ent_coef.zero_()  # type: ignore[union-attr]

        env = self._vec_normalize_env
        mps_sig = (
            batch_size,
            bool(env is not None and env.norm_obs),
            bool(env is not None and env.norm_reward),
            self.ent_coef_optimizer is not None,
            self.use_sde,
        )
        use_skip_guards = (
            self.device.type == "mps"
            and self._compile_mps_requested
            and self._mps_warmed_signature == mps_sig
            and self._mps_warmup_calls >= 2
            and hasattr(torch.compiler, "set_stance")
        )
        stance_ctx = (
            torch.compiler.set_stance("default", skip_guard_eval_unsafe=True)
            if use_skip_guards
            else contextlib.nullcontext()
        )

        if (
            self._hip_graph_enabled
            and self._hip_graph is not None
            and self._captured_signature is not None
        ):
            chunk_steps = self._captured_signature[1]
            n_replays, remainder = divmod(gradient_steps, chunk_steps)
            for _ in range(n_replays):
                self._hip_graph.replay()
            for _ in range(remainder):
                self._one_gradient_step(
                    batch_size, zero_set_to_none=False, sync_buffer=False
                )
        else:
            with stance_ctx:
                for gradient_step in range(gradient_steps):
                    self._one_gradient_step(
                        batch_size, zero_set_to_none=True, sync_buffer=False
                    )
                    if (
                        self.target_update_interval > 1
                        and gradient_step % self.target_update_interval == 0
                    ):
                        self._polyak_update_fused()

        if self.device.type == "mps" and self._compile_mps_requested:
            if self._mps_warmed_signature != mps_sig:
                self._mps_warmed_signature = mps_sig
                self._mps_warmup_calls = 1
            else:
                self._mps_warmup_calls += 1

        self._n_updates += gradient_steps

        inv_steps = 1.0 / max(gradient_steps, 1)
        ent_coef_val, actor_loss_val, critic_loss_val, ent_loss_val = torch.stack(
            [
                self._acc_ent_coef,  # type: ignore[list-item]
                self._acc_actor_loss,  # type: ignore[list-item]
                self._acc_critic_loss,  # type: ignore[list-item]
                self._acc_ent_loss,  # type: ignore[list-item]
            ]
        ).tolist()

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", ent_coef_val * inv_steps)
        self.logger.record("train/actor_loss", actor_loss_val * inv_steps)
        self.logger.record("train/critic_loss", critic_loss_val * inv_steps)
        if self.ent_coef_optimizer is not None:
            self.logger.record("train/ent_coef_loss", ent_loss_val * inv_steps)

    def _prof_train(
        self, gradient_steps: int, batch_size: int = 64, profile_mode: bool = True
    ) -> None:
        t_train_start = time.perf_counter() if profile_mode else 0.0

        self.policy.set_training_mode(True)
        self._init_fast_state()

        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers.append(self.ent_coef_optimizer)
        self._update_learning_rate(optimizers)

        if isinstance(self.replay_buffer, GPUReplayBuffer):
            self.replay_buffer.sync_runtime_state(self._vec_normalize_env)

        self._maybe_capture_hip_graph(batch_size, gradient_steps)

        self._acc_ent_loss.zero_()  # type: ignore[union-attr]
        self._acc_actor_loss.zero_()  # type: ignore[union-attr]
        self._acc_critic_loss.zero_()  # type: ignore[union-attr]
        self._acc_ent_coef.zero_()  # type: ignore[union-attr]

        do_timing = (
            profile_mode and self.device.type == "mps" and 128 <= self._n_updates < 224
        )
        do_cpu_prof = (
            profile_mode and self.device.type == "mps" and self._n_updates == 256
        )

        if do_timing:
            torch.mps.synchronize()
            t0 = time.perf_counter()

        prof_ctx = (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU],
                record_shapes=False,
                with_stack=False,
            )
            if do_cpu_prof
            else contextlib.nullcontext()
        )

        env = self._vec_normalize_env
        mps_sig = (
            batch_size,
            bool(env is not None and env.norm_obs),
            bool(env is not None and env.norm_reward),
            self.ent_coef_optimizer is not None,
            self.use_sde,
        )
        use_skip_guards = (
            self.device.type == "mps"
            and self._compile_mps_requested
            and self._mps_warmed_signature == mps_sig
            and self._mps_warmup_calls >= 2
            and hasattr(torch.compiler, "set_stance")
        )
        stance_ctx = (
            torch.compiler.set_stance("default", skip_guard_eval_unsafe=True)
            if use_skip_guards
            else contextlib.nullcontext()
        )

        with prof_ctx as prof:
            if (
                self._hip_graph_enabled
                and self._hip_graph is not None
                and self._captured_signature is not None
            ):
                chunk_steps = self._captured_signature[1]
                n_replays, remainder = divmod(gradient_steps, chunk_steps)
                for _ in range(n_replays):
                    self._hip_graph.replay()
                for _ in range(remainder):
                    self._one_gradient_step(
                        batch_size, zero_set_to_none=False, sync_buffer=False
                    )
            else:
                with stance_ctx:
                    for gradient_step in range(gradient_steps):
                        self._one_gradient_step(
                            batch_size, zero_set_to_none=True, sync_buffer=False
                        )
                        if (
                            self.target_update_interval > 1
                            and gradient_step % self.target_update_interval == 0
                        ):
                            self._polyak_update_fused()

            if self.device.type == "mps" and self._compile_mps_requested:
                if self._mps_warmed_signature != mps_sig:
                    self._mps_warmed_signature = mps_sig
                    self._mps_warmup_calls = 1
                else:
                    self._mps_warmup_calls += 1

            if do_timing:
                t_dispatched = time.perf_counter()

            self._n_updates += gradient_steps

            inv_steps = 1.0 / max(gradient_steps, 1)
            ent_coef_val, actor_loss_val, critic_loss_val, ent_loss_val = torch.stack(
                [
                    self._acc_ent_coef,  # type: ignore[list-item]
                    self._acc_actor_loss,  # type: ignore[list-item]
                    self._acc_critic_loss,  # type: ignore[list-item]
                    self._acc_ent_loss,  # type: ignore[list-item]
                ]
            ).tolist()

            if do_timing:
                t1 = time.perf_counter()
                dispatch_ms = (t_dispatched - t0) * 1e3
                gpu_wait_ms = (t1 - t_dispatched) * 1e3
                total_ms = (t1 - t0) * 1e3
                print(
                    f"[Profile n_updates={self._n_updates}] "
                    f"total={total_ms:.2f}ms ({total_ms / gradient_steps:.3f}ms/step) | "
                    f"cpu_dispatch={dispatch_ms:.2f}ms | gpu_tail_wait={gpu_wait_ms:.2f}ms"
                )

        if do_cpu_prof and prof is not None:
            print(
                prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25)
            )
            prof.export_chrome_trace("fastsac_cpu_trace.json")
            print(
                "[Profile] Wrote fastsac_cpu_trace.json (open in https://ui.perfetto.dev)"
            )

        if profile_mode:
            self._prof_train_time = getattr(self, "_prof_train_time", 0.0) + (
                time.perf_counter() - t_train_start
            )
            if self._n_updates in (320, 7008):
                print(
                    f"[Profile cumulative] n_updates={self._n_updates}, "
                    f"train_wall={self._prof_train_time:.2f}s"
                )

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", ent_coef_val * inv_steps)
        self.logger.record("train/actor_loss", actor_loss_val * inv_steps)
        self.logger.record("train/critic_loss", critic_loss_val * inv_steps)
        if self.ent_coef_optimizer is not None:
            self.logger.record("train/ent_coef_loss", ent_loss_val * inv_steps)

    def _excluded_save_params(self) -> list[str]:
        return [
            *super()._excluded_save_params(),
            "_hip_graph",
            "_hip_graph_enabled",
            "_captured_signature",
            "_critic_params",
            "_target_params",
            "_bn_stats",
            "_bn_target_stats",
            "_acc_ent_loss",
            "_acc_actor_loss",
            "_acc_critic_loss",
            "_acc_ent_coef",
            "_compiled_actor_sample",
            "_compiled_target_q",
            "_compiled_critic_loss",
            "_compiled_actor_loss",
            "_mps_warmed_signature",
            "_mps_warmup_calls",
            "_prof_train_time",
        ]
