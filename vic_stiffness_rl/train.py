from __future__ import annotations

import os
from datetime import datetime

for _var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "1")
import argparse
from dataclasses import replace
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
    CallbackList,
    EvalCallback,
    LogEveryNTimesteps,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from vic_stiffness_rl.callbacks import VICMetricsCallback
from vic_stiffness_rl.config import ExperimentConfig, StiffnessType, TaskType
from vic_stiffness_rl.envs import make_env
from vic_stiffness_rl.fast_sac import FastSAC
from vic_stiffness_rl.gpu_buffer import GPUReplayBuffer
from vic_stiffness_rl.policies import BatchedLayerNormSACPolicy, LayerNormSACPolicy


def build_vec_env(
    cfg: ExperimentConfig,
    tilt_range_deg: tuple[float, float] | None = None,
    n_envs: int = 1,
    seed: int = 42,
    training: bool = True,
):

    def _init_env(rank: int):
        def _thunk():
            env = make_env(cfg, tilt_range_deg=tilt_range_deg)
            env.reset(seed=seed + rank)
            return Monitor(env)

        return _thunk

    env_fns = [_init_env(i) for i in range(n_envs)]
    vec_env = (
        SubprocVecEnv(env_fns, start_method="spawn")
        if n_envs > 1
        else DummyVecEnv(env_fns)
    )
    if cfg.sac.normalize_obs:
        vec_env = VecNormalize(
            vec_env,
            norm_obs=True,
            norm_reward=False,
            clip_obs=10.0,
            training=training,
        )
    return vec_env


def train(cfg: ExperimentConfig) -> Path:
    run_name = f"{cfg.task.task_name}_{cfg.stiffness.representation}_seed{cfg.sac.seed}"
    run_dir = Path(cfg.output_dir) / run_name

    if run_dir.exists():
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = run_dir.with_stem(f"{run_dir.stem}_{timestamp}")

    run_dir.mkdir(parents=True, exist_ok=True)

    gpu_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[Train] Run: {run_name} | PyTorch Device: {gpu_info}")

    torch.set_num_threads(1)

    train_env = build_vec_env(
        cfg,
        tilt_range_deg=cfg.task.train_tilt_range_deg,
        n_envs=cfg.sac.n_envs,
        seed=cfg.sac.seed,
        training=True,
    )
    eval_env = build_vec_env(
        cfg,
        tilt_range_deg=cfg.task.eval_unseen_tilt_range_deg,
        n_envs=6,
        seed=cfg.sac.seed + 10_000,
        training=False,
    )

    model = FastSAC(
        policy=BatchedLayerNormSACPolicy,
        env=train_env,
        learning_rate=cfg.sac.learning_rate,
        buffer_size=cfg.sac.buffer_size,
        learning_starts=cfg.sac.learning_starts,
        batch_size=cfg.sac.batch_size,
        tau=cfg.sac.tau,
        gamma=cfg.sac.gamma,
        train_freq=cfg.sac.train_freq,
        gradient_steps=cfg.sac.gradient_steps,
        ent_coef=cfg.sac.ent_coef,
        target_entropy=-0.5 * get_action_dim(train_env.action_space),
        replay_buffer_class=GPUReplayBuffer,
        use_hip_graph=cfg.sac.use_hip_graph,
        graph_chunk_steps=16,
        policy_kwargs={
            "net_arch": list(cfg.sac.net_arch),
            "activation_fn": torch.nn.SiLU,
            "optimizer_class": torch.optim.AdamW,
            "optimizer_kwargs": {"weight_decay": 1e-4, "fused": True},
        },
        tensorboard_log=str(run_dir / "tb"),
        verbose=1,
        seed=cfg.sac.seed,
        device=cfg.sac.device,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(run_dir / "best"),
        log_path=str(run_dir / "eval_logs"),
        eval_freq=max(cfg.sac.eval_freq // max(cfg.sac.n_envs, 1), 1),
        n_eval_episodes=cfg.sac.eval_episodes,
        deterministic=True,
    )
    callbacks = CallbackList(
        [VICMetricsCallback(), eval_cb, LogEveryNTimesteps(n_steps=5_000)]
    )

    model.learn(
        total_timesteps=cfg.sac.total_timesteps, callback=callbacks, log_interval=None
    )
    model.save(str(run_dir / "final_model"))

    if isinstance(train_env, VecNormalize):
        train_env.save(str(run_dir / "vec_normalize.pkl"))

    train_env.close()
    eval_env.close()
    print(f"[Train] Completed. Artifacts saved to {run_dir}")
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SAC variable impedance policy.")
    parser.add_argument(
        "--representation",
        type=str,
        choices=["diagonal", "full_cholesky", "quaternion", "all"],
        default=None,
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["tilted_wiping", "angled_peg_in_hole"],
        default=None,
    )
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    base_cfg = ExperimentConfig()

    if args.task is not None:
        task_val: TaskType = args.task
        base_cfg = replace(base_cfg, task=replace(base_cfg.task, task_name=task_val))
    if args.timesteps is not None:
        base_cfg = replace(
            base_cfg, sac=replace(base_cfg.sac, total_timesteps=args.timesteps)
        )
    if args.seed is not None:
        base_cfg = replace(base_cfg, sac=replace(base_cfg.sac, seed=args.seed))
    if args.output_dir is not None:
        base_cfg = replace(base_cfg, output_dir=args.output_dir)

    reps: list[StiffnessType] = (
        ["quaternion", "full_cholesky", "diagonal"]
        if args.representation == "all"
        else [args.representation or base_cfg.stiffness.representation]
    )

    if (out_path := Path(base_cfg.output_dir)).exists():
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base_cfg.output_dir = str(out_path.with_stem(f"{out_path.stem}_{timestamp}"))

    for i in range(1, 4):
        for rep in reps:
            cfg_run = replace(
                base_cfg,
                stiffness=replace(base_cfg.stiffness, representation=rep),
                sac=replace(base_cfg.sac, seed=base_cfg.sac.seed - i),
            )

            train(cfg_run)
