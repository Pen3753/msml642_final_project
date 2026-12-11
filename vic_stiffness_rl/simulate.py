from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco.viewer
import numpy as np

from vic_stiffness_rl.config import ExperimentConfig, StiffnessType, TaskType
from vic_stiffness_rl.envs import make_env
from vic_stiffness_rl.evaluate import load_policy_and_env


def run_interactive(
    cfg: ExperimentConfig,
    run_dir: Path | None,
    tilt_deg: float,
    episodes: int = 3,
) -> None:
    if run_dir is not None:
        model, vec_env = load_policy_and_env(cfg, run_dir, tilt_deg=tilt_deg)
        raw_env = vec_env.envs[0]
    else:
        vec_env = None
        model = None
        raw_env = make_env(cfg, tilt_range_deg=(tilt_deg, tilt_deg))

    with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
        for ep in range(episodes):
            if not viewer.is_running():
                break
            if vec_env is not None:
                obs = vec_env.reset()
            else:
                obs, _ = raw_env.reset(options={"tilt_deg": tilt_deg})
            viewer.sync()

            done = False
            while not done and viewer.is_running():
                t0 = time.perf_counter()
                if model is not None and vec_env is not None:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, dones, infos = vec_env.step(action)
                    done = bool(dones[0])
                    info = infos[0]
                else:
                    action = np.zeros(raw_env.action_dim, dtype=np.float32)
                    obs, _, terminated, truncated, info = raw_env.step(action)
                    done = terminated or truncated

                viewer.sync()
                dt_policy = cfg.controller.sim_dt * cfg.controller.control_decimation
                elapsed = time.perf_counter() - t0
                if elapsed < dt_policy:
                    time.sleep(dt_policy - elapsed)

            print(
                f"[Sim Ep {ep + 1}] tilt={tilt_deg:.1f}° | "
                f"success={info.get('is_success')} | "
                f"peak_force={info.get('episode_peak_force', 0.0):.2f} N | "
                f"pos_err={info.get('pos_error', 0.0):.4f} m"
            )

    if vec_env is not None:
        vec_env.close()
    else:
        raw_env.close()


def _rollout_trace(
    cfg: ExperimentConfig,
    run_dir: Path,
    tilt_deg: float,
    episodes: int,
    seed: int = 42,
) -> list[dict]:
    model, vec_env = load_policy_and_env(cfg, run_dir, tilt_deg=tilt_deg, seed=seed)
    traces: list[dict] = []

    for ep in range(episodes):
        obs = vec_env.reset()
        done = False
        peak_forces, mean_forces, pos_errs = [], [], []
        info: dict = {}

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = vec_env.step(action)
            done = bool(dones[0])
            info = infos[0]
            peak_forces.append(float(info.get("step_peak_force", 0.0)))
            mean_forces.append(float(info.get("step_mean_force", 0.0)))
            pos_errs.append(float(info.get("pos_error", 0.0)))

        ep_summary = {
            "success": bool(info.get("is_success", False)),
            "episode_peak_force": float(info.get("episode_peak_force", 0.0)),
            "pos_error": float(info.get("pos_error", 0.0)),
            "step_peak_force": np.asarray(peak_forces, dtype=np.float64),
            "step_mean_force": np.asarray(mean_forces, dtype=np.float64),
            "pos_errs": np.asarray(pos_errs, dtype=np.float64),
        }
        traces.append(ep_summary)
        print(
            f"[{cfg.stiffness.representation} | Ep {ep + 1}] tilt={tilt_deg:.1f}° | "
            f"success={ep_summary['success']} | "
            f"peak_force={ep_summary['episode_peak_force']:.1f} N | "
            f"pos_err={ep_summary['pos_error']:.4f} m"
        )

    vec_env.close()
    return traces


def generate_demo_plot(
    cfg: ExperimentConfig,
    run_dir: Path,
    compare_run_dir: Path | None,
    compare_rep: StiffnessType,
    tilt_deg: float,
    episodes: int,
    plot_ep: int,
    out_path: Path,
) -> None:
    dt_policy = cfg.controller.sim_dt * cfg.controller.control_decimation
    rep_labels = {
        "quaternion": "Quaternion",
        "full_cholesky": "Cholesky",
        "diagonal": "Diagonal",
    }

    runs_to_plot: list[tuple[str, dict]] = []
    primary_traces = _rollout_trace(cfg, run_dir, tilt_deg, episodes)
    idx = max(0, min(plot_ep - 1, len(primary_traces) - 1))
    runs_to_plot.append((rep_labels[cfg.stiffness.representation], primary_traces[idx]))

    if compare_run_dir is not None:
        cmp_cfg = replace(
            cfg,
            stiffness=replace(cfg.stiffness, representation=compare_rep),
        )
        cmp_traces = _rollout_trace(cmp_cfg, compare_run_dir, tilt_deg, episodes)
        runs_to_plot.append((rep_labels[compare_rep], cmp_traces[idx]))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True)

    for label, tr in runs_to_plot:
        t = (np.arange(len(tr["step_peak_force"])) + 1) * dt_policy
        tag = (
            f"{label} (success={tr['success']}, peak={tr['episode_peak_force']:.1f} N)"
        )
        ax1.plot(t, tr["step_peak_force"], linewidth=1.8, label=tag)
        ax2.plot(t, tr["pos_errs"] * 100.0, linewidth=1.8, label=label)

    ax1.axhline(
        cfg.reward.f_safe,
        color="r",
        linestyle="--",
        linewidth=1.2,
        label=f"F_safe ({cfg.reward.f_safe:.0f} N)",
    )
    ax1.axhline(
        cfg.reward.f_min_wipe,
        color="gray",
        linestyle=":",
        linewidth=1.2,
        label=f"F_min ({cfg.reward.f_min_wipe:.1f} N)",
    )
    ax1.set_ylabel("Step Peak Force (N)")
    ax1.set_title(
        f"Demo Rollout Comparison at {tilt_deg:.1f}° Surface Tilt (Episode {idx + 1})"
    )
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.axhline(
        cfg.reward.success_threshold * 100.0,
        color="g",
        linestyle="--",
        linewidth=1.2,
        label=f"Goal Threshold ({cfg.reward.success_threshold * 100.0:.1f} cm)",
    )
    ax2.set_xlabel("Episode Time (s)")
    ax2.set_ylabel("Goal Position Error (cm)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved demo plot to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate Panda VIC environment.")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--representation",
        type=str,
        choices=["diagonal", "full_cholesky", "quaternion"],
        default="quaternion",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["tilted_wiping", "angled_peg_in_hole"],
        default="tilted_wiping",
    )
    parser.add_argument("--tilt", type=float, default=45.0)
    parser.add_argument("--episodes", type=int, default=3)

    parser.add_argument("--plot-demo", action="store_true")
    parser.add_argument("--compare-run-dir", type=Path, default=None)
    parser.add_argument(
        "--compare-representation",
        type=str,
        choices=["diagonal", "full_cholesky", "quaternion"],
        default="diagonal",
    )
    parser.add_argument("--plot-ep", type=int, default=1)
    parser.add_argument("--plot-out", type=Path, default=Path("fig_demo_60deg.png"))
    args = parser.parse_args()

    rep_val: StiffnessType = args.representation
    cmp_rep_val: StiffnessType = args.compare_representation
    task_val: TaskType = args.task
    cfg = ExperimentConfig()
    cfg = replace(
        cfg,
        stiffness=replace(cfg.stiffness, representation=rep_val),
        task=replace(cfg.task, task_name=task_val),
    )

    if args.plot_demo:
        if args.run_dir is None:
            parser.error("--run-dir is required when --plot-demo is set.")
        generate_demo_plot(
            cfg=cfg,
            run_dir=args.run_dir,
            compare_run_dir=args.compare_run_dir,
            compare_rep=cmp_rep_val,
            tilt_deg=args.tilt,
            episodes=args.episodes,
            plot_ep=args.plot_ep,
            out_path=args.plot_out,
        )
    else:
        run_interactive(cfg, args.run_dir, tilt_deg=args.tilt, episodes=args.episodes)
