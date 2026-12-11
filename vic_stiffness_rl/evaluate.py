from __future__ import annotations

import argparse
import contextlib
import io
import json
import statistics
import zipfile
from dataclasses import replace
from itertools import chain
from pathlib import Path
from typing import IO, Any, Literal

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from vic_stiffness_rl.config import ExperimentConfig, StiffnessType, TaskType
from vic_stiffness_rl.envs import make_env


@contextlib.contextmanager
def _bytesio_zip_pth_reader():
    orig_open = zipfile.ZipFile.open

    def _safe_open(
        self: zipfile.ZipFile,
        name: str | zipfile.ZipInfo,
        mode: Literal["r", "w"] = "r",
        pwd: bytes | None = None,
        *,
        force_zip64: bool = False,
    ) -> IO[bytes]:
        fname = name.filename if isinstance(name, zipfile.ZipInfo) else name
        if mode == "r" and fname.endswith(".pth"):
            with orig_open(self, name, "r", pwd=pwd) as fp:
                return io.BytesIO(fp.read())
        return orig_open(
            self,
            name,
            mode=mode,
            pwd=pwd,
            force_zip64=force_zip64,  # type: ignore[arg-type]
        )

    zipfile.ZipFile.open = _safe_open  # type: ignore[method-assign]
    try:
        yield
    finally:
        zipfile.ZipFile.open = orig_open  # type: ignore[method-assign]


def _make_eval_thunk(
    cfg: ExperimentConfig, tilt_range_deg: tuple[float, float], seed: int
):
    def _thunk():
        env = make_env(cfg, tilt_range_deg=tilt_range_deg)
        env.reset(seed=seed)
        return env

    return _thunk


def load_policy_and_env(
    cfg: ExperimentConfig,
    run_dir: Path,
    tilt_deg: float = 0.0,
    n_envs: int = 1,
    seed: int = 42,
    tilt_range_deg: tuple[float, float] | None = None,
):
    resolved_range = (
        tilt_range_deg if tilt_range_deg is not None else (tilt_deg, tilt_deg)
    )
    env_fns = [_make_eval_thunk(cfg, resolved_range, seed + i) for i in range(n_envs)]
    vec_env = (
        SubprocVecEnv(env_fns, start_method="spawn")
        if n_envs > 1
        else DummyVecEnv(env_fns)
    )

    norm_path = run_dir / "vec_normalize.pkl"
    if cfg.sac.normalize_obs and norm_path.exists():
        vec_env = VecNormalize.load(str(norm_path), vec_env)
        vec_env.training = False
        vec_env.norm_reward = False

    model_path = run_dir / "final_model.zip"
    with _bytesio_zip_pth_reader():
        model = SAC.load(str(model_path), env=vec_env, device=cfg.sac.device)
    return model, vec_env


def _run_eval_episodes(
    cfg: ExperimentConfig,
    run_dir: Path,
    tilt_range_deg: tuple[float, float],
    total_episodes: int,
    n_envs: int,
    seed: int,
) -> dict[str, Any]:
    f_min = cfg.reward.f_min_wipe if cfg.task.task_name == "tilted_wiping" else 0.0
    f_safe = cfg.reward.f_safe
    active_envs = max(1, min(n_envs, total_episodes))

    base_quota, rem = divmod(total_episodes, active_envs)
    target_counts = [base_quota + (1 if i < rem else 0) for i in range(active_envs)]

    model, vec_env = load_policy_and_env(
        cfg,
        run_dir,
        n_envs=active_envs,
        seed=seed,
        tilt_range_deg=tilt_range_deg,
    )

    completed_counts = [0] * active_envs
    ep_returns_cur = np.zeros(active_envs, dtype=np.float64)
    ep_steps_cur = np.zeros(active_envs, dtype=np.int64)
    ep_any_contact_cur = np.zeros(active_envs, dtype=np.int64)
    ep_safe_contact_cur = np.zeros(active_envs, dtype=np.int64)

    ep_tilts_deg: list[float] = []
    ep_returns: list[float] = []
    ep_peak_forces: list[float] = []
    ep_successes: list[float] = []
    ep_pos_errs: list[float] = []
    ep_any_contact_pcts: list[float] = []
    ep_safe_contact_pcts: list[float] = []
    ep_full_wipe: list[bool] = []
    ep_step_mean_forces: list[list[float]] = []
    ep_step_peak_forces: list[list[float]] = []

    ep_mean_force_cur: list[list[float]] = [[] for _ in range(active_envs)]
    ep_peak_force_cur: list[list[float]] = [[] for _ in range(active_envs)]

    obs = vec_env.reset()
    while any(completed_counts[i] < target_counts[i] for i in range(active_envs)):
        actions, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = vec_env.step(actions)

        for i in range(active_envs):
            if completed_counts[i] >= target_counts[i]:
                continue

            info = infos[i]
            ep_returns_cur[i] += float(rewards[i])
            ep_steps_cur[i] += 1

            step_mean_f = float(info.get("step_mean_force", 0.0))
            step_peak_f = float(info.get("step_peak_force", 0.0))
            ep_mean_force_cur[i].append(step_mean_f)
            ep_peak_force_cur[i].append(step_peak_f)

            if step_mean_f >= 3.5:
                ep_any_contact_cur[i] += 1
            if step_mean_f >= f_min and step_peak_f <= f_safe:
                ep_safe_contact_cur[i] += 1

            if dones[i]:
                steps = max(int(ep_steps_cur[i]), 1)
                ep_tilts_deg.append(float(info.get("tilt_angle_deg", np.nan)))
                ep_returns.append(float(ep_returns_cur[i]))
                ep_peak_forces.append(float(info.get("episode_peak_force", 0.0)))
                ep_successes.append(float(info.get("is_success", False)))
                ep_pos_errs.append(float(info.get("pos_error", 0.0)))
                ep_any_contact_pcts.append(100.0 * ep_any_contact_cur[i] / steps)
                ep_safe_contact_pcts.append(100.0 * ep_safe_contact_cur[i] / steps)
                ep_step_mean_forces.append(ep_mean_force_cur[i])
                ep_step_peak_forces.append(ep_peak_force_cur[i])

                ep_full_wipe.append(
                    bool(
                        ep_any_contact_pcts[-1] >= 95.0
                        and ep_safe_contact_pcts[-1] >= 80.0
                        and bool(info.get("is_success", False))
                        and ep_peak_forces[-1] <= 1.5 * cfg.reward.f_safe
                    )
                )

                completed_counts[i] += 1
                ep_returns_cur[i] = 0.0
                ep_steps_cur[i] = 0
                ep_any_contact_cur[i] = 0
                ep_safe_contact_cur[i] = 0
                ep_mean_force_cur[i] = []
                ep_peak_force_cur[i] = []

    vec_env.close()

    return {
        "tilt_angle_deg": ep_tilts_deg,
        "return": ep_returns,
        "peak_force_N": ep_peak_forces,
        "is_success": ep_successes,
        "final_pos_error_m": ep_pos_errs,
        "contact_pct": ep_any_contact_pcts,
        "safe_contact_pct": ep_safe_contact_pcts,
        "full_wipe": ep_full_wipe,
        "step_mean_forces": ep_step_mean_forces,
        "step_peak_forces": ep_step_peak_forces,
    }


def _summarize_episodes(
    raw: dict[str, Any], indices: list[int] | None = None
) -> dict[str, Any]:
    if indices is None:
        indices = list(range(len(raw["full_wipe"])))
    if not indices:
        return {}

    ep_successes = [raw["is_success"][i] for i in indices]
    ep_any_contact_pcts = [raw["contact_pct"][i] for i in indices]
    ep_safe_contact_pcts = [raw["safe_contact_pct"][i] for i in indices]
    ep_peak_forces = [raw["peak_force_N"][i] for i in indices]
    ep_pos_errs = [raw["final_pos_error_m"][i] for i in indices]
    ep_returns = [raw["return"][i] for i in indices]
    ep_full_wipe = [raw["full_wipe"][i] for i in indices]
    step_mean_flat = list(
        chain.from_iterable(raw["step_mean_forces"][i] for i in indices)
    )
    step_peak_flat = list(
        chain.from_iterable(raw["step_peak_forces"][i] for i in indices)
    )

    return {
        "n_episodes": len(indices),
        "success_rate": float(np.mean(ep_successes)),
        "mean_contact_pct": float(np.mean(ep_any_contact_pcts)),
        "mean_safe_contact_pct": float(np.mean(ep_safe_contact_pcts)),
        "mean_episode_peak_force_N": float(np.mean(ep_peak_forces)),
        "max_episode_peak_force_N": float(np.max(ep_peak_forces)),
        "mean_step_mean_force_N": float(statistics.mean(step_mean_flat)),
        "mean_step_peak_force_N": float(statistics.mean(step_peak_flat)),
        "median_episode_peak_force_N": float(np.median(ep_peak_forces)),
        "quantiles_step_mean_force_N": (
            statistics.quantiles(step_mean_flat) if len(step_mean_flat) >= 2 else []
        ),
        "quantiles_step_peak_force_N": (
            statistics.quantiles(step_peak_flat) if len(step_peak_flat) >= 2 else []
        ),
        "mean_final_pos_error_m": float(np.mean(ep_pos_errs)),
        "mean_return": float(np.mean(ep_returns)),
        "contact_pcts": ep_any_contact_pcts,
        "contact_pcts_above_95thresh_pct": (
            sum(x > 95 for x in ep_any_contact_pcts) / len(ep_any_contact_pcts)
        )
        * 100,
        "full_wipe_pct": (sum(ep_full_wipe) / len(ep_full_wipe)) * 100,
    }


def evaluate_angle_sweep(
    cfg: ExperimentConfig,
    run_dir: Path,
    angles_deg: list[float],
    episodes_per_angle: int = 50,
    n_envs: int = 1,
    seed: int = 42,
) -> dict[str, dict]:
    f_min = cfg.reward.f_min_wipe if cfg.task.task_name == "tilted_wiping" else 0.0
    f_safe = cfg.reward.f_safe
    active_envs = max(1, min(n_envs, episodes_per_angle))

    print(
        f"[Eval-Sweep] Task={cfg.task.task_name} | Rep={cfg.stiffness.representation} | "
        f"Ep per angle={episodes_per_angle} | Workers={active_envs} | "
        f"Force band=[{f_min:.1f}, {f_safe:.1f}] N"
    )

    results: dict[str, dict] = {}
    for angle_idx, angle in enumerate(angles_deg):
        raw = _run_eval_episodes(
            cfg,
            run_dir,
            tilt_range_deg=(angle, angle),
            total_episodes=episodes_per_angle,
            n_envs=active_envs,
            seed=seed + angle_idx * 1000,
        )
        summary = _summarize_episodes(raw)
        results[f"{angle:.1f}deg"] = summary
        print(
            f"[{cfg.stiffness.representation} | {angle:4.1f}°] "
            f"GoalStep={summary['success_rate'] * 100:5.1f}% | "
            f"Contact={summary['mean_contact_pct']:5.1f}% | "
            f"SafeContact={summary['mean_safe_contact_pct']:5.1f}% | "
            f"MeanPeakF={summary['mean_episode_peak_force_N']:6.2f} N | "
            f"Err={summary['mean_final_pos_error_m'] * 100:5.2f} cm | "
            f"FullWipe={summary['full_wipe_pct']:5.1f}%"
        )
    return results


def evaluate_tilt_range(
    cfg: ExperimentConfig,
    run_dir: Path,
    tilt_range_deg: tuple[float, float],
    total_episodes: int = 350,
    n_envs: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    f_min = cfg.reward.f_min_wipe if cfg.task.task_name == "tilted_wiping" else 0.0
    f_safe = cfg.reward.f_safe
    active_envs = max(1, min(n_envs, total_episodes))

    print(
        f"[Eval-Range] Task={cfg.task.task_name} | Rep={cfg.stiffness.representation} | "
        f"Range=[{tilt_range_deg[0]:.1f}°, {tilt_range_deg[1]:.1f}°] | "
        f"Episodes={total_episodes} | Workers={active_envs} | "
        f"Force band=[{f_min:.1f}, {f_safe:.1f}] N"
    )

    raw = _run_eval_episodes(
        cfg,
        run_dir,
        tilt_range_deg=tilt_range_deg,
        total_episodes=total_episodes,
        n_envs=active_envs,
        seed=seed,
    )

    overall_summary = _summarize_episodes(raw)
    ge55_indices = [i for i, t in enumerate(raw["tilt_angle_deg"]) if t >= 55.0]
    ge55_summary = _summarize_episodes(raw, ge55_indices)

    print(
        f"[{cfg.stiffness.representation} | {tilt_range_deg[0]:.1f}°-{tilt_range_deg[1]:.1f}° Overall] "
        f"FullWipe={overall_summary['full_wipe_pct']:5.1f}% | "
        f"SafeContact={overall_summary['mean_safe_contact_pct']:5.1f}% | "
        f"MeanPeakF={overall_summary['mean_episode_peak_force_N']:6.2f} N | "
        f"Err={overall_summary['mean_final_pos_error_m'] * 100:5.2f} cm"
    )
    if ge55_summary:
        print(
            f"[{cfg.stiffness.representation} | >=55.0° (n={ge55_summary['n_episodes']})] "
            f"FullWipe={ge55_summary['full_wipe_pct']:5.1f}% | "
            f"SafeContact={ge55_summary['mean_safe_contact_pct']:5.1f}% | "
            f"MeanPeakF={ge55_summary['mean_episode_peak_force_N']:6.2f} N"
        )

    episode_records = {
        k: v
        for k, v in raw.items()
        if k not in ("step_mean_forces", "step_peak_forces")
    }
    return {
        "tilt_range_deg": [float(tilt_range_deg[0]), float(tilt_range_deg[1])],
        "n_episodes": total_episodes,
        "overall": overall_summary,
        "ge_55deg": ge55_summary,
        "episodes": episode_records,
    }


def _print_aggregate_sweep(
    summaries: dict[str, list[dict[str, dict]]], angles: list[float]
) -> None:
    for rep, results in summaries.items():
        if not results:
            continue
        agg_values: dict[str, dict[str, float]] = {
            key: {} for key in [*(f"{x:.1f}deg" for x in angles), "overall"]
        }

        for res in results:
            for angle, summary in res.items():
                for metric, metric_val in summary.items():
                    if isinstance(metric_val, (int, float)) and not isinstance(
                        metric_val, bool
                    ):
                        agg_values[angle][metric] = (
                            agg_values[angle].get(metric, 0.0) + metric_val
                        )
                        agg_values["overall"][metric] = (
                            agg_values["overall"].get(metric, 0.0) + metric_val
                        )

        for angle, sums in agg_values.items():
            denom = len(results) * len(angles) if angle == "overall" else len(results)
            for metric in sums:
                agg_values[angle][metric] /= denom

        print(f"Overall (Sweep) for {rep}")
        print(json.dumps(agg_values, indent=2))


def _print_aggregate_range(range_summaries: dict[str, list[dict[str, Any]]]) -> None:
    for rep, results in range_summaries.items():
        if not results:
            continue
        agg_values: dict[str, dict[str, float]] = {"overall": {}, "ge_55deg": {}}
        counts: dict[str, int] = {"overall": 0, "ge_55deg": 0}

        for res in results:
            for section in ("overall", "ge_55deg"):
                summary = res.get(section, {})
                if not summary:
                    continue
                counts[section] += 1
                for metric, metric_val in summary.items():
                    if isinstance(metric_val, (int, float)) and not isinstance(
                        metric_val, bool
                    ):
                        agg_values[section][metric] = (
                            agg_values[section].get(metric, 0.0) + metric_val
                        )

        for section in ("overall", "ge_55deg"):
            if counts[section] > 0:
                for metric in agg_values[section]:
                    agg_values[section][metric] /= counts[section]

        print(f"Overall (Uniform Range) for {rep}")
        print(json.dumps(agg_values, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate generalization on off-axis angles."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    _ = parser.add_argument(
        "--representation",
        "-r",
        type=str,
        choices=["diagonal", "full_cholesky", "quaternion", "d", "c", "q", "infer"],
        default="infer",
    )
    _ = parser.add_argument(
        "--task",
        "-t",
        type=str,
        choices=["tilted_wiping", "angled_peg_in_hole"],
        default="tilted_wiping",
    )
    _ = parser.add_argument(
        "--mode",
        "-m",
        type=str,
        choices=["sweep", "range", "both"],
        default="sweep",
        help="Evaluation mode: discrete angle sweep, uniform tilt range, or both.",
    )
    _ = parser.add_argument(
        "--angles",
        "-a",
        type=float,
        nargs="+",
        default=[47.5, 50.0, 52.0, 54.0, 56.0, 58.0, 60.0],
    )
    _ = parser.add_argument(
        "--tilt-range",
        type=float,
        nargs=2,
        metavar=("MIN_DEG", "MAX_DEG"),
        default=[47.5, 60.0],
        help="Continuous [min, max] tilt angle range (deg) for uniform range mode.",
    )

    short_repr_mapping: dict[str, StiffnessType] = {
        "d": "diagonal",
        "c": "full_cholesky",
        "q": "quaternion",
    }

    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument(
        "--range-episodes",
        type=int,
        default=None,
        help="Total episodes for uniform range mode (defaults to episodes * len(angles)).",
    )
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    folders_for_eval: list[Path] = []

    if Path(args.run_dir / "final_model.zip").is_file():
        folders_for_eval.append(args.run_dir)
    else:
        subdirs = [x for x in Path(args.run_dir).iterdir() if x.is_dir()]
        folders_for_eval = [
            x
            for x in subdirs
            if any(pat in x.name for pat in ["diagonal", "full_cholesky", "quaternion"])
        ]

        if len(folders_for_eval) < 1:
            parser.error(
                "The run-dir provided does not contain any models for evaluation with the expected name or structure."
            )

    folders_for_eval = sorted(folders_for_eval, key=lambda x: x.name)
    sweep_summaries: dict[str, list[dict[str, dict]]] = {
        "diagonal": [],
        "full_cholesky": [],
        "quaternion": [],
    }
    range_summaries: dict[str, list[dict[str, Any]]] = {
        "diagonal": [],
        "full_cholesky": [],
        "quaternion": [],
    }

    range_episodes = (
        args.range_episodes
        if args.range_episodes is not None
        else args.episodes * len(args.angles)
    )
    tilt_range = (float(args.tilt_range[0]), float(args.tilt_range[1]))

    for dir in folders_for_eval:
        rep = None
        if args.representation == "infer":
            if "diagonal" in dir.name:
                rep = "diagonal"
            elif "cholesky" in dir.name:
                rep = "full_cholesky"
            elif "quaternion" in dir.name:
                rep = "quaternion"
        else:
            rep = short_repr_mapping.get(args.representation, args.representation)

        if rep is None:
            parser.error(
                f"Could not interpret provided representation argument: {args.representation}."
            )
        if rep not in dir.name:
            print(
                f"Skipping {dir} because it does not match the representation chosen {rep}. CLI repr provided: {args.representation}"
            )
            continue

        task_val: TaskType = args.task

        cfg = ExperimentConfig()
        cfg = replace(
            cfg,
            stiffness=replace(cfg.stiffness, representation=rep),
            task=replace(cfg.task, task_name=task_val),
        )

        n_envs = args.n_envs if args.n_envs is not None else cfg.sac.n_envs

        if args.mode in ("sweep", "both"):
            summary = evaluate_angle_sweep(
                cfg,
                run_dir=dir,
                angles_deg=args.angles,
                episodes_per_angle=args.episodes,
                n_envs=n_envs,
                seed=args.seed,
            )
            sweep_summaries[rep].append(summary)
            out_file = dir / "generalization_eval.json"
            out_file.write_text(json.dumps(summary, indent=2))
            print(f"Saved sweep evaluation summary to {out_file}\n")

        if args.mode in ("range", "both"):
            range_summary = evaluate_tilt_range(
                cfg,
                run_dir=dir,
                tilt_range_deg=tilt_range,
                total_episodes=range_episodes,
                n_envs=n_envs,
                seed=args.seed,
            )
            range_summaries[rep].append(range_summary)
            out_file = dir / "generalization_range_eval.json"
            out_file.write_text(json.dumps(range_summary, indent=2))
            print(f"Saved range evaluation summary to {out_file}\n")

    if args.mode in ("sweep", "both"):
        _print_aggregate_sweep(sweep_summaries, args.angles)
    if args.mode in ("range", "both"):
        _print_aggregate_range(range_summaries)
