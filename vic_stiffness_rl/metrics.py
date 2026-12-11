from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import iqr, mannwhitneyu, median_abs_deviation

REPS = ["quaternion", "full_cholesky", "diagonal"]
REP_LABELS = {
    "quaternion": "Quaternion",
    "full_cholesky": "Cholesky",
    "diagonal": "Diagonal",
}


def load_eval_jsons(
    runs_root: Path, angles_min: float = 47.5, angles_max: float = 60.0
):
    grouped: dict[str, dict[float, list[dict]]] = {r: defaultdict(list) for r in REPS}
    per_seed_overall: dict[str, list[dict]] = {r: [] for r in REPS}

    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        eval_file = run_dir / "generalization_eval.json"
        if not eval_file.exists():
            continue
        rep = next((r for r in REPS if r in run_dir.name), None)
        if rep is None:
            continue

        data = json.loads(eval_file.read_text())
        seed_succ, seed_succ55, seed_peak, seed_safe = [], [], [], []
        for k, summary in data.items():
            angle = float(k.replace("deg", ""))
            if not (angles_min <= angle <= angles_max):
                continue
            grouped[rep][angle].append(summary)
            full_wipe = float(summary["full_wipe_pct"])
            seed_succ.append(full_wipe)
            if angle >= 55.0:
                seed_succ55.append(full_wipe)
            seed_peak.append(float(summary["mean_episode_peak_force_N"]))
            seed_safe.append(float(summary["mean_safe_contact_pct"]))

        if seed_succ:
            per_seed_overall[rep].append(
                {
                    "run": run_dir.name,
                    "full_wipe_pct": float(np.mean(seed_succ)),
                    "full_wipe_55_pct": float(np.mean(seed_succ55))
                    if seed_succ55
                    else np.nan,
                    "peak_force": float(np.mean(seed_peak)),
                    "safe_contact": float(np.mean(seed_safe)),
                }
            )

    if any(per_seed_overall[r] for r in REPS):
        print(
            "=== Discrete Sweep Per-Seed Summary (Evaluation Metric: full_wipe_pct) ==="
        )
    for rep in REPS:
        seeds = per_seed_overall[rep]
        if not seeds:
            continue
        for s in seeds:
            print(
                f"{s['run']}: FullWipe={s['full_wipe_pct']:.1f}% | "
                f"FullWipe(>=55)={s['full_wipe_55_pct']:.1f}% | "
                f"PeakF={s['peak_force']:.1f} N | SafeContact={s['safe_contact']:.1f}%"
            )
        print(
            f"  -> {REP_LABELS[rep]} Mean +/- Std across {len(seeds)} seeds: "
            f"FullWipe={np.mean([s['full_wipe_pct'] for s in seeds]):.1f} +/- {np.std([s['full_wipe_pct'] for s in seeds]):.1f}% | "
            f"PeakF={np.mean([s['peak_force'] for s in seeds]):.1f} +/- {np.std([s['peak_force'] for s in seeds]):.1f} N | "
            f"Safe={np.mean([s['safe_contact'] for s in seeds]):.1f} +/- {np.std([s['safe_contact'] for s in seeds]):.1f}%\n"
        )
        print(
            f"  -> {REP_LABELS[rep]} Median +/- IQR, MAD across {len(seeds)} seeds:\n"
            f"FullWipe={np.median([s['full_wipe_pct'] for s in seeds]):.1f} +/- {iqr([s['full_wipe_pct'] for s in seeds]):.1f}% (IQR), {median_abs_deviation([s['full_wipe_pct'] for s in seeds]):.1f}% (MAD)\n"
            f"PeakF={np.median([s['peak_force'] for s in seeds]):.1f} +/- {iqr([s['peak_force'] for s in seeds]):.1f} N (IQR), {median_abs_deviation([s['peak_force'] for s in seeds]):.1f} N (MAD)\n"
            f"Safe={np.median([s['safe_contact'] for s in seeds]):.1f} +/- {iqr([s['safe_contact'] for s in seeds]):.1f}% (IQR), {median_abs_deviation([s['safe_contact'] for s in seeds]):.1f}% (MAD)\n"
        )
    return grouped


def load_range_eval_jsons(runs_root: Path) -> dict[str, list[dict[str, Any]]]:
    range_runs: dict[str, list[dict[str, Any]]] = {r: [] for r in REPS}

    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        eval_file = run_dir / "generalization_range_eval.json"
        if not eval_file.exists():
            continue
        rep = next((r for r in REPS if r in run_dir.name), None)
        if rep is None:
            continue
        data = json.loads(eval_file.read_text())
        data["run_name"] = run_dir.name
        range_runs[rep].append(data)

    if not any(range_runs[r] for r in REPS):
        return range_runs

    print(
        "=== Uniform Tilt-Range Per-Seed Summary (Evaluation Metric: full_wipe_pct) ==="
    )
    pooled_ep_peak: dict[str, list[float]] = {r: [] for r in REPS}
    pooled_ep_safe: dict[str, list[float]] = {r: [] for r in REPS}

    for rep in REPS:
        runs = range_runs[rep]
        if not runs:
            continue
        seed_fw, seed_fw55, seed_peak, seed_safe = [], [], [], []
        for r in runs:
            ov = r.get("overall", {})
            g55 = r.get("ge_55deg", {})
            fw = float(ov.get("full_wipe_pct", np.nan))
            fw55 = float(g55.get("full_wipe_pct", np.nan)) if g55 else np.nan
            pk = float(ov.get("mean_episode_peak_force_N", np.nan))
            sc = float(ov.get("mean_safe_contact_pct", np.nan))
            seed_fw.append(fw)
            if not np.isnan(fw55):
                seed_fw55.append(fw55)
            seed_peak.append(pk)
            seed_safe.append(sc)

            eps = r.get("episodes", {})
            pooled_ep_peak[rep].extend(eps.get("peak_force_N", []))
            pooled_ep_safe[rep].extend(eps.get("safe_contact_pct", []))

            print(
                f"{r['run_name']} [{r['tilt_range_deg'][0]:.1f}-{r['tilt_range_deg'][1]:.1f}°]: "
                f"FullWipe={fw:.1f}% | FullWipe(>=55)={fw55:.1f}% | "
                f"PeakF={pk:.1f} N | SafeContact={sc:.1f}%"
            )

        print(
            f"  -> {REP_LABELS[rep]} Mean +/- Std across {len(runs)} seeds: "
            f"FullWipe={np.mean(seed_fw):.1f} +/- {np.std(seed_fw):.1f}% | "
            f"FullWipe(>=55)={np.mean(seed_fw55):.1f} +/- {np.std(seed_fw55):.1f}% | "
            f"PeakF={np.mean(seed_peak):.1f} +/- {np.std(seed_peak):.1f} N | "
            f"Safe={np.mean(seed_safe):.1f} +/- {np.std(seed_safe):.1f}%\n"
        )
        print(
            f"  -> {REP_LABELS[rep]} Median +/- IQR, MAD across {len(runs)} seeds:\n"
            f"FullWipe={np.median(seed_fw):.1f} +/- {iqr(seed_fw):.1f}% (IQR), {median_abs_deviation(seed_fw):.1f}% (MAD)\n"
            f"PeakF={np.median(seed_peak):.1f} +/- {iqr(seed_peak):.1f} N (IQR), {median_abs_deviation(seed_peak):.1f} N (MAD)\n"
            f"Safe={np.median(seed_safe):.1f} +/- {iqr(seed_safe):.1f}% (IQR), {median_abs_deviation(seed_safe):.1f}% (MAD)\n"
        )

    if pooled_ep_peak["quaternion"]:
        print("=== Pooled Episode-Level Mann-Whitney U Tests (Uniform Range) ===")
        for baseline in ("full_cholesky", "diagonal"):
            if not pooled_ep_peak[baseline]:
                continue
            _, p_peak = mannwhitneyu(
                pooled_ep_peak["quaternion"],
                pooled_ep_peak[baseline],
                alternative="less",
            )
            _, p_safe = mannwhitneyu(
                pooled_ep_safe["quaternion"],
                pooled_ep_safe[baseline],
                alternative="greater",
            )
            print(
                f"Quaternion vs {REP_LABELS[baseline]}: "
                f"PeakForce (less) p={p_peak:.3e} | "
                f"SafeContact% (greater) p={p_safe:.3e}"
            )
        print()

    return range_runs


def plot_angle_sweep(grouped: dict[str, dict[float, list[dict]]], out_path: Path):
    if not any(grouped[r] for r in REPS):
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)

    for rep in REPS:
        angles = sorted(grouped[rep].keys())
        if not angles:
            continue
        succ_mean, succ_std = [], []
        force_mean, force_std = [], []
        for a in angles:
            runs = grouped[rep][a]
            s_vals = [float(r["full_wipe_pct"]) for r in runs]
            f_vals = [float(r["mean_episode_peak_force_N"]) for r in runs]
            succ_mean.append(np.mean(s_vals))
            succ_std.append(np.std(s_vals))
            force_mean.append(np.mean(f_vals))
            force_std.append(np.std(f_vals))

        angles_arr = np.array(angles)
        sm, ss = np.array(succ_mean), np.array(succ_std)
        fm, fs = np.array(force_mean), np.array(force_std)

        ax1.plot(angles_arr, sm, marker="o", label=REP_LABELS[rep])
        ax1.fill_between(
            angles_arr, np.clip(sm - ss, 0, 100), np.clip(sm + ss, 0, 100), alpha=0.2
        )

        ax2.plot(angles_arr, fm, marker="o", label=REP_LABELS[rep])
        ax2.fill_between(angles_arr, np.maximum(fm - fs, 0), fm + fs, alpha=0.2)

    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("Zero-Shot Generalization (Discrete Angles)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.axhline(40.0, color="r", linestyle="--", linewidth=1.2, label="F_safe (40 N)")
    ax2.axhline(
        60.0, color="k", linestyle=":", linewidth=1.2, label="1.5 * F_safe (60 N)"
    )
    ax2.set_xlabel("Surface Tilt Angle (deg)")
    ax2.set_ylabel("Mean Peak Force (N)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_range_comparison(
    range_runs: dict[str, list[dict[str, Any]]],
    out_path: Path,
    bin_width_deg: float = 2.5,
):
    if not any(range_runs[r] for r in REPS):
        return

    all_bounds = [r["tilt_range_deg"] for runs in range_runs.values() for r in runs]
    lo = min(b[0] for b in all_bounds)
    hi = max(b[1] for b in all_bounds)
    edges = np.arange(lo, hi + 1e-6, bin_width_deg)
    if edges[-1] < hi - 1e-6:
        edges = np.append(edges, hi)
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)

    for rep in REPS:
        runs = range_runs[rep]
        if not runs:
            continue

        seed_bin_fw = np.full((len(runs), len(centers)), np.nan)
        seed_bin_pf = np.full((len(runs), len(centers)), np.nan)

        for r_idx, r in enumerate(runs):
            eps = r["episodes"]
            tilts = np.asarray(eps["tilt_angle_deg"], dtype=np.float64)
            fws = np.asarray(eps["full_wipe"], dtype=np.float64) * 100.0
            pfs = np.asarray(eps["peak_force_N"], dtype=np.float64)

            for b_idx in range(len(centers)):
                if b_idx == len(centers) - 1:
                    mask = (tilts >= edges[b_idx]) & (tilts <= edges[b_idx + 1])
                else:
                    mask = (tilts >= edges[b_idx]) & (tilts < edges[b_idx + 1])
                if np.any(mask):
                    seed_bin_fw[r_idx, b_idx] = np.mean(fws[mask])
                    seed_bin_pf[r_idx, b_idx] = np.mean(pfs[mask])

        fw_mean = np.nanmean(seed_bin_fw, axis=0)
        fw_std = np.nanstd(seed_bin_fw, axis=0)
        pf_mean = np.nanmean(seed_bin_pf, axis=0)
        pf_std = np.nanstd(seed_bin_pf, axis=0)

        ax1.plot(centers, fw_mean, marker="o", label=REP_LABELS[rep])
        ax1.fill_between(
            centers,
            np.clip(fw_mean - fw_std, 0, 100),
            np.clip(fw_mean + fw_std, 0, 100),
            alpha=0.2,
        )

        ax2.plot(centers, pf_mean, marker="o", label=REP_LABELS[rep])
        ax2.fill_between(
            centers,
            np.maximum(pf_mean - pf_std, 0),
            pf_mean + pf_std,
            alpha=0.2,
        )

    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title(
        f"Zero-Shot Generalization ({lo:.1f}°-{hi:.1f}°, Uniform Sample, Bin: {bin_width_deg:.1f}°)"
    )
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.axhline(40.0, color="r", linestyle="--", linewidth=1.2, label="F_safe (40 N)")
    ax2.axhline(
        60.0, color="k", linestyle=":", linewidth=1.2, label="1.5 * F_safe (60 N)"
    )
    ax2.set_xlabel("Surface Tilt Angle Bin Center (deg)")
    ax2.set_ylabel("Mean Peak Force (N)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_training_curves(runs_root: Path, out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    has_data = False
    for rep in REPS:
        ts_list, rew_list = [], []
        for run_dir in sorted(runs_root.iterdir()):
            npz = run_dir / "eval_logs" / "evaluations.npz"
            if rep in run_dir.name and npz.exists():
                d = np.load(npz)
                ts_list.append(d["timesteps"])
                rew_list.append(d["results"].mean(axis=1))
        if not rew_list:
            continue
        has_data = True
        min_len = min(len(t) for t in ts_list)
        ts = ts_list[0][:min_len]
        vals = np.stack([r[:min_len] for r in rew_list], axis=0)
        mean_r, std_r = vals.mean(axis=0), vals.std(axis=0)
        ax.plot(ts / 1e6, mean_r, label=REP_LABELS[rep])
        ax.fill_between(ts / 1e6, mean_r - std_r, mean_r + std_r, alpha=0.2)

    if not has_data:
        plt.close(fig)
        return

    ax.set_xlabel("Timesteps (Millions)")
    ax.set_ylabel("Mean Eval Episode Reward")
    ax.set_title("Evaluation Angle Range Performance")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", "-d", type=Path, required=True)
    parser.add_argument("--bin-width", type=float, default=2.5)
    args = parser.parse_args()

    grouped = load_eval_jsons(args.run_dir)
    plot_angle_sweep(grouped, args.run_dir / "fig3_angle_sweep.png")

    range_runs = load_range_eval_jsons(args.run_dir)
    plot_range_comparison(
        range_runs,
        args.run_dir / "fig_range_eval.png",
        bin_width_deg=args.bin_width,
    )

    plot_training_curves(args.run_dir, args.run_dir / "fig4_training_curves.png")
