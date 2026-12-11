from __future__ import annotations

from vic_stiffness_rl.config import ExperimentConfig
from vic_stiffness_rl.envs.angled_peg_hole_env import AngledPegHoleEnv
from vic_stiffness_rl.envs.base_env import BasePandaVICEnv
from vic_stiffness_rl.envs.tilted_wiping_env import TiltedWipingEnv


def make_env(
    cfg: ExperimentConfig,
    tilt_range_deg: tuple[float, float] | None = None,
    render_mode: str | None = None,
) -> BasePandaVICEnv:
    task_map = {
        "tilted_wiping": TiltedWipingEnv,
        "angled_peg_in_hole": AngledPegHoleEnv,
    }
    if cfg.task.task_name not in task_map:
        raise ValueError(
            f"Unknown task '{cfg.task.task_name}'. Expected one of {list(task_map.keys())}."
        )
    return task_map[cfg.task.task_name](
        cfg=cfg,
        tilt_range_deg=tilt_range_deg,
        render_mode=render_mode,
    )
