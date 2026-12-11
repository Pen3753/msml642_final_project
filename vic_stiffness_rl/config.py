from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

type StiffnessType = Literal["diagonal", "full_cholesky", "quaternion"]
type TaskType = Literal["tilted_wiping", "angled_peg_in_hole"]


@dataclass
class StiffnessConfig:
    representation: StiffnessType = "quaternion"
    k_min: float = 50.0
    k_max: float = 1000.0
    cholesky_offdiag_ratio: float = 0.5


@dataclass
class ControllerConfig:
    sim_dt: float = 0.002
    control_decimation: int = 25
    max_delta_pos: float = 0.015
    max_pos_stretch: float = 0.055
    damping_multiplier: float = 2.0
    ori_stiffness: float = 80.0
    ori_damping: float = 18.0
    null_stiffness: float = 10.0
    null_damping: float = 4.0
    dls_damping: float = 0.005
    torque_limits: tuple[float, ...] = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)


@dataclass
class RewardConfig:
    w_pos: float = 8.0
    c_pos: float = 3.0

    w_force: float = 5.0
    w_min_force: float = 7.0
    c_force: float = 0.5
    f_safe: float = 40.0
    f_min_wipe: float = 3.5

    w_air: float = 50.0

    w_action: float = 0.12

    r_success: float = 100.0
    success_threshold: float = 0.02
    terminate_on_success: bool = True


@dataclass
class TaskConfig:
    task_name: TaskType = "tilted_wiping"
    max_episode_steps: int = 200

    train_tilt_range_deg: tuple[float, float] = (0.0, 45.0)
    eval_unseen_tilt_range_deg: tuple[float, float] = (45.0, 60.0)
    azimuth_range_deg: tuple[float, float] = (-35.0, 35.0)

    workspace_low: tuple[float, float, float] = (0.25, -0.35, 0.05)
    workspace_high: tuple[float, float, float] = (0.75, 0.35, 0.65)

    wipe_center: tuple[float, float, float] = (0.48, 0.0, 0.28)
    wipe_span: float = 0.18
    wipe_surface_friction: tuple[float, float, float] = (0.40, 0.005, 0.0001)

    hole_center: tuple[float, float, float] = (0.48, 0.0, 0.20)
    peg_radius: float = 0.012
    peg_length: float = 0.09
    hole_clearance: float = 0.0035
    hole_depth: float = 0.065


@dataclass
class SACConfig:
    learning_rate: float = 3e-4
    total_timesteps: int = 1_500_000
    learning_starts: int = 10_000

    buffer_size: int = 750_000
    batch_size: int = 512
    train_freq: int = 8
    gradient_steps: int = 32

    tau: float = 0.005
    gamma: float = 0.99
    ent_coef: str = "auto"
    net_arch: tuple[int, ...] = (256, 256)
    normalize_obs: bool = True
    use_hip_graph: bool = False

    n_envs: int = 8
    seed: int = 42
    device: str = "auto"

    eval_freq: int = 50_000
    eval_episodes: int = 60


@dataclass
class ExperimentConfig:
    stiffness: StiffnessConfig = field(default_factory=StiffnessConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    output_dir: str = "runs/new_obs"
