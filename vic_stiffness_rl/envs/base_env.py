from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from vic_stiffness_rl.config import ExperimentConfig
from vic_stiffness_rl.controller import HierarchicalImpedanceController
from vic_stiffness_rl.mujoco_utils import (
    PANDA_ARM_JOINTS,
    PANDA_HOME_QPOS,
    compute_ee_contact_force,
    resolve_ids,
)
from vic_stiffness_rl.stiffness import (
    build_stiffness_representation,
    compute_critical_damping,
)


class BasePandaVICEnv(gym.Env, ABC):

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        cfg: ExperimentConfig,
        tilt_range_deg: tuple[float, float] | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.render_mode = render_mode
        self.tilt_range_deg = (
            tilt_range_deg
            if tilt_range_deg is not None
            else cfg.task.train_tilt_range_deg
        )

        self.stiffness_repr = build_stiffness_representation(cfg.stiffness)
        self.action_dim = self.stiffness_repr.action_dim

        self.obs_dim = 10 + self.action_dim
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32
        )

        self.model, self._tool_geom_names = self._build_model()
        self.data = mujoco.MjData(self.model)

        self.arm_qpos_ids = resolve_ids(
            self.model, PANDA_ARM_JOINTS, mujoco.mjtObj.mjOBJ_JOINT
        )
        self.arm_dof_ids = [int(self.model.jnt_dofadr[j]) for j in self.arm_qpos_ids]
        self.arm_actuator_ids = resolve_ids(
            self.model,
            [f"torque_{j}" for j in PANDA_ARM_JOINTS],
            mujoco.mjtObj.mjOBJ_ACTUATOR,
        )
        self.ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip"
        )
        self.tool_geom_ids: set[int] = set(
            resolve_ids(self.model, self._tool_geom_names, mujoco.mjtObj.mjOBJ_GEOM)
        )

        self.controller = HierarchicalImpedanceController(
            model=self.model,
            ee_site_id=self.ee_site_id,
            arm_qpos_ids=self.arm_qpos_ids,
            arm_dof_ids=self.arm_dof_ids,
            arm_actuator_ids=self.arm_actuator_ids,
            q_home=PANDA_HOME_QPOS,
            cfg=cfg.controller,
        )

        self.workspace_low = np.asarray(cfg.task.workspace_low, dtype=np.float64)
        self.workspace_high = np.asarray(cfg.task.workspace_high, dtype=np.float64)

        self._step_count = 0
        self._prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self._x_des = np.zeros(3, dtype=np.float64)
        self._nominal_ee_rot = np.diag([1.0, -1.0, -1.0])
        self._current_tilt_deg = 0.0
        self._episode_peak_force = 0.0
        self._last_step_peak_force = 0.0
        self._last_step_mean_force = 0.0
        self._renderer: mujoco.Renderer | None = None

    @abstractmethod
    def _build_model(self) -> tuple[mujoco.MjModel, list[str]]:

    @abstractmethod
    def _setup_task_episode(self, rng: np.random.Generator) -> tuple[float, np.ndarray]:

    @abstractmethod
    def _get_goal_position(self) -> np.ndarray:

    def _is_success(self, ee_pos: np.ndarray, goal_pos: np.ndarray) -> bool:
        return (
            float(np.linalg.norm(ee_pos - goal_pos))
            <= self.cfg.reward.success_threshold
            and self._last_step_peak_force <= self.cfg.reward.f_safe
        )

    def _target_min_force(self) -> float:
        return 0.0

    def _get_obs(self, contact_force: np.ndarray) -> np.ndarray:
        x, x_dot, _ = self.controller.get_ee_state(self.data)
        goal_delta = self._get_goal_position() - x
        goal_dist = np.array([np.linalg.norm(goal_delta)], dtype=np.float64)
        obs = np.concatenate(
            [goal_delta, goal_dist, x_dot, contact_force, self._prev_action]
        )
        return obs.astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        self._step_count = 0
        self._prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self._episode_peak_force = 0.0
        self._last_step_peak_force = 0.0
        self._last_step_mean_force = 0.0

        override_tilt = options.get("tilt_deg") if options else None
        if override_tilt is not None:
            orig_range = self.tilt_range_deg
            self.tilt_range_deg = (float(override_tilt), float(override_tilt))
            self._current_tilt_deg, self._nominal_ee_rot = self._setup_task_episode(
                self.np_random
            )
            self.tilt_range_deg = orig_range
        else:
            self._current_tilt_deg, self._nominal_ee_rot = self._setup_task_episode(
                self.np_random
            )

        mujoco.mj_forward(self.model, self.data)
        self._x_des, _, _ = self.controller.get_ee_state(self.data)
        f_contact = compute_ee_contact_force(self.model, self.data, self.tool_geom_ids)
        obs = self._get_obs(f_contact)
        info = {
            "tilt_angle_deg": self._current_tilt_deg,
            "peak_force": 0.0,
            "is_success": False,
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_arr = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        delta_pos, K = self.stiffness_repr.decode(
            action_arr, self.cfg.controller.max_delta_pos
        )
        D = compute_critical_damping(K, self.cfg.controller.damping_multiplier)

        x_curr, _, _ = self.controller.get_ee_state(self.data)
        max_stretch = self.cfg.controller.max_pos_stretch
        self._x_des = np.clip(
            self._x_des + delta_pos,
            x_curr - max_stretch,
            x_curr + max_stretch,
        )
        self._x_des = np.clip(self._x_des, self.workspace_low, self.workspace_high)
        x_des = self._x_des

        step_peak_force = 0.0
        force_mag_sum = 0.0
        last_force = np.zeros(3, dtype=np.float64)

        for _ in range(self.cfg.controller.control_decimation):
            self.controller.apply(self.data, x_des, K, D, self._nominal_ee_rot)
            mujoco.mj_step(self.model, self.data)
            last_force = compute_ee_contact_force(
                self.model, self.data, self.tool_geom_ids
            )
            f_mag = float(np.linalg.norm(last_force))
            force_mag_sum += f_mag
            step_peak_force = max(step_peak_force, f_mag)

        step_mean_force = force_mag_sum / self.cfg.controller.control_decimation
        self._last_step_peak_force = step_peak_force
        self._last_step_mean_force = step_mean_force
        self._episode_peak_force = max(self._episode_peak_force, step_peak_force)
        self._step_count += 1

        rc = self.cfg.reward
        ee_pos, _, _ = self.controller.get_ee_state(self.data)
        goal_pos = self._get_goal_position()
        pos_err = float(np.linalg.norm(ee_pos - goal_pos))
        step_dist = float(np.linalg.norm(ee_pos - x_curr))

        is_success = self._is_success(ee_pos, goal_pos)
        f_min = self._target_min_force()

        action_diff = action_arr - self._prev_action
        delta_max = max(0.0, (step_peak_force - rc.f_safe) / rc.f_safe)
        delta_min = max(0.0, (f_min - step_mean_force) / f_min) if f_min > 0.0 else 0.0

        rew_pos = -rc.w_pos * (pos_err + rc.c_pos * (pos_err**2))
        rew_max_force = -rc.w_force * (delta_max + rc.c_force * (delta_max**2))
        rew_min_force = -rc.w_min_force * (delta_min + rc.c_force * (delta_min**2))
        rew_action_diff = -rc.w_action * float(np.mean(action_diff**2))
        rew_air_move = (
            -rc.w_air * delta_min * (step_dist / self.cfg.controller.max_delta_pos)
        )

        reward = (
            rew_pos
            + rew_max_force
            + rew_min_force
            + rew_action_diff
            + rew_air_move
            + (rc.r_success if is_success else 0.0)
        )

        self._prev_action = action_arr.copy()
        obs = self._get_obs(last_force)

        terminated = bool(is_success and rc.terminate_on_success)
        truncated = self._step_count >= self.cfg.task.max_episode_steps

        info = {
            "pos_error": pos_err,
            "step_peak_force": step_peak_force,
            "step_mean_force": step_mean_force,
            "episode_peak_force": self._episode_peak_force,
            "tilt_angle_deg": self._current_tilt_deg,
            "is_success": is_success,
            "rew_pos": rew_pos,
            "rew_max_force": rew_max_force,
            "rew_min_force": rew_min_force,
            "rew_action_diff": rew_action_diff,
            "rew_air_move": rew_air_move,
        }
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data, camera="eval_cam")
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        super().close()
