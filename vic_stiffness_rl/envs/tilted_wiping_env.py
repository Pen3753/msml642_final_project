from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from vic_stiffness_rl.envs.base_env import BasePandaVICEnv
from vic_stiffness_rl.mujoco_utils import (
    attach_rigid_tool,
    load_panda_torque_spec,
    solve_arm_ik,
)


class TiltedWipingEnv(BasePandaVICEnv):

    def _build_model(self) -> tuple[mujoco.MjModel, list[str]]:
        spec = load_panda_torque_spec(
            sim_dt=self.cfg.controller.sim_dt,
            torque_limits=self.cfg.controller.torque_limits,
        )
        self._tool_radius = 0.015
        tool_geom_names = attach_rigid_tool(
            spec,
            tool_length=0.09,
            tool_radius=self._tool_radius,
            tip_spherical=True,
            rgba=(0.2, 0.35, 0.55, 1.0),
        )

        board = spec.worldbody.add_body(
            name="wiping_board",
            pos=list(self.cfg.task.wipe_center),
            quat=[1.0, 0.0, 0.0, 0.0],
        )
        board.add_geom(
            name="board_surface",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, -0.015],
            size=[0.25, 0.25, 0.015],
            rgba=[0.76, 0.65, 0.50, 1.0],
            friction=list(self.cfg.task.wipe_surface_friction),
            solref=[0.020, 1.0],
        )
        span = 0.5 * self.cfg.task.wipe_span
        board.add_site(
            name="wipe_start",
            pos=[-span, 0.0, 0.0],
            size=[0.012, 0.012, 0.012],
            rgba=[0.1, 0.8, 0.2, 0.8],
        )
        board.add_site(
            name="wipe_goal",
            pos=[span, 0.0, 0.0],
            size=[0.014, 0.014, 0.014],
            rgba=[0.9, 0.15, 0.15, 0.9],
        )

        model = spec.compile()
        self._board_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "wiping_board"
        )
        self._start_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "wipe_start"
        )
        self._goal_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "wipe_goal"
        )
        return model, tool_geom_names

    def _setup_task_episode(self, rng: np.random.Generator) -> tuple[float, np.ndarray]:
        if False and np.isclose(self.tilt_range_deg[1], 60.0):
            tilt_deg = float(rng.uniform(0, 30.0))
            if tilt_deg > 15.0:
                tilt_deg += 30.0
        else:
            tilt_deg = float(rng.uniform(*self.tilt_range_deg))
        azim_deg = float(rng.uniform(*self.cfg.task.azimuth_range_deg))

        rot = Rotation.from_euler("ZY", [azim_deg, -tilt_deg], degrees=True)
        q_xyzw = rot.as_quat()
        self.model.body_pos[self._board_body_id] = np.asarray(
            self.cfg.task.wipe_center, dtype=np.float64
        )
        self.model.body_quat[self._board_body_id] = np.array(
            [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64
        )
        mujoco.mj_kinematics(self.model, self.data)

        self._surface_normal = rot.as_matrix()[:, 2]

        base_rot = np.diag([1.0, -1.0, -1.0])
        v_from = base_rot[:, 2]
        v_to = -self._surface_normal
        axis = np.cross(v_from, v_to)
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm > 1e-6:
            angle = float(np.arccos(np.clip(np.dot(v_from, v_to), -1.0, 1.0)))
            tilt_align_fraction = 0.5
            delta_rot = Rotation.from_rotvec(
                (tilt_align_fraction * angle) * (axis / axis_norm)
            ).as_matrix()
            nominal_rot = delta_rot @ base_rot
        else:
            nominal_rot = base_rot

        tool_z_world = nominal_rot[:, 2]

        start_gap = 0.001
        start_pos = (
            self.data.site_xpos[self._start_site_id]
            + (self._tool_radius + start_gap) * self._surface_normal
            + self._tool_radius * tool_z_world
        )

        solve_arm_ik(
            self.model,
            self.data,
            self.ee_site_id,
            self.arm_qpos_ids,
            self.arm_dof_ids,
            target_pos=start_pos,
            target_rot=nominal_rot,
            max_iters=150,
        )
        return tilt_deg, nominal_rot

    def _get_goal_position(self) -> np.ndarray:
        return (
            self.data.site_xpos[self._goal_site_id]
            + self._tool_radius * (self._surface_normal + self._nominal_ee_rot[:, 2])
        ).copy()

    def _target_min_force(self) -> float:
        return self.cfg.reward.f_min_wipe

    def _is_success(self, ee_pos: np.ndarray, goal_pos: np.ndarray) -> bool:
        return (
            super()._is_success(ee_pos, goal_pos)
            and self._last_step_mean_force >= self.cfg.reward.f_min_wipe
        )
