from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from vic_stiffness_rl.config import ExperimentConfig
from vic_stiffness_rl.envs.base_env import BasePandaVICEnv
from vic_stiffness_rl.mujoco_utils import (
    attach_rigid_tool,
    load_panda_torque_spec,
    solve_arm_ik,
)


class AngledPegHoleEnv(BasePandaVICEnv):

    def _build_model(self) -> tuple[mujoco.MjModel, list[str]]:
        spec = load_panda_torque_spec(
            sim_dt=self.cfg.controller.sim_dt,
            torque_limits=self.cfg.controller.torque_limits,
        )
        tool_geom_names = attach_rigid_tool(
            spec,
            tool_length=self.cfg.task.peg_length,
            tool_radius=self.cfg.task.peg_radius,
            tip_spherical=True,
            rgba=(0.75, 0.45, 0.15, 1.0),
        )

        hole_body = spec.worldbody.add_body(
            name="angled_hole",
            pos=list(self.cfg.task.hole_center),
            quat=[1.0, 0.0, 0.0, 0.0],
        )

        inner_r = self.cfg.task.peg_radius + self.cfg.task.hole_clearance
        depth = self.cfg.task.hole_depth
        n_sides = 12
        wall_thickness = 0.025
        half_width = (inner_r + wall_thickness) * np.tan(np.pi / n_sides) + 0.002

        for i in range(n_sides):
            theta = 2.0 * np.pi * i / n_sides
            r_mid = inner_r + 0.5 * wall_thickness
            wx = r_mid * np.cos(theta)
            wy = r_mid * np.sin(theta)
            q_wall = Rotation.from_euler("Z", theta).as_quat()
            hole_body.add_geom(
                name=f"hole_wall_{i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[wx, wy, -0.5 * depth],
                quat=[q_wall[3], q_wall[0], q_wall[1], q_wall[2]],
                size=[0.5 * wall_thickness, half_width, 0.5 * depth],
                rgba=[0.32, 0.35, 0.42, 0.85],
                friction=[0.12, 0.005, 0.0001],
                solref=[0.006, 1.0],
            )

        hole_body.add_geom(
            name="hole_bottom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, -depth - 0.01],
            size=[inner_r + wall_thickness, 0.01, 0.0],
            rgba=[0.25, 0.28, 0.34, 1.0],
            solref=[0.006, 1.0],
        )

        hole_body.add_site(
            name="hole_entry",
            pos=[0.0, 0.0, 0.035],
            size=[0.008, 0.008, 0.008],
            rgba=[0.1, 0.8, 0.2, 0.7],
        )
        hole_body.add_site(
            name="hole_goal",
            pos=[0.0, 0.0, -depth + 0.012],
            size=[0.01, 0.01, 0.01],
            rgba=[0.95, 0.2, 0.2, 0.9],
        )

        model = spec.compile()
        self._hole_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "angled_hole"
        )
        self._entry_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "hole_entry"
        )
        self._goal_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "hole_goal"
        )
        return model, tool_geom_names

    def _setup_task_episode(self, rng: np.random.Generator) -> tuple[float, np.ndarray]:
        tilt_deg = float(rng.uniform(*self.tilt_range_deg))
        azim_deg = float(rng.uniform(*self.cfg.task.azimuth_range_deg))

        hole_rot = Rotation.from_euler("ZY", [azim_deg, tilt_deg], degrees=True)
        q_xyzw = hole_rot.as_quat()
        self.model.body_pos[self._hole_body_id] = np.asarray(
            self.cfg.task.hole_center, dtype=np.float64
        )
        self.model.body_quat[self._hole_body_id] = np.array(
            [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64
        )
        mujoco.mj_kinematics(self.model, self.data)

        nominal_rot = hole_rot.as_matrix() @ np.diag([1.0, -1.0, -1.0])

        lateral_jitter = rng.uniform(-0.012, 0.012, size=2)
        entry_local_offset = hole_rot.as_matrix() @ np.array(
            [lateral_jitter[0], lateral_jitter[1], 0.0]
        )
        start_pos = self.data.site_xpos[self._entry_site_id] + entry_local_offset

        solve_arm_ik(
            self.model,
            self.data,
            self.ee_site_id,
            self.arm_qpos_ids,
            self.arm_dof_ids,
            target_pos=start_pos,
            target_rot=nominal_rot,
        )
        return tilt_deg, nominal_rot

    def _get_goal_position(self) -> np.ndarray:
        return self.data.site_xpos[self._goal_site_id].copy()