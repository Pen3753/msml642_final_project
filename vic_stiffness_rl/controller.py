from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np

from vic_stiffness_rl.config import ControllerConfig


class HierarchicalImpedanceController:

    def __init__(
        self,
        model: mujoco.MjModel,
        ee_site_id: int,
        arm_qpos_ids: Sequence[int],
        arm_dof_ids: Sequence[int],
        arm_actuator_ids: Sequence[int],
        q_home: np.ndarray,
        cfg: ControllerConfig,
    ) -> None:
        self.model = model
        self.ee_site_id = ee_site_id
        self.arm_qpos_ids = np.asarray(arm_qpos_ids, dtype=np.int32)
        self.arm_dof_ids = np.asarray(arm_dof_ids, dtype=np.int32)
        self.arm_actuator_ids = np.asarray(arm_actuator_ids, dtype=np.int32)
        self.q_home = np.asarray(q_home, dtype=np.float64)
        self.cfg = cfg
        self.torque_limits = np.asarray(cfg.torque_limits, dtype=np.float64)

        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)
        self._j_full = np.zeros((6, len(self.arm_dof_ids)), dtype=np.float64)
        self._j_full_nv = np.zeros((6, model.nv), dtype=np.float64)
        self._m_inv_jt = np.zeros((6, model.nv), dtype=np.float64)
        self._lam2_eye6 = (cfg.dls_damping**2) * np.eye(6, dtype=np.float64)

    def get_ee_state(
        self, data: mujoco.MjData
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mujoco.mj_jacSite(self.model, data, self._jacp, self._jacr, self.ee_site_id)
        Jp = self._jacp[:, self.arm_dof_ids]
        qdot = data.qvel[self.arm_dof_ids]
        x = data.site_xpos[self.ee_site_id].copy()
        x_dot = Jp @ qdot
        R_ee = data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        return x, x_dot, R_ee

    def compute_torques(
        self,
        data: mujoco.MjData,
        x_des: np.ndarray,
        K: np.ndarray,
        D: np.ndarray,
        R_des: np.ndarray,
    ) -> np.ndarray:
        mujoco.mj_jacSite(self.model, data, self._jacp, self._jacr, self.ee_site_id)
        Jp = self._jacp[:, self.arm_dof_ids]
        Jr = self._jacr[:, self.arm_dof_ids]
        self._j_full[:3] = Jp
        self._j_full[3:] = Jr

        q = data.qpos[self.arm_qpos_ids]
        qdot = data.qvel[self.arm_dof_ids]

        x = data.site_xpos[self.ee_site_id]
        x_dot = Jp @ qdot
        omega = Jr @ qdot
        R_ee = data.site_xmat[self.ee_site_id].reshape(3, 3)

        f_trans = K @ (x_des - x) - D @ x_dot

        M = R_des @ R_ee.T
        e_ori = 0.5 * np.array(
            [M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]],
            dtype=np.float64,
        )
        tau_ori = self.cfg.ori_stiffness * e_ori - self.cfg.ori_damping * omega

        tau_posture = (
            self.cfg.null_stiffness * (self.q_home - q) - self.cfg.null_damping * qdot
        )
        self._j_full_nv[:3] = self._jacp
        self._j_full_nv[3:] = self._jacr
        mujoco.mj_solveM(self.model, data, self._m_inv_jt, self._j_full_nv)
        minv_jt = self._m_inv_jt[:, self.arm_dof_ids].T
        lambda_inv = self._j_full @ minv_jt + self._lam2_eye6
        j_bar_t_tau = np.linalg.solve(lambda_inv, minv_jt.T @ tau_posture)
        tau_null = tau_posture - self._j_full.T @ j_bar_t_tau

        tau = (
            Jp.T @ f_trans
            + Jr.T @ tau_ori
            + tau_null
            + data.qfrc_bias[self.arm_dof_ids]
        )
        return np.clip(tau, -self.torque_limits, self.torque_limits)

    def apply(
        self,
        data: mujoco.MjData,
        x_des: np.ndarray,
        K: np.ndarray,
        D: np.ndarray,
        R_des: np.ndarray,
    ) -> None:
        tau = self.compute_torques(data, x_des, K, D, R_des)
        data.ctrl[self.arm_actuator_ids] = tau
