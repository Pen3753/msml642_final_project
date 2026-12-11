from __future__ import annotations

from abc import ABC, abstractmethod
from typing import override

import numpy as np
from scipy.spatial.transform import Rotation

from vic_stiffness_rl.config import StiffnessConfig


def compute_critical_damping(K: np.ndarray, multiplier: float = 2.0) -> np.ndarray:
    K_sym = 0.5 * (K + K.T)
    eigvals, eigvecs = np.linalg.eigh(K_sym)
    eigvals = np.maximum(eigvals, 1e-6)
    sqrt_K = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
    return multiplier * 0.5 * (sqrt_K + sqrt_K.T)


class StiffnessRepresentation(ABC):

    def __init__(self, cfg: StiffnessConfig) -> None:
        self.cfg = cfg

    @property
    @abstractmethod
    def stiffness_param_dim(self) -> int:

    @property
    def action_dim(self) -> int:
        return 3 + self.stiffness_param_dim

    def _scale_stiffness_values(self, raw_vals: np.ndarray) -> np.ndarray:
        u = 0.5 * (np.clip(raw_vals, -1.0, 1.0) + 1.0)
        return self.cfg.k_min + u * (self.cfg.k_max - self.cfg.k_min)

    def decode(
        self, raw_action: np.ndarray, max_delta_pos: float
    ) -> tuple[np.ndarray, np.ndarray]:
        action = np.clip(np.asarray(raw_action, dtype=np.float64), -1.0, 1.0)
        delta_pos = action[:3] * max_delta_pos
        K = self._build_stiffness_matrix(action[3:])
        K = 0.5 * (K + K.T)
        return delta_pos, K

    @abstractmethod
    def _build_stiffness_matrix(self, params: np.ndarray) -> np.ndarray:


class DiagonalStiffness(StiffnessRepresentation):

    @property
    @override
    def stiffness_param_dim(self) -> int:
        return 3

    @override
    def _build_stiffness_matrix(self, params: np.ndarray) -> np.ndarray:
        k_diag = self._scale_stiffness_values(params[:3])
        return np.diag(k_diag)


class FullCholeskyStiffness(StiffnessRepresentation):

    @property
    @override
    def stiffness_param_dim(self) -> int:
        return 6

    @override
    def _build_stiffness_matrix(self, params: np.ndarray) -> np.ndarray:
        l_min = np.sqrt(self.cfg.k_min)
        l_max = np.sqrt(self.cfg.k_max)
        off_scale = self.cfg.cholesky_offdiag_ratio * l_max

        diag_raw = np.array([params[0], params[2], params[5]], dtype=np.float64)
        diag_u = 0.5 * (np.clip(diag_raw, -1.0, 1.0) + 1.0)
        l11, l22, l33 = l_min + diag_u * (l_max - l_min)

        l21 = np.clip(params[1], -1.0, 1.0) * off_scale
        l31 = np.clip(params[3], -1.0, 1.0) * off_scale
        l32 = np.clip(params[4], -1.0, 1.0) * off_scale

        L = np.array(
            [
                [l11, 0.0, 0.0],
                [l21, l22, 0.0],
                [l31, l32, l33],
            ],
            dtype=np.float64,
        )
        return L @ L.T


class QuaternionStiffness(StiffnessRepresentation):

    @property
    @override
    def stiffness_param_dim(self) -> int:
        return 7

    @override
    def _build_stiffness_matrix(self, params: np.ndarray) -> np.ndarray:
        k_diag = np.diag(self._scale_stiffness_values(params[:3]))
        q_wxyz = np.asarray(params[3:7], dtype=np.float64)
        norm = np.linalg.norm(q_wxyz)
        if norm < 1e-8:
            q_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        else:
            q_wxyz = q_wxyz / norm
            q_xyzw = np.array(
                [q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64
            )
        R = Rotation.from_quat(q_xyzw).as_matrix()
        return R @ k_diag @ R.T


class LimitedQuaternionStiffness(StiffnessRepresentation):

    @property
    @override
    def stiffness_param_dim(self) -> int:
        return 7

    @override
    def _build_stiffness_matrix(self, params: np.ndarray) -> np.ndarray:
        k_diag = np.diag(self._scale_stiffness_values(params[:3]))
        q_wxyz = np.asarray(params[3:7], dtype=np.float64)
        q_wxyz[0] = 0.55 + 0.45 * q_wxyz[0]
        norm = np.linalg.norm(q_wxyz)

        if norm < 1e-8:
            q_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        else:
            q_wxyz = q_wxyz / norm
            q_xyzw = np.array(
                [q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64
            )

        R = Rotation.from_quat(q_xyzw).as_matrix()
        return R @ k_diag @ R.T


def build_stiffness_representation(cfg: StiffnessConfig) -> StiffnessRepresentation:
    registry = {
        "diagonal": DiagonalStiffness,
        "full_cholesky": FullCholeskyStiffness,
        "quaternion": LimitedQuaternionStiffness,
    }
    if cfg.representation not in registry:
        raise ValueError(
            f"Unknown stiffness representation '{cfg.representation}'. "
            f"Expected one of {list(registry.keys())}."
        )
    return registry[cfg.representation](cfg)
