from __future__ import annotations

from collections import deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class VICMetricsCallback(BaseCallback):

    def __init__(self, window_size: int = 20, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._peak_forces: deque[float] = deque(maxlen=window_size)
        self._successes: deque[float] = deque(maxlen=window_size)
        self._pos_errors: deque[float] = deque(maxlen=window_size)
        self._pos_rews: deque[float] = deque(maxlen=window_size * 200)
        self._max_force_rews: deque[float] = deque(maxlen=window_size * 200)
        self._min_force_rews: deque[float] = deque(maxlen=window_size * 200)
        self._action_diff_rews: deque[float] = deque(maxlen=window_size * 200)
        self._air_move_rews: deque[float] = deque(maxlen=window_size * 200)

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])

        for done, info in zip(dones, infos):
            self._pos_rews.append(float(info.get("rew_pos", 0.0)))
            self._max_force_rews.append(float(info.get("rew_max_force", 0.0)))
            self._min_force_rews.append(float(info.get("rew_min_force", 0.0)))
            self._action_diff_rews.append(float(info.get("rew_action_diff", 0.0)))
            self._air_move_rews.append(float(info.get("rew_air_move", 0.0)))
            if done:
                self._peak_forces.append(float(info.get("episode_peak_force", 0.0)))
                self._successes.append(float(info.get("is_success", False)))
                self._pos_errors.append(float(info.get("pos_error", 0.0)))

                if self.logger is not None:
                    self.logger.record(
                        "vic/mean_peak_force", float(np.mean(self._peak_forces))
                    )
                    self.logger.record(
                        "vic/max_peak_force", float(np.max(self._peak_forces))
                    )
                    self.logger.record(
                        "vic/success_rate", float(np.mean(self._successes))
                    )
                    self.logger.record(
                        "vic/mean_final_pos_error", float(np.mean(self._pos_errors))
                    )
                    self.logger.record(
                        "vic/mean_rew_pos", float(np.mean(self._pos_rews))
                    )
                    self.logger.record(
                        "vic/mean_rew_max_force", float(np.mean(self._max_force_rews))
                    )
                    self.logger.record(
                        "vic/mean_rew_min_force", float(np.mean(self._min_force_rews))
                    )
                    self.logger.record(
                        "vic/mean_rew_action_diff",
                        float(np.mean(self._action_diff_rews)),
                    )
                    self.logger.record(
                        "vic/mean_rew_air_move", float(np.mean(self._air_move_rews))
                    )
        return True
