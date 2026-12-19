"""将同一策略的观测和执行动作统一到右侧先行的坐标系。"""

from robot_lab.him import HIMVecEnvWrapper
from robot_lab.him.stones_symmetry import StonesSymmetry


class StonesWrapper(HIMVecEnvWrapper):
    def __init__(self, *args, **kwargs):
        self.frame = None
        self.changed = None
        super().__init__(*args, **kwargs)
        self.frame = StonesSymmetry(self.num_envs, self.device)
        if self.num_obs != 354 or self.num_privileged_obs != 24646:
            raise ValueError("单步目标镜像仅支持 DogW1 的 6×59 历史及 4×96×64 雷达输入")

    def _split_observations(self, observations):
        obs, critic = super()._split_observations(observations)
        if self.frame is None:
            return obs, critic
        self.frame.select(critic[:, -8:], self.unwrapped.episode_length_buf == 0)
        return self.frame.history(obs), self.frame.critic(critic)

    def step(self, actions):
        before = self.frame.flip.clone()
        result = super().step(self.frame.action(actions))
        # 自动重置后新回合的镜像状态会清空，终态估计器监督仍使用旧回合坐标。
        if self._terminal_critic_obs is not None:
            self.frame.flip, new = before, self.frame.flip
            self._terminal_critic_obs = self.frame.critic(self._terminal_critic_obs)
            self.frame.flip = new
        self.changed = before ^ self.frame.flip
        return result

    def get_estimator_next_critic_observations(self):
        obs, valid = super().get_estimator_next_critic_observations()
        if self.changed is not None:
            # 终态已转换到动作执行时的坐标系，其余换向帧跳过估计器监督。
            valid &= ~self.changed
            if self._terminal_critic_valid is not None:
                valid |= self._terminal_critic_valid
        return obs, valid
