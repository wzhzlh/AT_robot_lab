# DogW1 双平台越沟

RobotLab-Isaac-Velocity-Gap-ATDog-DogW1-v0 使用单策略 HIM 和近端策略优化（PPO）。策略使用平地任务的本体历史观测，直接输出关节和轮速动作。场地几何供仿真碰撞、奖励和终止判定使用。

两平台边长 2 m，顶面高 0.40 m。沿前进方向，沟口从 1.00 m 延伸到 1.36 m。场地参数见 stones_layout.py，越沟指令与奖励见 gap_env_cfg.py，实验目录名为 atdog_dog_w1_gap。
