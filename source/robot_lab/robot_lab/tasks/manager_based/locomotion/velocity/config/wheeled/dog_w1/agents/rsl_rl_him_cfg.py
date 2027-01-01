# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


from ..gap_layout import SHAPE as GAP_SHAPE
from ..stones_layout import FULL_SHAPE, STONE_XY


@configclass
class RslRlHimActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name = "HIMActorCritic"
    num_one_step_obs = 59
    history_length = 6
    history_order = "oldest_to_latest"
    actor_current_frame = "last"
    # Same estimator targets as dog2, with 16 joints/actions: 57 values.
    # Phase and velocity commands condition the actor but are excluded from the target.
    estimator_target_term_names = [
        "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "base_lin_vel",
    ]
    estimator_encoder_hidden_dims = [128, 64, 16]
    estimator_target_hidden_dims = [128, 64]
    estimator_learning_rate = 1.0e-3
    estimator_max_grad_norm = 10.0
    estimator_num_prototypes = 32
    estimator_temperature = 3.0
    # The runner resolves velocity and estimator target slices from the live critic layout.
    estimator_vel_slice = None


@configclass
class RslRlHimPPOAlgorithmCfg(RslRlPpoAlgorithmCfg):
    update_value_stats: bool = True
    joint_grad_clip: bool = False
    estimator_learning_rate = 1.0e-3
    estimator_velocity_loss_coef = 1.0
    estimator_swap_loss_coef = 0.1
    min_learning_rate = 1.0e-5
    max_learning_rate = 2.0e-3


@configclass
class ATDogDogW1RoughHIMRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "HIMOnPolicyRunner"
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 100
    experiment_name = "atdog_dog_w1_rough_him"
    policy = RslRlHimActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlHimPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ATDogDogW1SlopeHIMRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "HIMOnPolicyRunner"
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 100
    experiment_name = "atdog_dog_w1_slope_him"
    policy = RslRlHimActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlHimPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ATDogDogW1StairsHIMRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "HIMOnPolicyRunner"
    training_start_min_std = 0.12
    training_start_max_std = 0.32
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 25
    experiment_name = "atdog_dog_w1_stairs_him"
    policy = RslRlHimActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlHimPPOAlgorithmCfg(
        # Flat/model_7600.pt 使用原始价值尺度，热启动后保持单位变换。
        update_value_stats=False,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-5,
        max_learning_rate=1.0e-4,
        estimator_learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ATDogDogW1SandHIMRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "HIMOnPolicyRunner"
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 100
    experiment_name = "atdog_dog_w1_sand_him"
    policy = RslRlHimActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlHimPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ATDogDogW1FlatHIMRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "HIMOnPolicyRunner"
    num_steps_per_env = 24
    policy_terms = ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions")
    max_iterations = 5000
    save_interval = 100
    experiment_name = "atdog_dog_w1_flat_him"
    policy = RslRlHimActorCriticCfg(
        num_one_step_obs=57,
        init_noise_std=0.6,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlHimPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ATDogDogW1TiresHIMRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "HIMOnPolicyRunner"
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 100
    experiment_name = "atdog_dog_w1_tires_him"
    policy = RslRlHimActorCriticCfg(
        init_noise_std=0.6,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlHimPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ATDogDogW1WallHIMRunnerCfg(ATDogDogW1FlatHIMRunnerCfg):
    # 保留旧检查点的腿部探索尺度。
    training_start_min_std: float | None = None
    resume_learning_rate = True
    training_start_max_std = 0.5  # 限制探索噪声上限，避免 std 在自适应学习率下涨到 1.0 以上

    def __post_init__(self):
        super().__post_init__()
        # 延长采样和优势估计窗口，让后轮越墙、落地的回报能影响更早的抬轮动作。
        self.num_steps_per_env = 32
        # 旧越墙 Critic 直接预测原始回报，避免动态反归一化反复放大引导值。
        self.algorithm.update_value_stats = False
        self.algorithm.joint_grad_clip = True
        self.algorithm.gamma = 0.995
        self.algorithm.lam = 0.97
        self.policy.init_noise_std = 0.4
        self.algorithm.entropy_coef = 0.003
        self.experiment_name = "atdog_dog_w1_wall_him"
        self.max_iterations = 10000


@configclass
class ATDogDogW1MixedHIMRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "HIMOnPolicyRunner"
    num_steps_per_env = 32
    max_iterations = 20000
    save_interval = 100
    experiment_name = "atdog_dog_w1_mixed_him"
    training_start_min_std = 0.2
    training_start_max_std = 0.5
    policy = RslRlHimActorCriticCfg(
        init_noise_std=0.4,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlHimPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.97,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class StonesPPOPolicyCfg(RslRlHimActorCriticCfg):
    terrain_scan_term_name = "map_pose"
    terrain_map_shape = FULL_SHAPE
    terrain_plan_term_name = "single_target"
    terrain_plan_dim = 8
    terrain_latent_dim = 128 + 3 * len(STONE_XY) + 8


@configclass
class FixedStonesRunnerCfg(ATDogDogW1RoughHIMRunnerCfg):
    experiment_name = "atdog_dog_w1_stones_ppo"
    training_start_min_std = 0.15
    training_start_max_std = 0.35
    policy = StonesPPOPolicyCfg(
        init_noise_std=0.25, actor_obs_normalization=False, critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation="elu",
    )

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 5e-5
        self.algorithm.max_learning_rate = 1e-4
        self.algorithm.gamma = 0.995
        self.algorithm.lam = 0.97
        self.algorithm.entropy_coef = 0.003
        self.algorithm.use_clipped_value_loss = False


@configclass
class ATDogDogW1GapHIMRunnerCfg(FixedStonesRunnerCfg):
    experiment_name = "atdog_dog_w1_gap"
    num_steps_per_env = 12
    save_interval = 200
    training_start_min_std = .08
    training_start_max_std = .23

    def __post_init__(self):
        super().__post_init__()
        self.policy.terrain_map_shape = GAP_SHAPE
        self.policy.terrain_latent_dim = 128 + 2 * 3 + 8
