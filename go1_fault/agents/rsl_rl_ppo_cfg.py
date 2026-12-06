"""RSL-RL PPO configuration for the Go1 fault tasks.

Actor and critic are [512, 256, 128] MLPs with ELU activations.
PPO: clip 0.2, lambda 0.95, gamma 0.99 (paper, Section 3.3).
"""

from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class Go1RslRlPpoCfg(RslRlOnPolicyRunnerCfg):
    """Flat-terrain run (Phase A)."""

    seed = 42
    device = "cuda:0"

    num_steps_per_env = 24
    max_iterations = 65000
    save_interval = 500
    experiment_name = "go1_fault"          # logs/rsl_rl/go1_fault
    run_name = ""
    empirical_normalization = False
    policy_obs_normalization = False

    policy: RslRlPpoActorCriticCfg = RslRlPpoActorCriticCfg(
        init_noise_std=0.1,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
    )

    algorithm: RslRlPpoAlgorithmCfg = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # 0.0003 instead of 0.001. With 0.001 the action noise std rose from
        # 0.10 to 0.79 between iteration 8k and 39k while the reward stayed
        # flat, and the adaptive learning rate sat near its floor.
        entropy_coef=0.0003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=0.5,
    )


Go1FlatPPORunnerCfg = Go1RslRlPpoCfg
Go1RoughPPORunnerCfg = Go1RslRlPpoCfg


@configclass
class Go1SparsePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Rough-terrain run with the energy-based reward (Phase B)."""

    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 250
    # Separate log folder so the flat-terrain checkpoints used for the
    # warm start are not mixed with the saves of this run.
    experiment_name = "go1_fault_sparse_rough"
    run_name = "sparse_v1"
    empirical_normalization = False
    policy_obs_normalization = False

    policy: RslRlPpoActorCriticCfg = RslRlPpoActorCriticCfg(
        init_noise_std=0.1,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
    )

    algorithm: RslRlPpoAlgorithmCfg = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # 0.001. A run with 0.003 produced a hopping gait.
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=0.5,
    )
