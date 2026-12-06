"""Go1 with two real joint faults (RL_th stiction, FR_th range limit).

Tasks:
  Isaac-Velocity-Flat-Go1-Fault-Direct-v0
      Flat terrain, Phase A reward (paper Table 4).
  Isaac-Go1-Fault-Sparse-Rough-Direct-v0
      Rough terrain, energy-based Phase B reward (paper Table 5). Warm-start it
      from a flat-terrain checkpoint.

The rough task needs its scene built with make_rough_scene(num_envs) from
go1_fault_env_cfg.py before gym.make(). The cfg default holds num_envs=1 and
would stack robots on one terrain patch.

The ids contain "Fault" so they do not clash with the ids registered by the
go1 package, which isaaclab_tasks imports in the same process.
"""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Velocity-Flat-Go1-Fault-Direct-v0",
    entry_point="isaaclab_tasks.direct.go1_fault.go1_fault_env:Go1FaultEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.direct.go1_fault.go1_fault_env_cfg:Go1FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go1RslRlPpoCfg",
    },
)

gym.register(
    id="Isaac-Go1-Fault-Sparse-Rough-Direct-v0",
    entry_point="isaaclab_tasks.direct.go1_fault.go1_fault_env_sparse_rough:Go1FaultEnvSparseRough",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.direct.go1_fault.go1_fault_env_cfg:Go1RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go1SparsePPORunnerCfg",
    },
)
