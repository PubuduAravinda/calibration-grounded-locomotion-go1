"""Configuration for the Go1 fault environment (go1_fault_env.py).

Flat terrain (Go1FlatEnvCfg) and outdoor rough terrain (Go1RoughEnvCfg).
Fault and actuator parameters (armature, Coulomb friction, viscous damping,
encoder bias) are written to the simulator in go1_fault_env.py with the stock
Isaac Lab Articulation API. The values here are the starting values only.

Joint order (Isaac Lab, type-grouped, one "legs" actuator group):
  0 FL_hip   1 FR_hip   2 RL_hip   3 RR_hip
  4 FL_th    5 FR_th    6 RL_th    7 RR_th
  8 FL_kn    9 FR_kn   10 RL_kn   11 RR_kn
RL_th (6) has the stiction fault, FR_th (5) has the range-of-motion fault.
"""

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import numpy as np
from gymnasium import spaces
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import UNITREE_GO1_CFG
from isaaclab_tasks.direct.go1_fault.go1_fault_env import push_robot_random


# =============================================================================
# Actuator
# =============================================================================
# PD gains are the gains used on the real robot (KP 35, 65, 80 Nm/rad and
# KD 4.0, 4.5, 5.0 Nm s/rad for hip, thigh and knee).
# Friction and armature below are placeholders. go1_fault_env.py overwrites
# them per joint at startup with the calibrated values.
GO1_FAULT_ACTUATOR_CFG = DCMotorCfg(
    joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],

    saturation_effort=28.0,
    effort_limit=28.0,
    velocity_limit=25.0,      # rad/s

    stiffness={
        ".*_hip_joint": 35.0,
        ".*_thigh_joint": 65.0,
        ".*_calf_joint": 80.0,
    },
    damping={
        ".*_hip_joint": 4.0,
        ".*_thigh_joint": 4.5,
        ".*_calf_joint": 5.0,
    },
    friction={
        ".*_hip_joint": 0.03,
        ".*_thigh_joint": 0.05,
        ".*_calf_joint": 0.075,
    },
    armature=0.0,
)


# =============================================================================
# Events: friction randomisation and random push
# =============================================================================
@configclass
class EventCfg:
    """Foot and body friction randomisation, and a random trunk push."""

    robot_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 1.2),
            "dynamic_friction_range": (0.7, 1.0),
            "restitution_range": (0.0, 0.05),
            "num_buckets": 32,
        },
    )

    foot_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot"),
            "static_friction_range": (0.5, 1.1),
            "dynamic_friction_range": (0.4, 0.9),
            "restitution_range": (0.0, 0.05),
            "num_buckets": 16,
        },
    )

    # Random base-velocity push every 4 to 8 s. The push grows from zero to
    # full size over the first ramp_steps environment steps, which avoids a
    # large kick right after a checkpoint is loaded. Set ramp_steps to 0 for
    # full strength from the start.
    push_robot = EventTerm(
        func=push_robot_random,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.15, 0.15),
            },
            "ramp_steps": 2000,
        },
    )


# =============================================================================
# Scene
# =============================================================================
@configclass
class Go1SceneCfg(InteractiveSceneCfg):
    """Flat ground, Go1 with contact sensors on the feet."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(400.0, 400.0)),
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DistantLightCfg(intensity=500.0, color=(1.0, 1.0, 1.0)),
    )

    robot: ArticulationCfg = UNITREE_GO1_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
        spawn=UNITREE_GO1_CFG.spawn.replace(activate_contact_sensors=True),
        init_state=UNITREE_GO1_CFG.init_state.replace(
            pos=(0.0, 0.0, 0.35),
            joint_pos={
                ".*_hip_joint": 0.1,
                ".*_thigh_joint": 0.8,
                ".*_calf_joint": -1.5,
            },
        ),
        actuators={"legs": GO1_FAULT_ACTUATOR_CFG},
    )

    # history_length=3 and track_air_time give the swing time used in the reward.
    contact_sensor = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_foot",
        update_period=0.005,
        history_length=3,
        debug_vis=True,
        track_air_time=True,
    )


# =============================================================================
# Environment (flat terrain)
# =============================================================================
@configclass
class Go1FlatEnvCfg(DirectRLEnvCfg):
    """46-D observation, 12-D action, 50 Hz policy, 500 Hz simulation."""

    episode_length_s = 20.0
    decimation = 10           # 500 Hz simulation / 10 = 50 Hz policy
    num_envs = 4096
    env_spacing = 4.0

    observation_space = spaces.Box(
        low=-np.inf, high=np.inf, shape=(46,), dtype=np.float32)
    action_space = spaces.Box(
        low=-1.0, high=1.0, shape=(12,), dtype=np.float32)
    state_space = spaces.Box(
        low=-np.inf, high=np.inf, shape=(0,), dtype=np.float32)

    # Forward velocity command 0.3 to 0.8 m/s. The yaw command is set per
    # episode in go1_fault_env.py, so the range here is left at zero.
    commands = mdp.commands.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 10.0),
        debug_vis=False,
        ranges=mdp.commands.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.3, 0.8),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.0001, 0.0001),
            heading=(-np.pi / 8, np.pi / 8),
        ),
        heading_command=False,
    )

    sim = SimulationCfg(
        dt=0.002,             # 500 Hz, matches the Go1 SDK rate
        render_interval=decimation,
        gravity=(0.0, 0.0, -9.81),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=0.7,
            dynamic_friction=0.7,
            restitution=0.0,
        ),
    )

    scene: Go1SceneCfg = Go1SceneCfg(num_envs=num_envs, env_spacing=env_spacing)
    events: EventCfg = EventCfg()


# =============================================================================
# Rough terrain
# =============================================================================
try:
    from isaaclab.terrains import TerrainGeneratorCfg
    from isaaclab.terrains.height_field import (
        HfDiscreteObstaclesTerrainCfg,
        HfPyramidSlopedTerrainCfg,
        HfRandomUniformTerrainCfg,
        HfWaveTerrainCfg,
    )
    from isaaclab.terrains.trimesh import MeshPlaneTerrainCfg
    _TERRAIN_OK = True
except ImportError:
    try:
        from isaaclab.terrains.height_field.hf_terrains_cfg import (
            HfDiscreteObstaclesTerrainCfg,
            HfPyramidSlopedTerrainCfg,
            HfRandomUniformTerrainCfg,
            HfWaveTerrainCfg,
        )
        from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
        from isaaclab.terrains.trimesh.mesh_terrains_cfg import MeshPlaneTerrainCfg
        _TERRAIN_OK = True
    except ImportError as e:
        print(f"[go1_fault_env_cfg] terrain imports failed: {e}")
        _TERRAIN_OK = False

TERRAIN_NUM_ROWS = 8      # difficulty levels, 0 is flat
TERRAIN_NUM_COLS = 20     # patches per level
TERRAIN_TOTAL_PATCHES = TERRAIN_NUM_ROWS * TERRAIN_NUM_COLS

# Terrain types used in training. Uncomment the others to add them.
ACTIVE_TERRAINS = [
    "flat",
    "gravel_light",
    "grass_wave",
    # "gravel_heavy",
    # "slope_gentle",
    # "obstacles",
    # "slope_steep",
]

ALL_TERRAIN_DEFS = {}

if _TERRAIN_OK:
    ALL_TERRAIN_DEFS = {
        "flat": MeshPlaneTerrainCfg(proportion=0.50),
        "gravel_light": HfRandomUniformTerrainCfg(
            proportion=0.25, noise_range=(0.02, 0.04), noise_step=0.01,
            border_width=0.1),
        "grass_wave": HfWaveTerrainCfg(
            proportion=0.25, amplitude_range=(0.02, 0.05), num_waves=5,
            border_width=0.1),
        "gravel_heavy": HfRandomUniformTerrainCfg(
            proportion=0.20, noise_range=(0.05, 0.08), noise_step=0.01,
            border_width=0.1),
        "slope_gentle": HfPyramidSlopedTerrainCfg(
            proportion=0.20, slope_range=(0.052, 0.213), platform_width=1.5,
            border_width=0.1),
        "obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=0.15, obstacle_height_range=(0.03, 0.12),
            obstacle_width_range=(0.10, 0.50), num_obstacles=20,
            platform_width=1.0, border_width=0.1),
        "slope_steep": HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.213, 0.364), platform_width=1.0,
            border_width=0.1),
    }

_active_sub = {k: ALL_TERRAIN_DEFS[k] for k in ACTIVE_TERRAINS
               if k in ALL_TERRAIN_DEFS}
assert len(_active_sub) > 0, f"No valid terrains in ACTIVE_TERRAINS: {ACTIVE_TERRAINS}"
print(f"[terrain] active: {list(_active_sub.keys())}")

if _TERRAIN_OK:
    OUTDOOR_TERRAIN_CFG = TerrainGeneratorCfg(
        seed=42,
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=TERRAIN_NUM_ROWS,
        num_cols=TERRAIN_NUM_COLS,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        curriculum=True,
        color_scheme="height",
        sub_terrains=_active_sub,
    )


def make_rough_scene(num_envs: int) -> "Go1RoughSceneCfg":
    """Build the rough scene with the final num_envs.

    @configclass fixes default field values when the class is defined, so
    num_envs has to be passed here, before gym.make(). If it is patched onto
    the cfg afterwards, the terrain importer uses the wrong env count and
    stacks robots on the same patch.
    """
    return Go1RoughSceneCfg(num_envs=num_envs, env_spacing=0.0)


@configclass
class Go1RoughSceneCfg(Go1SceneCfg):
    """Go1 scene with generated outdoor terrain. Build it with make_rough_scene()."""

    env_spacing: float = 0.0

    # max_init_terrain_level = 0 starts every env on the easiest level, so the
    # curriculum decides how fast the policy moves to harder terrain.
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator" if _TERRAIN_OK else "plane",
        terrain_generator=OUTDOOR_TERRAIN_CFG,
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=0.65,
            dynamic_friction=0.65,
            restitution=0.01,
        ),
        debug_vis=False,
    )


@configclass
class Go1RoughEnvCfg(Go1FlatEnvCfg):
    """Rough terrain. Inherits everything from Go1FlatEnvCfg.

    The training script rebuilds the scene with make_rough_scene(num_envs).
    """

    episode_length_s: float = 25.0
    env_spacing: float = 0.0
    scene: Go1RoughSceneCfg = Go1RoughSceneCfg(num_envs=1, env_spacing=0.0)

    # Terrain friction range, from mud (0.35) to dry gravel (0.80).
    friction_range_lo: float = 0.35
    friction_range_hi: float = 0.80

    # Steps without delay before the delay randomisation starts. This is
    # shorter than the flat default (50,000) because the rough-terrain run is
    # warm-started from a flat-terrain checkpoint that already saw delay.
    # Use the flat default when training this cfg from scratch.
    delay_phase1_end: int = 25000
