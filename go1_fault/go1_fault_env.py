"""Go1 fault environment for Isaac Lab (direct workflow).

The reward in this file is the Phase A reward of the paper (Table 4, flat
terrain, kinematic gait terms). go1_fault_env_sparse_rough.py replaces it with
the Phase B reward (Table 5).

Unitree Go1 with two real faults:
  RL_th  rear-left thigh, gearbox stiction (Coulomb and viscous friction)
  FR_th  front-right thigh, mechanical jam near full flexion

Fault and actuator parameters come from the calibration in the paper
(Table 1). They are written to the simulator with the stock Isaac Lab
Articulation API:
  armature (Ia)        write_joint_armature_to_sim
  Coulomb friction     write_joint_friction_coefficient_to_sim
  viscous damping      write_joint_damping_to_sim
Encoder bias is added to the joint-position observation. Communication
delay is a FIFO buffer on the position target.

Joint order (Isaac Lab, type-grouped):
  0 FL_hip   1 FR_hip   2 RL_hip   3 RR_hip
  4 FL_th    5 FR_th    6 RL_th    7 RR_th
  8 FL_kn    9 FR_kn   10 RL_kn   11 RR_kn
Contact sensor body order: FL, FR, RL, RR.

Observation (46): command 3, joint position offset 12, joint velocity 12,
base angular velocity 3, projected gravity 3, previous action 12,
gait frequency command 1.
Action (12): tanh offsets from the default pose, hip +-0.10 rad,
thigh and knee +-0.40 rad.
"""

import os

import numpy as np
import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.envs.mdp.commands import UniformVelocityCommand

# Delay curriculum. No delay before this many environment steps (one count
# per env.step call), then U[0, _DELAY_MAX]. With 24 steps per env and
# iteration this is about 2,083 PPO iterations. A cfg can override it with
# delay_phase1_end.
_DELAY_PHASE1_END = 50_000
_DELAY_MAX = 8            # steps at 500 Hz, 8 steps = 16 ms
_DELAY_BUF_SIZE = 10

# Base height (m) below which the episode ends.
_TERMINATE_HEIGHT = 0.18

# Weight of the foot-speed-in-contact penalty. Not part of Table 4, so off.
FOOT_DRAG_WEIGHT = 0.0


def _quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame vectors v into the frame of quaternion q (w, x, y, z).

    q: [N, 4], v: [N, 3], returns [N, 3].
    """
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w**2 - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a - b + c


def push_robot_random(env, env_ids, velocity_range: dict, ramp_steps: int = 0):
    """Random base-velocity push, used as an interval event in the cfg.

    velocity_range: {"x": (lo, hi), "y": (lo, hi), "z": (lo, hi)} in m/s.
    ramp_steps: if above 0 the push grows linearly from zero to full size
    over this many environment steps (useful for warm-started runs).
    """
    if len(env_ids) == 0:
        return
    robot = env.scene["robot"]
    n = len(env_ids)

    ramp_scale = 1.0
    if ramp_steps > 0:
        step = getattr(env, "_global_step", ramp_steps)
        ramp_scale = min(1.0, step / ramp_steps)

    vx_lo, vx_hi = velocity_range.get("x", (0.0, 0.0))
    vy_lo, vy_hi = velocity_range.get("y", (0.0, 0.0))
    vz_lo, vz_hi = velocity_range.get("z", (0.0, 0.0))

    push = torch.zeros(n, 3, device=env.device)
    push[:, 0] = torch.empty(n, device=env.device).uniform_(vx_lo, vx_hi)
    push[:, 1] = torch.empty(n, device=env.device).uniform_(vy_lo, vy_hi)
    push[:, 2] = torch.empty(n, device=env.device).uniform_(vz_lo, vz_hi)
    push *= ramp_scale

    new_vel = robot.data.root_vel_w[env_ids].clone()   # [n, 6] linear + angular
    new_vel[:, 0:3] += push
    robot.write_root_velocity_to_sim(new_vel, env_ids)

    # Print about every 100th call, the event fires often with many envs.
    push_robot_random.call_count = getattr(push_robot_random, "call_count", 0) + 1
    if push_robot_random.call_count % 100 == 0:
        step = getattr(env, "_global_step", -1)
        m = push.mean(dim=0).cpu().tolist()
        print(f"  [PUSH] call {push_robot_random.call_count}  step {step}  "
              f"n_envs {n}  mean_dv=({m[0]:+.2f}, {m[1]:+.2f}, {m[2]:+.2f}) m/s  "
              f"ramp {ramp_scale:.2f}", flush=True)


class Go1FaultEnv(DirectRLEnv):

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._delay_phase1_end = int(getattr(cfg, "delay_phase1_end", _DELAY_PHASE1_END))

        print("\n" + "=" * 72)
        print("Go1FaultEnv: Phase A reward (flat terrain, kinematic)")
        print(f"  Delay: 0 ms until step {self._delay_phase1_end}, then U[0, {_DELAY_MAX}] steps")
        print("=" * 72 + "\n")

        _n = self.num_envs
        _j = 12
        _zero = torch.zeros(_n, _j, device=self.device)

        # ---- Armature (Ia), kg m^2 ------------------------------------------
        # PACE fit per joint. The calf values are half of the PACE fit, which
        # matched the knee tracking error measured on the real robot better.
        self._robot.write_joint_armature_to_sim(_zero)
        Ia = torch.tensor([
            0.0026, 0.0037, 0.0029, 0.0031,
            0.0052, 0.0045, 0.1343, 0.0064,
            0.0070, 0.0080, 0.0065, 0.0070,
        ], device=self.device).unsqueeze(0).expand(_n, -1)
        self._robot.write_joint_armature_to_sim(Ia)

        # ---- Coulomb friction (tau_f), Nm -----------------------------------
        # RL_th is set to the PACE fit (4.944 Nm), the upper end of the
        # per-episode fault range.
        self._tau_f_nominal = torch.tensor([
            0.026, 0.028, 0.029, 0.031,
            0.052, 0.044, 4.944, 0.045,
            0.070, 0.071, 0.078, 0.079,
        ], device=self.device)
        tau_f_init = self._tau_f_nominal.unsqueeze(0).expand(_n, -1)
        self._tau_fn = None
        for _fn in ("write_joint_friction_coefficient_to_sim",
                    "write_joint_friction_to_sim"):
            if hasattr(self._robot, _fn):
                getattr(self._robot, _fn)(tau_f_init)
                self._tau_fn = _fn
                break

        # Check that the friction write accepts env_ids (needed for the
        # per-episode fault level). Older Isaac Lab versions do not.
        self._friction_env_ids_ok = False
        if self._tau_fn is not None:
            try:
                _t = torch.zeros(1, 12, device=self.device)
                _t[0] = self._tau_f_nominal
                getattr(self._robot, self._tau_fn)(
                    _t, env_ids=torch.tensor([0], device=self.device))
                getattr(self._robot, self._tau_fn)(tau_f_init)
                self._friction_env_ids_ok = True
                print("  [API] per-episode friction randomisation supported")
            except TypeError:
                print("  [API] per-episode friction randomisation not supported,"
                      " only viscous damping is randomised")

        # ---- Viscous damping (d), Nm s/rad ----------------------------------
        self._d_nominal = torch.tensor([
            0.039, 0.040, 0.040, 0.042,
            0.045, 0.050, 3.459, 0.050,
            0.124, 0.092, 0.108, 0.108,
        ], device=self.device)
        self._d_live = self._d_nominal.unsqueeze(0).expand(_n, -1).clone()
        self._robot.write_joint_damping_to_sim(self._d_live)

        # Friction and damping act inside PhysX, so they do not appear in
        # robot.data.applied_torque. The live values are kept here for the
        # mechanical power term in the rough-terrain reward.
        self._tau_f_live = self._tau_f_nominal.unsqueeze(0).expand(_n, -1).clone()

        # ---- Encoder bias (q_b), rad, added to the position observation ------
        self._bias_values = torch.tensor([
            -0.006, -0.002, -0.005,  0.004,
            -0.018, -0.022,  0.063, -0.020,
            -0.001, -0.011,  0.012, -0.021,
        ], device=self.device)

        # ---- FR_th position cap ---------------------------------------------
        # Target cap is the default position plus 0.02 rad (0.82 rad). The jam
        # begins at about 0.82 rad. The crash limit (0.85 rad) ends the episode
        # only when fr_crash_termination is set in the cfg.
        self._fr_th_max_delta = 0.02
        self._fr_th_crash_limit = 0.85
        self._fr_crash_termination = bool(getattr(cfg, "fr_crash_termination", False))

        self.command_manager = UniformVelocityCommand(cfg=self.cfg.commands, env=self)

        self._actions = torch.zeros(_n, _j, device=self.device)
        self._prev_actions = torch.zeros_like(self._actions)
        self._prev_prev_actions = torch.zeros_like(self._actions)
        self._target_pos = torch.zeros_like(self._actions)

        self._delay_buf = torch.zeros(_DELAY_BUF_SIZE, _n, _j, device=self.device)
        self._delay_ptr = 0
        self._env_delays = torch.zeros(_n, dtype=torch.long, device=self.device)

        # ---- PD gains and their randomisation -------------------------------
        self._kp_nominal = torch.tensor(
            [35., 35., 35., 35., 65., 65., 65., 65., 80., 80., 80., 80.],
            device=self.device)
        self._kd_nominal = torch.tensor(
            [4.0, 4.0, 4.0, 4.0, 4.5, 4.5, 4.5, 4.5, 5.0, 5.0, 5.0, 5.0],
            device=self.device)
        self._kp_live = self._kp_nominal.unsqueeze(0).expand(_n, -1).clone()

        # Hip and thigh +-25%, knee +-20%.
        self._kp_dr_hip_th_lo = 0.75
        self._kp_dr_hip_th_hi = 1.25
        self._kp_dr_kn_lo = 0.80
        self._kp_dr_kn_hi = 1.20
        self._kd_dr_hip_th_lo = 0.75
        self._kd_dr_hip_th_hi = 1.25
        self._kd_dr_kn_lo = 0.80
        self._kd_dr_kn_hi = 1.20

        # ---- Per-joint weights for the action rate and jerk terms -----------
        # Hip and knee from the bandwidth test (3.1 Hz and 5.5 Hz).
        # FR_th is raised (range-limited joint, smooth and cautious motion).
        # RL_th is lowered (force-limited joint, a sharp push is needed to
        # break stiction).
        self._rate_weights = torch.tensor([
            1.500, 1.500, 1.500, 1.500,
            0.900, 1.800, 0.150, 0.900,
            0.564, 0.564, 0.564, 0.564,
        ], device=self.device)

        # ---- Action limits around the default pose --------------------------
        self._delta_soft_lo = torch.tensor(
            [-0.10, -0.10, -0.10, -0.10,
             -0.40, -0.40, -0.40, -0.40,
             -0.40, -0.40, -0.40, -0.40], device=self.device)
        self._delta_soft_hi = torch.tensor(
            [ 0.10,  0.10,  0.10,  0.10,
              0.40,  0.40,  0.40,  0.40,
              0.40,  0.40,  0.40,  0.40], device=self.device)

        # self._delta_soft_lo = torch.tensor(
        #     [-0.08, -0.08, -0.08, -0.08,
        #      -0.35, -0.35, -0.35, -0.35,
        #      -0.35, -0.35, -0.35, -0.35], device=self.device)
        # self._delta_soft_hi = torch.tensor(
        #     [ 0.08,  0.08,  0.08,  0.08,
        #       0.35,  0.35,  0.35,  0.35,
        #       0.35,  0.35,  0.35,  0.35], device=self.device)

        # RL_th fault level of each env, 0 = healthy, 1 = full fault.
        self._rl_fault_level = torch.ones(_n, device=self.device)

        self._prev_feet_contact = torch.zeros(_n, 4, device=self.device)

        # ---- Gait frequency command, U[1.5, 3.0] Hz per episode -------------
        self._episode_f_cmd = torch.full((_n,), 2.0, device=self.device)
        self._f_cmd_lo = 1.5
        self._f_cmd_hi = 3.0

        # ---- Yaw command mix: straight, left or right per episode -----------
        self._wz_cmd = torch.zeros(_n, device=self.device)
        self._episode_wz = torch.zeros(_n, device=self.device)
        self._WZ_STRAIGHT_PROB = float(getattr(cfg, "wz_straight_prob", 0.50))
        self._WZ_LEFT_BIAS = float(getattr(cfg, "wz_left_bias", 0.50))
        self._WZ_MAX = 0.30
        self._wz_reset_count = 0
        expected_std = self._WZ_MAX * (1.0 - self._WZ_STRAIGHT_PROB) ** 0.5 / 3.0**0.5
        print(f"  [YAW MIX] straight {self._WZ_STRAIGHT_PROB:.0%}  "
              f"left share of turns {self._WZ_LEFT_BIAS:.0%}  "
              f"max +-{self._WZ_MAX:.2f} rad/s  expected std {expected_std:.3f} rad/s")

        # ---- Terrain height offset ------------------------------------------
        self._terrain_z = self.scene.env_origins[:, 2].clone()
        is_rough = self._terrain_z.abs().max().item() > 0.01
        print(f"  [TERRAIN] {'rough, heights relative to env origin' if is_rough else 'flat'}")

        # ---- Per-episode terrain friction randomisation ---------------------
        self._friction_lo = float(getattr(cfg, "friction_range_lo", 0.70))
        self._friction_hi = float(getattr(cfg, "friction_range_hi", 0.80))
        self._friction_dr_enabled = abs(self._friction_hi - self._friction_lo) > 0.05
        if self._friction_dr_enabled:
            print(f"  [FRICTION] terrain range [{self._friction_lo:.2f}, {self._friction_hi:.2f}]")

        # ---- Episode reward sums (for logging) ------------------------------
        _rk = ["lin_vel", "ang_vel", "lateral", "alive", "trot", "foot_clear",
               "upright", "ang_vel_xy", "lin_vel_z", "torques", "action_rate",
               "action_jerk", "hip_reg", "hip_sat", "fr_binding", "wz_excess",
               "foot_drag", "fall"]
        self._ep_sums = {k: torch.zeros(_n, device=self.device) for k in _rk}

        # ---- Foot body ids --------------------------------------------------
        try:
            _fl, _ = self._robot.find_bodies("FL_foot")
            _fr, _ = self._robot.find_bodies("FR_foot")
            _rl, _ = self._robot.find_bodies("RL_foot")
            _rr, _ = self._robot.find_bodies("RR_foot")
            self._foot_body_ids = [_fl[0], _fr[0], _rl[0], _rr[0]]
        except Exception as e:
            self._foot_body_ids = None
            print(f"  [FOOT IDS] not found ({e}), foot-based rewards unavailable")

        # ---- Simulation log for env 0, saved as .npz by the play script -----
        N = 2000
        self._sim_log_maxsteps = N
        self._slog = {
            k: np.zeros((N, s) if s > 1 else N, np.float32)
            for k, s in [("obs_raw", 46), ("tanh_delta", 12), ("raw_net", 12),
                         ("target_q", 12), ("actual_q", 12), ("actual_qd", 12),
                         ("proj_grav", 3), ("ang_vel", 3), ("lin_vel", 3),
                         ("cmd", 3), ("contact", 4), ("tilt_deg", 1), ("reward", 1),
                         ("terrain_level", 1)]
        }
        self._slog_step = 0
        self._slog_active = False

        # GO1_EVAL_PHASE2=1 starts at the end of the no-delay phase, so
        # evaluation runs already see the delay.
        self._global_step = (self._delay_phase1_end
                             if os.environ.get("GO1_EVAL_PHASE2") == "1" else 0)

        # ---- Observation noise ----------------------------------------------
        # Standard deviation per observation channel, from the calibration
        # (Table 1). Command, previous action and gait frequency have no noise.
        self._obs_noise_std = torch.tensor([
            0.0, 0.0, 0.0,
            0.000132, 0.001016, 0.000132, 0.000132,
            0.000061, 0.000061, 0.000061, 0.000061,
            0.000070, 0.000070, 0.000070, 0.000070,
            0.008715, 0.008715, 0.008715, 0.008715,
            0.008554, 0.008554, 0.008554, 0.008554,
            0.005621, 0.005621, 0.005621, 0.005621,
            0.01689, 0.00606, 0.01315,
            0.03086, 0.06381, 0.04405,
            *([0.0] * 12),
            0.0,
        ], device=self.device)

        self._obs_noise_enabled = True
        self._prev_act_init_scale = 0.3
        self.last_obs = None

        print(f"  [FAULT] RL_th  Ia {Ia[0, 6]:.4f}  tau_f up to {self._tau_f_nominal[6]:.3f} Nm  "
              f"d up to {self._d_nominal[6]:.3f} Nm s/rad")
        print(f"  [FAULT] FR_th  target cap {0.800 + self._fr_th_max_delta:.3f} rad  "
              f"binding penalty from 0.790 rad  crash limit {self._fr_th_crash_limit:.3f} rad")
        print(f"  [RATE]  weights RL_th {self._rate_weights[6]:.3f}  "
              f"FR_th {self._rate_weights[5]:.3f}  hip {self._rate_weights[0]:.3f}")
        print(f"  [RANGE] hip +-{self._delta_soft_hi[0]:.2f}  "
              f"thigh and knee +-{self._delta_soft_hi[4]:.2f} rad")

    # =========================================================================
    # Scene
    # =========================================================================
    def _setup_scene(self):
        self._robot = self.scene["robot"]

        import isaaclab.sim as sim_utils
        import omni.usd
        try:
            from pxr import Gf, UsdGeom, UsdLux
            stage = omni.usd.get_context().get_stage()

            sun_prim = stage.DefinePrim("/World/Lights/SunLight", "DistantLight")
            sun = UsdLux.DistantLight(sun_prim)
            sun.CreateIntensityAttr(10000.0)
            sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.90))
            sun.CreateAngleAttr(0.53)
            UsdGeom.Xformable(sun_prim).MakeMatrixXform().Set(
                Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0.2, 0.1), 45.0)))

            sky_prim = stage.DefinePrim("/World/Lights/SkyLight", "DomeLight")
            sky = UsdLux.DomeLight(sky_prim)
            sky.CreateIntensityAttr(1500.0)
            sky.CreateColorAttr(Gf.Vec3f(0.6, 0.7, 0.95))
        except Exception as e:
            print(f"[LIGHT] USD lights not available ({e}), using a dome light")
            try:
                _dome = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.85, 0.88, 1.0))
                _dome.func("/World/Lights/SkyLight", _dome)
            except Exception as e2:
                print(f"[LIGHT] no light could be created ({e2})")

        print("-" * 60 + "\nActuator check\n" + "-" * 60)
        for name, act in (getattr(self._robot, "_actuators", None) or {}).items():
            kp = getattr(act, "stiffness", None)
            kd = getattr(act, "damping", None)
            print(f"  [{name}]  KP {kp[0, 0].item() if kp is not None else 'N/A':5.1f}"
                  f"  KD {kd[0, 0].item() if kd is not None else 'N/A':4.1f}"
                  f"  d[RL_th] {self._d_live[0, 6].item():6.3f}")
        try:
            sensor = self.scene.sensors["contact_sensor"]
            print(f"  [contact sensor] bodies {sensor.body_names}  (expected FL FR RL RR)")
        except Exception:
            pass
        print("-" * 60 + "\n")

    # =========================================================================
    # Action
    # =========================================================================
    def _pre_physics_step(self, actions: torch.Tensor):
        a = actions.clone()
        _mid = (self._delta_soft_hi + self._delta_soft_lo) * 0.5
        _half = (self._delta_soft_hi - self._delta_soft_lo) * 0.5
        a = _mid + _half * torch.tanh(a)
        self._prev_prev_actions[:] = self._prev_actions
        self._prev_actions[:] = self._actions
        self._actions[:] = a
        self._target_pos = self._actions + self._robot.data.default_joint_pos

        # FR_th: cap the commanded target below the jam point.
        fr_th_max = self._robot.data.default_joint_pos[:, 5] + self._fr_th_max_delta
        self._target_pos[:, 5] = torch.minimum(self._target_pos[:, 5], fr_th_max)

        # Communication delay as a ring buffer (FIFO).
        self._delay_buf[self._delay_ptr] = self._target_pos.clone()
        read_ptrs = (self._delay_ptr - self._env_delays) % _DELAY_BUF_SIZE
        idx = read_ptrs.view(1, self.num_envs, 1).expand(1, self.num_envs, 12)
        delayed = self._delay_buf.gather(0, idx).squeeze(0)
        no_delay = (self._env_delays == 0).unsqueeze(-1)
        cmd_to_send = torch.where(no_delay, self._target_pos, delayed)
        self._delay_ptr = (self._delay_ptr + 1) % _DELAY_BUF_SIZE
        self._robot.set_joint_position_target(cmd_to_send)

    def _apply_action(self):
        pass

    # =========================================================================
    # Observation
    # =========================================================================
    def _get_observations(self) -> dict:
        f_cmd_norm = ((self._episode_f_cmd - self._f_cmd_lo)
                      / (self._f_cmd_hi - self._f_cmd_lo)).unsqueeze(1)

        cmd_obs = self.command_manager.command[:, :3].clone()
        cmd_obs[:, 2] = self._episode_wz

        joint_pos_offset = (self._robot.data.joint_pos
                            - self._robot.data.default_joint_pos
                            + self._bias_values)

        obs = torch.cat([
            cmd_obs,                                                    # 0:3
            joint_pos_offset,                                           # 3:15
            torch.clamp(self._robot.data.joint_vel, -5.0, 5.0),         # 15:27
            torch.clamp(self._robot.data.root_ang_vel_b, -5.0, 5.0),    # 27:30
            self._robot.data.projected_gravity_b,                       # 30:33
            self._prev_actions,                                         # 33:45
            f_cmd_norm,                                                 # 45
        ], dim=-1)
        if self._obs_noise_enabled:
            obs = obs + torch.randn_like(obs) * self._obs_noise_std
        return {"policy": obs}

    # =========================================================================
    # Reward (Phase A, flat terrain, kinematic; paper Table 4)
    # =========================================================================
    def _get_rewards(self):
        lin_vel = self._robot.data.root_lin_vel_b
        ang_vel = self._robot.data.root_ang_vel_b
        gravity = self._robot.data.projected_gravity_b
        height = self._robot.data.root_pos_w[:, 2]
        cmd = self.command_manager.command
        tilt = torch.sqrt(gravity[:, 0]**2 + gravity[:, 1]**2)
        height_rel = height - self._terrain_z

        # Foot contact. Body order FL, FR, RL, RR.
        contact_fz = self.scene.sensors["contact_sensor"].data.net_forces_w[:, :, 2]
        feet_contact = (contact_fz > 1.0).float()
        n_contact = feet_contact.sum(dim=1)

        # Trot-contact gate on the velocity reward: 1.0 with two feet down,
        # 0.65 with one or three, 0.3 with none or four.
        gait_quality = torch.clamp(1.0 - torch.abs(n_contact - 2.0) / 2.0, 0.0, 1.0)
        gait_gate = 0.30 + 0.70 * gait_quality

        # Speed gates: 0 to 1 as the forward speed (alive) or the horizontal
        # speed (gait terms) reaches 0.2 m/s.
        vel_gate = torch.clamp(lin_vel[:, 0] / 0.2, 0.0, 1.0)
        vel_gate_gait = torch.clamp(torch.norm(lin_vel[:, :2], dim=1) / 0.2, 0.0, 1.0)

        # Tracking: forward velocity (gated) and yaw rate.
        r_lin_vel = 1.5 * torch.exp(-(lin_vel[:, 0] - cmd[:, 0])**2 / 0.25) * gait_gate
        r_ang_vel = 1.0 * torch.exp(-(ang_vel[:, 2] - self._episode_wz)**2 / 0.25)

        # Sideways velocity.
        r_lateral = -3.5 * lin_vel[:, 1]**2

        # Alive, upright, fall.
        r_alive = 0.3 * vel_gate * ((height_rel > 0.26) & (tilt < 0.3)).float()
        r_upright = -1.5 * (gravity[:, 0]**2 + gravity[:, 1]**2)
        r_fall = -10.0 * (height_rel < 0.18).float()

        # Body motion and effort.
        r_ang_vel_xy = -0.08 * (ang_vel[:, 0]**2 + ang_vel[:, 1]**2)
        r_lin_vel_z = -4.0 * lin_vel[:, 2]**2
        r_torques = -1e-5 * torch.sum(self._robot.data.applied_torque**2, dim=1)

        # Smoothness: per-joint weighted action rate and jerk.
        d1 = self._actions - self._prev_actions
        d2 = self._actions - 2 * self._prev_actions + self._prev_prev_actions
        r_action_rate = -1.0 * torch.sum(self._rate_weights * d1**2, dim=1)
        r_action_jerk = -0.5 * torch.sum(self._rate_weights * d2**2, dim=1)

        # Hip actions: squared and saturation (above 0.06 rad).
        r_hip_reg = -1.5 * torch.sum(self._actions[:, :4]**2, dim=1)
        hip_excess = torch.clamp(torch.abs(self._actions[:, :4]) - 0.06, 0.0)
        r_hip_sat = -4.0 * torch.sum(hip_excess, dim=1)

        # Yaw rate above 1.5 times the command.
        wz_excess = torch.clamp(
            ang_vel[:, 2].abs() - self._episode_wz.abs() * 1.5, min=0.0)
        r_wz_excess = -0.5 * wz_excess**2

        # FR_th binding: penalty on the measured position, stronger in turns.
        fr_th_q = self._robot.data.joint_pos[:, 5]
        fr_prox = torch.clamp((fr_th_q - 0.790) / 0.070, 0.0, 1.0)
        wz_scale = torch.clamp(self._episode_wz.abs() / self._WZ_MAX, 0.0, 1.0)
        r_fr_binding = -(2.0 + 1.5 * wz_scale) * fr_prox**2

        # Gait: swing time at touchdown above the target for the commanded
        # frequency, diagonal contrast, and a penalty for three or more feet down.
        first_touch = (feet_contact - self._prev_feet_contact).clamp(min=0.0)
        self._prev_feet_contact[:] = feet_contact.detach()

        last_air = self.scene.sensors["contact_sensor"].data.last_air_time[:, :4]
        target_swing = (1.0 / (2.0 * self._episode_f_cmd)).unsqueeze(1)
        r_air_time = 15.0 * torch.sum(
            torch.relu(last_air - target_swing) * first_touch, dim=1) * vel_gate_gait

        diag1 = (feet_contact[:, 0] + feet_contact[:, 3]) * 0.5   # FL + RR
        diag2 = (feet_contact[:, 1] + feet_contact[:, 2]) * 0.5   # FR + RL
        r_trot_bias = 0.2 * torch.abs(diag1 - diag2)
        r_trot_penalty = -0.4 * (n_contact >= 3).float()
        r_trot = r_air_time + r_trot_bias + r_trot_penalty

        # Foot clearance in swing, front legs 3.0, rear legs 1.5.
        r_foot_clear = torch.zeros(self.num_envs, device=self.device)
        r_foot_drag = torch.zeros(self.num_envs, device=self.device)
        if self._foot_body_ids is not None:
            foot_pos = self._robot.data.body_pos_w[:, self._foot_body_ids, :]
            foot_z_rel = foot_pos[:, :, 2] - self.scene.env_origins[:, 2].unsqueeze(1)
            swing_mask = 1.0 - feet_contact
            clearance_w = torch.tensor([3.0, 3.0, 1.5, 1.5], device=self.device)
            clearance = torch.clamp(foot_z_rel, 0.0, 0.12)
            r_foot_clear = torch.sum(
                swing_mask * clearance * clearance_w.unsqueeze(0), dim=1) * vel_gate_gait

            # Penalty on foot speed while in contact. Set FOOT_DRAG_WEIGHT to
            # 0 to remove it. It is not listed in Table 4.
            if FOOT_DRAG_WEIGHT != 0.0:
                foot_vel = self._robot.data.body_vel_w[:, self._foot_body_ids, :]
                foot_speed_xy = torch.norm(foot_vel[:, :, :2], dim=-1)
                r_foot_drag = FOOT_DRAG_WEIGHT * torch.sum(
                    feet_contact * foot_speed_xy, dim=1)

        for k, v in zip(
            ["lin_vel", "ang_vel", "lateral", "alive", "trot", "foot_clear",
             "upright", "ang_vel_xy", "lin_vel_z", "torques", "action_rate",
             "action_jerk", "hip_reg", "hip_sat", "fr_binding", "wz_excess",
             "foot_drag", "fall"],
            [r_lin_vel, r_ang_vel, r_lateral, r_alive, r_trot, r_foot_clear,
             r_upright, r_ang_vel_xy, r_lin_vel_z, r_torques, r_action_rate,
             r_action_jerk, r_hip_reg, r_hip_sat, r_fr_binding, r_wz_excess,
             r_foot_drag, r_fall]
        ):
            self._ep_sums[k] += v

        return self.step_dt * (
            r_lin_vel + r_ang_vel + r_lateral + r_alive + r_trot + r_foot_clear
            + r_upright + r_ang_vel_xy + r_lin_vel_z + r_torques
            + r_action_rate + r_action_jerk + r_hip_reg + r_hip_sat
            + r_fr_binding + r_wz_excess + r_foot_drag
        ) + r_fall

    # =========================================================================
    # Termination
    # =========================================================================
    def _get_dones(self):
        g = self._robot.data.projected_gravity_b
        height = self._robot.data.root_pos_w[:, 2]
        tilt = torch.sqrt(g[:, 0]**2 + g[:, 1]**2)
        height_rel = height - self._terrain_z
        # Trunk inclination above 0.8 rad, base height below the limit, or
        # upside down. The FR_th crash limit ends the episode only when
        # fr_crash_termination is set in the cfg.
        terminated = (tilt > 0.8) | (height_rel < _TERMINATE_HEIGHT) | (g[:, 2] > 0.3)
        if self._fr_crash_termination:
            terminated = terminated | (self._robot.data.joint_pos[:, 5]
                                       > self._fr_th_crash_limit)
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, truncated

    # =========================================================================
    # Reset
    # =========================================================================
    def _reset_idx(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return

        if self._global_step % 200 == 0 and self._global_step > 0:
            print(f"\n=== Episode reward sums at step {self._global_step} ===")
            for k, v in self._ep_sums.items():
                print(f"  {k:14s}: {v[env_ids].mean().item():+.3f}")
            d = self._env_delays.float()
            print(f"  [delay] mean {d.mean():.2f}  max {d.max():.0f}")
            print("=" * 40)

        n = len(env_ids)
        actuator = self._robot.actuators["legs"]

        super()._reset_idx(env_ids)
        self.command_manager.reset(env_ids)

        # Yaw command: straight, left or right.
        _n_reset = len(env_ids)
        _is_turning = torch.rand(_n_reset, device=self.device) >= self._WZ_STRAIGHT_PROB
        _is_left = torch.rand(_n_reset, device=self.device) < self._WZ_LEFT_BIAS
        _wz_mag = torch.rand(_n_reset, device=self.device) * self._WZ_MAX
        _wz_turn = torch.where(_is_left, _wz_mag, -_wz_mag)
        _wz_assign = torch.where(
            _is_turning, _wz_turn, torch.zeros(_n_reset, device=self.device))
        self._wz_cmd[env_ids] = _wz_assign
        self._episode_wz[env_ids] = _wz_assign
        self._wz_reset_count += _n_reset

        # PD gain randomisation.
        kp_scale = torch.ones(n, 12, device=self.device)
        kp_scale[:, :8] = torch.empty(n, 8, device=self.device).uniform_(
            self._kp_dr_hip_th_lo, self._kp_dr_hip_th_hi)
        kp_scale[:, 8:] = torch.empty(n, 4, device=self.device).uniform_(
            self._kp_dr_kn_lo, self._kp_dr_kn_hi)
        # RL_th: 5 to 40% below nominal. The real joint responds less than the
        # simulation at nominal gain because of the stiction compliance gap.
        kp_scale[:, 6] = torch.empty(n, device=self.device).uniform_(0.60, 0.95)

        new_kp = self._kp_nominal.unsqueeze(0) * kp_scale
        actuator.stiffness[env_ids] = new_kp
        self._kp_live[env_ids] = new_kp

        kd_scale = torch.ones(n, 12, device=self.device)
        kd_scale[:, :8] = torch.empty(n, 8, device=self.device).uniform_(
            self._kd_dr_hip_th_lo, self._kd_dr_hip_th_hi)
        kd_scale[:, 8:] = torch.empty(n, 4, device=self.device).uniform_(
            self._kd_dr_kn_lo, self._kd_dr_kn_hi)
        actuator.damping[env_ids] = self._kd_nominal.unsqueeze(0) * kd_scale

        # RL_th fault exposure. One severity level per episode, U(0, 1), scales
        # viscous damping and Coulomb friction from the healthy value to the
        # full PACE value.
        rl_fault_level = torch.rand(n, device=self.device)
        self._rl_fault_level[env_ids] = rl_fault_level

        d_full = self._d_nominal[6].item()        # 3.459
        d_healthy = 0.048
        rl_d_values = d_healthy + rl_fault_level * (d_full - d_healthy)

        d_reset = self._d_nominal.unsqueeze(0).expand(n, -1).clone()
        d_reset[:, 6] = rl_d_values
        self._robot.write_joint_damping_to_sim(d_reset, env_ids=env_ids)
        self._d_live[env_ids] = d_reset

        tau_f_healthy = 0.007
        tau_f_full = self._tau_f_nominal[6].item()   # 4.944
        rl_tau_f_values = tau_f_healthy + rl_fault_level * (tau_f_full - tau_f_healthy)

        if self._friction_env_ids_ok and self._tau_fn is not None:
            tau_f_reset = self._tau_f_nominal.unsqueeze(0).expand(n, -1).clone()
            tau_f_reset[:, 6] = rl_tau_f_values
            getattr(self._robot, self._tau_fn)(tau_f_reset, env_ids=env_ids)
            self._tau_f_live[env_ids] = tau_f_reset

        # Gait frequency command.
        self._episode_f_cmd[env_ids] = (
            self._f_cmd_lo
            + torch.rand(n, device=self.device) * (self._f_cmd_hi - self._f_cmd_lo)
        )

        # Delay randomisation.
        if self._global_step < self._delay_phase1_end:
            self._env_delays[env_ids] = 0
        else:
            if self._global_step == self._delay_phase1_end:
                print(f"\n  [delay] randomisation on from step {self._global_step}, "
                      f"U[0, {_DELAY_MAX}] steps")
            self._env_delays[env_ids] = torch.randint(
                0, _DELAY_MAX + 1, (n,), device=self.device, dtype=torch.long)

        # Terrain curriculum (does nothing on flat terrain).
        try:
            terrain = self.scene.terrain
            if hasattr(terrain, "terrain_levels") and hasattr(terrain, "update_terrain_levels"):
                ep_lens = self.episode_length_buf[env_ids]
                succeeded = ep_lens >= (self.max_episode_length - 5)
                fell_fast = ep_lens < 50
                move = torch.zeros(n, dtype=torch.long, device=self.device)
                move[succeeded] = 1
                move[fell_fast] = -1
                terrain.update_terrain_levels(env_ids, move)
                self._terrain_z[env_ids] = self.scene.env_origins[env_ids, 2]

                if self._global_step % 200 == 0 and self._global_step > 0:
                    lv = terrain.terrain_levels.float()
                    print(f"  [terrain curriculum] level mean {lv.mean().item():.2f}  "
                          f"min {lv.min().item():.0f}  max {lv.max().item():.0f}")
        except Exception:
            pass

        if self._global_step % 200 == 0 and self._global_step > 0:
            fl_mean = self._rl_fault_level.mean().item()
            fl_low = (self._rl_fault_level < 0.33).sum().item()
            fl_high = (self._rl_fault_level > 0.67).sum().item()
            print(f"  [RL_th] fault level mean {fl_mean:.2f}  "
                  f"low (<0.33) {fl_low}  high (>0.67) {fl_high} envs")
            vf6 = self._d_live[:, 6]
            print(f"  [RL_th] d mean {vf6.mean():.3f}  min {vf6.min():.3f}  max {vf6.max():.3f}")
            fr_th_now = self._robot.data.joint_pos[:, 5]
            n_near = (fr_th_now > self._fr_th_crash_limit - 0.02).sum().item()
            print(f"  [FR_th] envs within 2 cm of the crash limit: {n_near}")

        # Reset state.
        _mid = (self._delta_soft_hi + self._delta_soft_lo) * 0.5
        _half = (self._delta_soft_hi - self._delta_soft_lo) * 0.5
        _rand = (_mid + _half * self._prev_act_init_scale
                 * (torch.rand(n, 12, device=self.device) * 2 - 1))
        self._actions[env_ids] = _rand
        self._prev_actions[env_ids] = _rand
        self._prev_prev_actions[env_ids] = _rand
        self._target_pos[env_ids] = self._robot.data.default_joint_pos[env_ids]
        self._prev_feet_contact[env_ids] = 0.0

        for i in range(_DELAY_BUF_SIZE):
            self._delay_buf[i, env_ids] = self._robot.data.default_joint_pos[env_ids]
        for k in self._ep_sums:
            self._ep_sums[k][env_ids] = 0.0

        joint_pos = self._robot.data.default_joint_pos[env_ids].clone()
        joint_pos += (torch.rand_like(joint_pos) - 0.5) * 0.05
        root_state = self._robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] = self.scene.env_origins[env_ids]
        root_state[:, 2] += 0.35
        root_state[:, 3:7] = torch.tensor([1., 0., 0., 0.], device=self.device)
        root_state[:, 7:13] = 0.0
        self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(
            joint_pos, torch.zeros_like(joint_pos), None, env_ids)

    # =========================================================================
    # Step: periodic debug print and .npz logging for env 0
    # =========================================================================
    def step(self, action):
        self._global_step += 1

        if self._global_step % 500 == 0:
            idx = 0
            act = self._robot.actuators["legs"]
            ph = ("delay on" if self._global_step >= self._delay_phase1_end
                  else f"no delay until step {self._delay_phase1_end}")
            print(f"\n{'=' * 80}")
            print(f"[DEBUG] step {self._global_step} | {ph} | "
                  f"cmd_vx {self.command_manager.command[idx, 0]:.2f}  "
                  f"episode_wz {self._episode_wz[idx]:.3f}  "
                  f"({'turning' if abs(self._episode_wz[idx].item()) > 0.02 else 'straight'})")

            kp0 = act.stiffness[0].cpu().numpy().round(1)
            print(f"  KP env0: {kp0}")

            d_delays = self._env_delays.float()
            if self._global_step >= self._delay_phase1_end:
                print(f"  delay mean {d_delays.mean():.1f} steps ({d_delays.mean().item() * 2:.0f} ms)")
            else:
                print("  delay 0 ms")

            vf = self._d_live[:, 6]
            print(f"  RL_th d: mean {vf.mean():.3f}  min {vf.min():.3f}  max {vf.max():.3f}")
            fl = self._rl_fault_level
            print(f"  RL_th fault level: mean {fl.mean():.2f}  "
                  f"low {(fl < 0.33).sum().item()}  high {(fl > 0.67).sum().item()} envs")

            if self.last_obs is not None:
                gv = self.last_obs[30:33]
                tilt_d = float(torch.sqrt(gv[0]**2 + gv[1]**2).item()) * 57.3
                print(f"  projected gravity {gv.cpu().numpy()}  tilt {tilt_d:.1f} deg")

            tgt = self._target_pos[idx].cpu().numpy()
            aq = self._robot.data.joint_pos[idx].cpu().numpy()
            te = np.abs(aq - tgt)
            JN = ["FL_h", "FR_h", "RL_h", "RR_h",
                  "FL_th", "FR_th", "RL_th", "RR_th",
                  "FL_kn", "FR_kn", "RL_kn", "RR_kn"]
            print(f"  tracking error mean {te.mean():.4f}  max {te.max():.4f} ({JN[te.argmax()]})")
            da_rl = float((self._actions[idx, 6] - self._prev_actions[idx, 6]).abs().item())
            da_fr = float((self._actions[idx, 5] - self._prev_actions[idx, 5]).abs().item())
            print(f"  |delta action| RL_th {da_rl:.4f}  FR_th {da_fr:.4f}")

            lv = self._robot.data.root_lin_vel_b[idx, 0].item()
            print(f"  forward speed {lv:.3f} m/s")

            fr_th_act = self._robot.data.joint_pos[idx, 5].item()
            print(f"  FR_th target {self._target_pos[idx, 5].item():.3f}  "
                  f"actual {fr_th_act:.3f}  crash limit {self._fr_th_crash_limit:.3f}"
                  f"{'  CRASH' if fr_th_act > self._fr_th_crash_limit else ''}")
            print(f"  RL_th target {self._target_pos[idx, 6].item():.3f}  "
                  f"actual {self._robot.data.joint_pos[idx, 6].item():.3f}  "
                  f"fault level {self._rl_fault_level[idx].item():.3f}")

            try:
                s = self.scene.sensors["contact_sensor"]
                fc = (s.data.net_forces_w[idx, :, 2] > 1.0).cpu().numpy()
                lat = s.data.last_air_time[idx, :4].cpu().numpy()
                f0 = self._episode_f_cmd[idx].item()
                print(f"  contact FL {fc[0]} FR {fc[1]} RL {fc[2]} RR {fc[3]}")
                print(f"  last air time FL {lat[0]:.3f} FR {lat[1]:.3f} "
                      f"RL {lat[2]:.3f} RR {lat[3]:.3f} s  "
                      f"(f_cmd {f0:.2f} Hz, target swing {1.0 / (2.0 * f0):.3f} s)")
            except Exception:
                pass

        result = super().step(action)
        self.last_obs = result[0]["policy"][0].clone()

        if self._slog_active and self._slog_step < self._sim_log_maxsteps:
            s = self._slog_step
            obs0 = result[0]["policy"][0]
            g = self._robot.data.projected_gravity_b[0]
            tilt = float(torch.sqrt(g[0]**2 + g[1]**2).item())
            try:
                fz = self.scene.sensors["contact_sensor"].data.net_forces_w[0, :, 2]
                cnp = fz.cpu().numpy()
            except Exception:
                cnp = np.zeros(4, np.float32)
            self._slog["obs_raw"][s] = obs0.cpu().numpy()
            self._slog["tanh_delta"][s] = self._actions[0].cpu().numpy()
            self._slog["target_q"][s] = self._target_pos[0].cpu().numpy()
            self._slog["actual_q"][s] = self._robot.data.joint_pos[0].cpu().numpy()
            self._slog["actual_qd"][s] = self._robot.data.joint_vel[0].cpu().numpy()
            self._slog["proj_grav"][s] = g.cpu().numpy()
            self._slog["ang_vel"][s] = self._robot.data.root_ang_vel_b[0].cpu().numpy()
            self._slog["lin_vel"][s] = self._robot.data.root_lin_vel_b[0].cpu().numpy()
            self._slog["cmd"][s] = self.command_manager.command[0, :3].cpu().numpy()
            self._slog["contact"][s] = cnp
            self._slog["tilt_deg"][s] = tilt * (180. / 3.14159265)
            self._slog["reward"][s] = float(result[1][0].item())
            try:
                self._slog["terrain_level"][s] = float(
                    self.scene.terrain.terrain_levels[0].item())
            except Exception:
                self._slog["terrain_level"][s] = 0.0
            self._slog_step += 1

        return result
