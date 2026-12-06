"""Go1 fault environment with the energy-based reward (rough terrain, Phase B).

Subclass of Go1FaultEnv. Only the reward changes. Fault randomisation, delay,
PD gain randomisation, push, observations, termination and logging are
inherited.

The kinematic gait terms of the flat-terrain reward (trot bias, air time,
duty balance, stride bound, foot overlift, stall) are not used here. The gait
comes from the metabolic cost |tau * qdot| (Hoyt and Taylor, 1981). The
FR_th binding term stays because it protects the mechanical limit of the joint.
RL_th is not forced to carry a symmetric share of the gait.

Register it next to the flat task, for example:

    gym.register(
        id="Isaac-Go1-Fault-Sparse-Direct-v0",
        entry_point="isaaclab_tasks.direct.go1_fault.go1_fault_env_sparse_rough:Go1FaultEnvSparseRough",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "isaaclab_tasks.direct.go1_fault.go1_fault_env_cfg:Go1RoughEnvCfg",
            "rsl_rl_cfg_entry_point": "isaaclab_tasks.direct.go1_fault.agents.rsl_rl_ppo_cfg:Go1SparsePPORunnerCfg",
        },
    )

Phase B is warm-started from the flat-terrain checkpoint:

    python train.py --task Isaac-Go1-Fault-Sparse-Direct-v0 \
        --checkpoint <path>/model_XXXXX.pt --headless
"""

import torch

from isaaclab_tasks.direct.go1_fault.go1_fault_env import Go1FaultEnv

# Reward weights (paper Table 5).
METABOLIC_WEIGHT = -0.005
STRIDE_LEN_WEIGHT = 5.0
UPRIGHT_WEIGHT = -0.5
FR_BINDING_WEIGHT = -3.0
WZ_EXCESS_WEIGHT = -0.3
RATE_WEIGHT = -0.05
JERK_WEIGHT = -0.02
TRAJ_TRACK_WEIGHT = -0.5

# Support floor: penalty when fewer than STABILITY_MIN_CONTACT feet are on
# the ground. It is zero once two or more feet are down.
STABILITY_MIN_CONTACT = 1.5
STABILITY_WEIGHT = -0.5


class Go1FaultEnvSparseRough(Go1FaultEnv):

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        print("\n" + "=" * 72)
        print("Go1FaultEnvSparseRough: energy-based reward")
        print(f"  metabolic {METABOLIC_WEIGHT}  upright {UPRIGHT_WEIGHT}  "
              f"fr_binding {FR_BINDING_WEIGHT}  rate {RATE_WEIGHT}  jerk {JERK_WEIGHT}")
        print("=" * 72 + "\n")

        _n = self.num_envs
        self._prev_pos_xy = self._robot.data.root_pos_w[:, :2].clone()

        self._stride_vx_sum = torch.zeros(_n, 4, device=self.device)
        self._foot_was_up = torch.zeros(_n, 4, device=self.device)

        # Commanded trajectory (integrated velocity command) in the env frame.
        self._expected_pos_local = torch.zeros(_n, 2, device=self.device)
        self._expected_heading = torch.zeros(_n, device=self.device)
        self._episode_start_xy = torch.zeros(_n, 2, device=self.device)

        # Gait statistics for logging, not part of the reward.
        self._gait_log = {
            "n_contact_hist": torch.zeros(_n, 5, device=self.device),
            "air_time_sum": torch.zeros(_n, 4, device=self.device),
            "air_time_count": torch.zeros(_n, 4, device=self.device),
            "power_sum": torch.zeros(_n, device=self.device),
            "disp_sum": torch.zeros(_n, device=self.device),
            "step_count": torch.zeros(_n, device=self.device),
        }

        _rk = ["displacement", "lateral", "traj_track", "ang_vel",
               "metabolic", "upright", "alive", "stability",
               "fall", "fr_binding", "wz_excess", "action_rate", "action_jerk",
               "stride_quality", "stride_len", "hip_posture", "hip_reg"]
        self._ep_sums = {k: torch.zeros(_n, device=self.device) for k in _rk}

    # =========================================================================
    # Reward
    # =========================================================================
    def _get_rewards(self):
        lin_vel = self._robot.data.root_lin_vel_b
        ang_vel = self._robot.data.root_ang_vel_b
        gravity = self._robot.data.projected_gravity_b
        height = self._robot.data.root_pos_w[:, 2]
        height_rel = height - self._terrain_z

        # Forward velocity tracking.
        r_displacement = 1.5 * torch.exp(
            -(lin_vel[:, 0] - self.command_manager.command[:, 0])**2 / 0.25)
        self._gait_log["disp_sum"] += torch.clamp(lin_vel[:, 0], 0.0)
        self._gait_log["step_count"] += 1.0

        # Sideways velocity.
        r_lateral = -1.0 * lin_vel[:, 1]**2

        # Distance to the commanded trajectory (velocity command integrated
        # over the episode, with the commanded yaw rate).
        vx_cmd_traj = self.command_manager.command[:, 0]
        cos_h = torch.cos(self._expected_heading)
        sin_h = torch.sin(self._expected_heading)
        self._expected_pos_local[:, 0] += vx_cmd_traj * cos_h * self.step_dt
        self._expected_pos_local[:, 1] += vx_cmd_traj * sin_h * self.step_dt
        self._expected_heading += self._episode_wz * self.step_dt

        pos_world = self._robot.data.root_pos_w[:, :2]
        pos_local = pos_world - self.scene.env_origins[:, :2]
        cross_track = torch.norm(pos_local - self._expected_pos_local, dim=1)
        r_traj_track = TRAJ_TRACK_WEIGHT * torch.clamp(cross_track, max=0.5)**2

        # Yaw rate: keep it near zero on straight episodes, track the
        # commanded rate on turning episodes.
        is_straight = (self._episode_wz.abs() < 0.10)
        r_ang_vel = torch.where(
            is_straight,
            -0.5 * ang_vel[:, 2]**2,
            0.8 * torch.exp(-(ang_vel[:, 2] - self._episode_wz)**2 / 0.25)
        )

        # Metabolic cost. The total joint torque is the actuator torque plus
        # the viscous and Coulomb terms, which PhysX applies outside
        # applied_torque. One absolute value is taken around the sum.
        torques = self._robot.data.applied_torque
        jvel = self._robot.data.joint_vel
        total_torque = torques + self._d_live * jvel + self._tau_f_live * torch.sign(jvel)
        per_joint_pow = torch.abs(total_torque * jvel)
        mech_pow = torch.sum(per_joint_pow, dim=1)
        r_metabolic = METABOLIC_WEIGHT * mech_pow * self.step_dt
        self._gait_log["power_sum"] += mech_pow.detach()

        # Periodic trace of the metabolic terms for RL_th and FR_th (env 0).
        if self._global_step % 300 == 0:
            i = 0
            for name, j in [("RL_th", 6), ("FR_th", 5)]:
                print(f"  [metabolic] {name}: "
                      f"q {self._robot.data.joint_pos[i, j].item():+.3f}  "
                      f"qd {jvel[i, j].item():+.3f}  "
                      f"applied {torques[i, j].item():+.3f}  "
                      f"d {self._d_live[i, j].item():.3f}  "
                      f"tau_f {self._tau_f_live[i, j].item():.3f}  "
                      f"total {total_torque[i, j].item():+.3f}  "
                      f"power {per_joint_pow[i, j].item():.3f} W", flush=True)
            print(f"  [metabolic] env0 total power {mech_pow[i].item():.1f} W  "
                  f"reward {r_metabolic[i].item():+.4f}", flush=True)

        # Alive.
        tilt = torch.sqrt(gravity[:, 0]**2 + gravity[:, 1]**2)
        vel_gate = torch.clamp(lin_vel[:, 0] / 0.2, 0.0, 1.0)
        r_alive = 0.3 * vel_gate * ((height_rel > 0.26) & (tilt < 0.3)).float()

        contact_fz = self.scene.sensors["contact_sensor"].data.net_forces_w[:, :, 2]
        feet_contact = (contact_fz > 1.0).float()

        # Support floor.
        n_contact_now = feet_contact.sum(dim=1)
        r_stability = STABILITY_WEIGHT * torch.clamp(
            STABILITY_MIN_CONTACT - n_contact_now, min=0.0)**2

        # Upright and fall.
        r_upright = UPRIGHT_WEIGHT * (gravity[:, 0]**2 + gravity[:, 1]**2)
        r_fall = -10.0 * (height_rel < 0.18).float()

        first_touch = (feet_contact - self._prev_feet_contact).clamp(min=0.0)

        # FR_th binding: penalty on the measured position, stronger in turns.
        fr_th_q = self._robot.data.joint_pos[:, 5]
        fr_prox = torch.clamp((fr_th_q - 0.750) / 0.060, 0.0, 1.0)
        wz_scale = torch.clamp(self._episode_wz.abs() / self._WZ_MAX, 0.0, 1.0)
        r_fr_binding = -(abs(FR_BINDING_WEIGHT) + 1.5 * wz_scale) * fr_prox**2

        # Yaw rate above 1.5 times the command.
        wz_excess = torch.clamp(
            ang_vel[:, 2].abs() - self._episode_wz.abs() * 1.5, min=0.0)
        r_wz_excess = WZ_EXCESS_WEIGHT * wz_excess**2

        # Smoothness: per-joint weighted action rate and jerk.
        d1 = self._actions - self._prev_actions
        d2 = self._actions - 2 * self._prev_actions + self._prev_prev_actions
        r_action_rate = RATE_WEIGHT * torch.sum(self._rate_weights * d1**2, dim=1)
        r_action_jerk = JERK_WEIGHT * torch.sum(self._rate_weights * d2**2, dim=1)

        # Foot clearance during swing, front legs weighted 2, rear legs 1.
        r_stride_quality = torch.zeros(self.num_envs, device=self.device)
        if self._foot_body_ids is not None:
            foot_pos = self._robot.data.body_pos_w[:, self._foot_body_ids, :]
            foot_z_rel = foot_pos[:, :, 2] - self._terrain_z.unsqueeze(1)
            swing_mask = 1.0 - feet_contact
            clearance_w = torch.tensor([2.0, 2.0, 1.0, 1.0], device=self.device)
            clearance = torch.clamp(foot_z_rel, 0.0, 0.10)
            r_stride_quality = 0.5 * torch.sum(
                swing_mask * clearance * clearance_w, dim=1) * vel_gate

        # Stride length: swing time times forward speed, at touchdown.
        sensor_sl = self.scene.sensors["contact_sensor"]
        last_air_sl = sensor_sl.data.last_air_time[:, :4]
        vx_clamp = lin_vel[:, 0].clamp(min=0.0)
        stride_len = last_air_sl * vx_clamp.unsqueeze(1)
        r_stride_len = STRIDE_LEN_WEIGHT * torch.sum(
            stride_len * first_touch, dim=1) * vel_gate

        # Hip posture and hip action regularisation.
        hip_deviation = (self._robot.data.joint_pos[:, :4]
                         - self._robot.data.default_joint_pos[:, :4])
        r_hip_posture = -3.0 * torch.sum(hip_deviation**2, dim=1)
        r_hip_reg = -2.0 * torch.sum(self._actions[:, :4]**2, dim=1)

        # Gait statistics (logging only).
        n_contact = feet_contact.sum(dim=1).long().clamp(0, 4)
        for nc in range(5):
            self._gait_log["n_contact_hist"][:, nc] += (n_contact == nc).float()
        sensor = self.scene.sensors["contact_sensor"]
        last_air = sensor.data.last_air_time[:, :4]
        self._gait_log["air_time_sum"] += last_air * first_touch
        self._gait_log["air_time_count"] += first_touch
        self._prev_feet_contact[:] = feet_contact.detach()

        for k, v in zip(
            ["displacement", "lateral", "traj_track", "ang_vel",
             "metabolic", "upright", "alive", "stability",
             "fall", "fr_binding", "wz_excess", "action_rate", "action_jerk",
             "stride_quality", "stride_len", "hip_posture", "hip_reg"],
            [r_displacement, r_lateral, r_traj_track, r_ang_vel,
             r_metabolic, r_upright, r_alive, r_stability,
             r_fall, r_fr_binding, r_wz_excess, r_action_rate, r_action_jerk,
             r_stride_quality, r_stride_len, r_hip_posture, r_hip_reg]
        ):
            self._ep_sums[k] += v

        return self.step_dt * (
            r_displacement + r_lateral + r_traj_track + r_ang_vel
            + r_metabolic + r_upright + r_alive + r_stability
            + r_fr_binding + r_wz_excess
            + r_action_rate + r_action_jerk
            + r_stride_quality + r_stride_len
            + r_hip_posture + r_hip_reg
        ) + r_fall

    # =========================================================================
    # Reset
    # =========================================================================
    def _reset_idx(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return

        if self._global_step % 300 == 0 and self._global_step > 0:
            idx = env_ids
            print(f"\n=== Reward sums at step {self._global_step} ===")
            for k, v in self._ep_sums.items():
                print(f"  {k:16s}: {v[idx].mean().item():+.3f}")

            hist = self._gait_log["n_contact_hist"][idx]
            total = hist.sum(dim=1, keepdim=True).clamp(min=1)
            frac = (hist / total).mean(dim=0)
            air_s = self._gait_log["air_time_sum"][idx]
            air_c = self._gait_log["air_time_count"][idx].clamp(min=1)
            mean_air = (air_s / air_c).mean(dim=0)
            step_ct = self._gait_log["step_count"][idx].mean().item()
            avg_power = (self._gait_log["power_sum"][idx].mean().item()
                         / max(step_ct, 1e-6))
            avg_speed = (self._gait_log["disp_sum"][idx].mean().item()
                         / max(step_ct, 1e-6))
            cot = avg_power / max(avg_speed, 1e-3)

            print("\n  Feet in contact (share of steps):")
            labels = ["0 feet", "1 foot", "2 feet (trot)", "3 feet", "4 feet (stance)"]
            for f, lbl in zip(frac, labels):
                bar = "#" * int(f.item() * 30)
                print(f"    {lbl:<16}: {bar:<30} {f.item() * 100:5.1f}%")

            print(f"  Air time [FL FR RL RR]: "
                  f"{mean_air[0]:.3f}  {mean_air[1]:.3f}  "
                  f"{mean_air[2]:.3f}  {mean_air[3]:.3f} s")
            print(f"  Mechanical power {avg_power:.0f} W  speed {avg_speed:.3f} m/s  "
                  f"cost of transport {cot:.1f} W s/m")

        super()._reset_idx(env_ids)

        for k in self._gait_log:
            self._gait_log[k][env_ids] = 0.0
        self._prev_pos_xy[env_ids] = self._robot.data.root_pos_w[env_ids, :2].clone()
        self._stride_vx_sum[env_ids] = 0.0
        self._foot_was_up[env_ids] = 0.0

        spawn_pos = self._robot.data.root_pos_w[env_ids, :2]
        self._expected_pos_local[env_ids] = (
            spawn_pos - self.scene.env_origins[env_ids, :2])
        self._expected_heading[env_ids] = 0.0
