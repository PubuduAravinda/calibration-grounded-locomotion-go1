# Calibration-Grounded Locomotion on Degraded Hardware

Code for the ACRA 2026 paper (paper ID pap138s2).

**Authors:** Pubudu Aravinda, Brendan McCane, Lech Szymanski, Veronica Liesaputra
Department of Computer Science, University of Otago, Dunedin, New Zealand

Paper: ACRA 2026 proceedings, University of Canberra, 30 November to 2 December 2026
([proceedings](https://ssl.linklings.net/conferences/acra/acra2026_proceedings/views/at_a_glance.html))
Video: [watch on YouTube](https://www.youtube.com/watch?v=Q9tJ_SJjaK4)


## Summary

An RL policy trained on nominal values will fail on a degraded robot.
A faulty joint still works but with limitations.
We model the fault with an actuator-sensor model and five physical values
(Coulomb and viscous friction, inertia, bias and delay) inside the simulation.
One PPO policy then optimises the locomotion task using the weak joints safely.
They are neither ignored nor damaged.

## Pipeline

1. **Measure:** five calibration tests on the hardware
2. **Simulate:** put the measured degraded values into the simulated robot
3. **Train:** one PPO policy (Isaac Lab, RSL-RL)
4. **Test on real terrains:** flat, grass, soil, mulch, bumps, gravel

## Code

Isaac Lab task package. Copy `go1_fault/` to
`IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/go1_fault/`.

- `go1_fault_env.py`: Go1 environment with the fault model and the Phase A reward
- `go1_fault_env_sparse_rough.py`: Phase B reward (rough terrain)
- `go1_fault_env_cfg.py`: environment, scene and terrain configuration
- `agents/rsl_rl_ppo_cfg.py`: RSL-RL PPO settings
- `__init__.py`: task registration

Training and play scripts, the calibration scripts and the Go1 deployment code
are not included yet. Sensor reading tests for the real Go1 are in
[go1_sdk_tests](https://github.com/PubuduAravinda/go1_sdk_tests).
The Unitree SDK is not included. Please get it from Unitree under its own licence.

## Citation

```bibtex
@inproceedings{aravinda2026calibration,
  title        = {Calibration-Grounded Locomotion on Degraded Hardware},
  author       = {Aravinda, Pubudu and McCane, Brendan and Szymanski, Lech and Liesaputra, Veronica},
  booktitle    = {Proceedings of the Australasian Conference on Robotics and Automation (ACRA)},
  year         = {2026},
  address      = {Canberra, Australia},
  organization = {Australian Robotics and Automation Association},
  note         = {Paper ID pap138s2}
}
```

## Licence

MIT. See `LICENSE`.
