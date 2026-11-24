# calibration-grounded-locomotion-go1
Code for "Calibration-Grounded Locomotion on Degraded Hardware" (ACRA 2026). Actuator-sensor calibration of a faulty Unitree Go1 and fault-aware PPO training in Isaac Lab.

# Calibration-Grounded Locomotion on Degraded Hardware

Code for the ACRA 2026 paper (paper ID pap138s2).

**Authors:** Pubudu Aravinda, Brendan McCane, Lech Szymanski, Veronica Liesaputra
Department of Computer Science, University of Otago, Dunedin, New Zealand

Paper: to be added when the proceedings are published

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

Reward code and calibration scripts will be added here.
Sensor reading tests for the real Go1 are in
[go1_sdk_tests](https://github.com/PubuduAravinda/go1_sdk_tests).
The Unitree SDK is not included. Please get it from Unitree under its own licence.

## Citation

```bibtex
@inproceedings{aravinda2026calibration,
  title     = {Calibration-Grounded Locomotion on Degraded Hardware},
  author    = {Aravinda, Pubudu and McCane, Brendan and Szymanski, Lech and Liesaputra, Veronica},
  booktitle = {Australasian Conference on Robotics and Automation (ACRA)},
  year      = {2026}
}
```

## Licence

MIT. See `LICENSE`.
