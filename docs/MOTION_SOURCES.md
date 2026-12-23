# Where Tony's moves and his simulated body come from

What each everyday move was made from: [MOVES.md](MOVES.md). What may be shipped, and under which license:
[THIRD_PARTY.md](../THIRD_PARTY.md).

## Manufacturer assets

[Hiwonder's official TonyPi repository](https://github.com/Hiwonder/TonyPi/tree/dc452eaac9991516600860f706f4b889f3305d1d)
contains 116 SQLite `.d6a` files under `ActionGroups/`. It had no license when it was first audited (October 2026).
Since 14 December 2026 (commit fc74c69) it carries an MIT license, Copyright (c) 2026 Hiwonder. The 116 moves therefore
ship in `data/original/` with that notice, frames unchanged. How each one does in simulation: `data/original_moves.json`.

Of the 83 recordings from the owner's older image, 60 are identical to official ones (same frame hash). The other 23
are not in the official repository (eighteen, among them nine dances, power gaits and `both_arms_up`/`wings_up`) or differ
from it (`stand_slow`, `turn_left`, `turn_right`, `bow`, `go_forward`), so they stay outside Git, see
[FACTORY_MOTIONS.md](FACTORY_MOTIONS.md). Channels 17/18 belong to grippers he does not have and are left out.

[Hiwonder's official PC software/action programming documentation](https://wiki.hiwonder.com/projects/TonyPi/en/latest/docs/9.upper_computer_action_editing_course.html)
explains positions 0–1000, keyframe duration 20–9999 ms, stored action groups, composition, repeat and stop.
The documented SDK example stands before repeated forward action groups. The official
[Pro action control course](https://wiki.hiwonder.com/projects/TonyPi_Pro/en/latest/docs/4_pc_software_action_control_courses.html)
also documents `.d6a` group integration. Documentation was read, linked and summarized; it was not copied wholesale.

## Simulator and other skills

[pab47/TonyPi](https://github.com/pab47/TonyPi/tree/97807f5e26049ce1c3d90b1c80d5d2a92606d40f) is the body in MuJoCo, a
TonyPi Pro. `tonypi-sim install` (`src/tonypi/lab/model.py`) checks out that one revision next to the user data; it is not
copied into this repository. Its [MIT license](https://github.com/pab47/TonyPi/blob/97807f5e26049ce1c3d90b1c80d5d2a92606d40f/LICENSE)
is copyright 2026 Pranav Bhounsule and stays in that checkout. Its model and the signs of its servo mapping are used, never
its controllers. `motion/body_model.py` corrects the model for Tony when it is loaded; what it still gets wrong:
[MOTION_LAB.md](MOTION_LAB.md#limits-of-the-model).

The Pi's `~/src/bruhOS` at `3fd3ca5acbb7d1dc59ef18adbfedf29ae6068cb6` was inspected read-only,
including README, `configs/tonypi.toml`, LICENSE and `docs/design.zh-CN.md`. It is Apache-2.0 software, with a
short skill JSON whitelist and mocked/kinematic model results. Its README explicitly labels its TonyPi body
**not yet validated on a robot**. Therefore it supplies useful interface precedent, but no verified physical
motor skill or additional motion asset was taken from it.
