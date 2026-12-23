# Recordings from a Hiwonder image

Hiwonder's 116 official moves ship in `data/original/` under Hiwonder's MIT license (`data/original/LICENSE`), as JSON
with their frames unchanged. Nothing has to be imported for them; an own import of the same name wins.

This page is about the recordings that came with an older Hiwonder image or SD card and are not in the official
repository, or differ from it. On the owner's image those are 23 of 83: `dance1` to `dance9`, the power gaits,
`both_arms_up`, `wings_up`, `field_goal`, and other versions of `bow`, `go_forward`, `stand_slow`, `turn_left` and
`turn_right`. Hiwonder's license does not reach those as far as we know, so they stay outside Git. Import them from
**your own Hiwonder TonyPi image/SD card**, as the robot's service user:

```sh
python3 tools/import_factory_motions.py /path/to/your/ActionGroups
```

The importer reads SQLite `.d6a` files (ActionGroup, Index/Time/Servo columns) and JSON files with frames. It never
downloads anything, opens the robot's hardware, changes services or moves him. It writes to
`~/.local/share/tonypi/factory-motions/`, outside Git. `TONYPI_FACTORY_MOTIONS_DIR` names another folder, for the importer
and for everything that reads the recordings; set it for all services alike. It refuses invalid frames and two different
recordings of one name, and it never overwrites a file that differs: choose another `--dest` to compare two sources.

Copies inside the repository (`factory-motions/`, `data/motions/*.json`, `.d6a` files) are ignored by Git. Never
force-add them, or anything made from their frames.

## What they are good for

They are material to learn from, not everyday moves: tonyd plays only checked move files
([how a move becomes an everyday one](MOTION_LAYER.md#how-a-move-becomes-an-everyday-one)). With the learning profile,
`simulate_motion(motion="dance1")` shows what a recording does without the body, and `trial` measures it with a tilt guard.
How Hiwonder's official moves do in simulation: [moves](MOVES.md#hiwonders-original-moves).
