# Local factory motions

Hiwonder's 116 official moves ship in `data/original/` under Hiwonder's MIT license (`data/original/LICENSE`), as JSON
with their frames unchanged. Nothing has to be imported for them; an own import of the same name wins.

This page is about the rest. The catalog was made from an older owner image, and 23 of its 83 actions are not in the
official repository or differ from it: `dance1` to `dance9`, the power gaits, `both_arms_up`, `wings_up`, `field_goal`,
and other versions of `bow`, `go_forward`, `stand_slow`, `turn_left` and `turn_right`. Hiwonder's license does not
reach those as far as we know, so they stay outside Git: import them from **your own Hiwonder TonyPi image/SD card**.

Run as the robot's service user, before starting/restarting tonyd:

```sh
python3 tools/import_factory_motions.py /path/to/your/ActionGroups
# For an existing installation, migrate its OWN already-present files before updating/removing them:
python3 tools/import_factory_motions.py /path/to/old-checkout/data/motions
```

The importer reads SQLite `.d6a` files (ActionGroup, Index/Time/Servo columns) or legacy locally owned JSONs.
It never downloads, opens the robot hardware, changes services or executes motion. It imports into
`~/.local/share/tonypi/factory-motions/`, outside Git. `TONYPI_FACTORY_MOTIONS_DIR` overrides this directory for
both the importer and runtime; apply it consistently to all services and tools. Repository-local copies under
`factory-motions/`, legacy `data/motions/*.json`, and `.d6a` files are ignored. Never force-add them or derived
frames, archives, simulation request payloads or promoted factory snapshots to Git (the official moves in
`data/original` and the get-ups tuned from them are the exception).

`import-report.txt` lists exact validated hash matches, missing actions and differences. Missing/different files
produce exit code 2. Existing differing local files are never overwritten. Conflicting duplicate source names
are refused. Keep your original data; choose a separate destination if comparing another source.

The catalog describes 83 actions from an older owner image. The current official download does not contain
all of them, and some same-named actions differ. The importer does **not** invent missing recordings, patch
frames to force a hash match, or mark new recordings verified. Missing actions produce explicit import errors;
changed hashes are refused by everyday playback. Run the read-only model/calibration audit described in
[MOTION_SOURCES.md](MOTION_SOURCES.md) for changed files, then review its resulting manifest before adoption.
Until then those actions remain unavailable. The current audit expects the full set of catalog sequence
sources; a partial official download cannot complete it until the missing sources are also supplied from
your own image. Model verification never means physical acceptance.

The curated compositions in `data/motion_catalog.json` contain names/hashes/results only, not frame copies.
They resolve the immutable imported source data, ignoring unpromoted overrides. User-authored skills remain in
`TONYPI_USER_DIR`; factory-derived user experiments stay local too. Ten model-screened skills remain available
when importing the exact existing library; eight failed candidates remain unavailable.
