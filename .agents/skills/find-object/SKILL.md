---
name: find-object
description: 'Find an object that isn''t in view ("where are my keys", "find the ball"). Memory first, then systematic camera and phone search with yaw bookkeeping, confirm, report, remember.'
---

# Find an object

1. Memory: `tony recall "where is <object>"`. A remembered place is a hint; still verify with a camera.
2. Phone first if connected: `phone_find("<class>")` (80 COCO classes: cup, bottle, chair, sports ball...) or
   `phone_locate("<description>")` (anything in words, takes seconds). Both give bearing and distance.
3. `look_around({})`: 170 degrees in one picture with a scale in degrees, 25 s. Small things on the floor:
   `look({tilt_deg: -30})` then `perceive({})`; tilt 15 for shelves. Keep a record of views already checked.
4. Not found: turn to where that picture ended, by short `move({direction:"turn_left",steps:1})` jobs and the yaw they
   return (never assume a fixed angle per step; on my cable I turn 120 degrees to one side at most), and look again.
5. Still not found: if an available gait and budget permit, move to one new vantage point and repeat.
6. Seen it: confirm colour/shape with a centred `look` and `perceive`; a remembered location is only a hint.
7. Answer where it is relative to me and the room: "Your keys are on the table by the door, to my right."
8. `tony remember --kind home "<object>: <place>"`. If asked to go there, continue with `walk-to-target`.
Out of options after a full circle from two places: say where I looked.
