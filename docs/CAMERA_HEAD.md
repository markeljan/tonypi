# Camera and head

`tonyd` is the only owner of the camera and of the head servos.

## Pictures

The capture thread reads the USB camera (640x480, `TONYPI_CAMERA_FPS`, default 30) and writes every frame to shared memory.
Any process reads the newest one with `core.feed.Eye("head").latest()` in about 0.1 ms, without asking tonyd. A snapshot,
a scan or a burst through the socket gives JPEG files in `/run/tonypi` (the last 40 are kept).
`TONYPI_MAINS_HZ` (60, in Europe 50) keeps the stripes of flickering lamps out of the pictures.

Every frame carries when it was read (`captured_monotonic_s`, `captured_epoch_s`; the time it left the USB buffer, **not**
the exposure) and where the head was told to look (`head_deg`, `head_pose_known`, `head_moving`). A frame read while the
head moves, settles or could still be in the USB buffer is labelled moving. Nobody waits for the camera: "newer than" is a
filter, and a camera that stopped gives a clear error instead of an old picture.

## The neck

The head servos have no sensor, and the pan servo ran to one side and stuck there until it broke (December 2026). So:

- Pan is on only with `TONYPI_PAN=1` in `/home/pi/tonypi/.env` (the owner's word, 2026-12-23: carefully, never hard to one
  side; the servo has not been replaced). Tilt works.
- Every look goes in small steps (`motion/neck.py`): 4 degrees to the side, with a rest after 20 one way, 6 degrees up or
  down, without one. After each step the camera tells how far the view really turned, by landmarks, and in the dark by the
  picture as a whole. Grain never counts: he used to take it for a view that stands still and locked his neck.
  The head does not stay far to one side: after a glance further than 12 degrees it looks ahead again within 8 seconds.
  Where somebody asked him to look he does so for a minute and then comes back to 10 degrees, where his neck may stay. More
  than his range (`state()["head"]["range_deg"]`) is a job for the body (`turn_body_deg`; asked to look further, he says
  so). `motion/around.py` looks to both sides and makes one wide picture of it.
- The range is 20 degrees to each side until he has found out how far it really goes: `tools/neck_range.py`, or
  `BodyClient.explore_neck("left")` when his human asks for it (the owner, 2026-12-23: it goes further, he may try, but not
  too far). From the end he knows he goes on 3 degrees at a time, 40 at most. A step of which the camera sees less than two
  thirds ended at something: back at once, and from then on he stays 4 degrees short of it. Dark, pushed, stopped or
  overruled, he knows no more than before. What he found is in `neck.json`; other programs ask `neck.limits()`.
- Somebody who carries him, or stands up in front of him, changes the view like a servo that shoots off. That is probably
  how his sound tilt servo came to be locked on 2026-12-23. So he starts only while the view holds still. After a step that
  looks wrong the head goes back; when the old view does not return, a small step the other way shows whether the head
  still follows. If not, or if it shoots off twice, that axis is locked, also after a restart. He says so (`warn`). Where
  he sees too little to tell, a wall or a dark room, a look ends after three steps and nothing is locked.
- Only his human takes a lock off, after looking at the neck, by telling him that it is free: `BodyClient.free_neck()`.
  He goes a step beyond the middle and back with every axis that was locked, and what still does not follow is locked
  again. While the camera sees nothing he leaves the lock on. Then `looked` has `freed`.
- A new look, a stop or the latch overrules a look at once. `looked` on the bus tells how it went.
- Startup does not move the head; its pose is unknown until the first look.

A scan is one picture per angle (default 30, 0, -30), each taken after the head has settled, then the head returns. A stop
or a newer look ends the scan and leaves the head where that wants it.

## Checks

`tests/test_camera_head.py` and `tests/test_neck.py` cover this with a simulated head and camera. On the robot, once the
owner wants him to move: look 5 degrees up and back, and compare `looked.seen` with your own eyes. Then small angles to the
sides, and only then further.
