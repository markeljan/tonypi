# Camera and head

`tonyd` is the only owner of the camera and of the head servos.

## Pictures

The capture thread reads the USB camera (640x480, `TONYPI_CAMERA_FPS`, default 30) and writes every frame to shared memory.
Any process reads the newest one with `core.feed.Eye("head").latest()` in about 0.1 ms, without asking tonyd. A snapshot,
a scan or a burst through the socket gives JPEG files in `/run/tonypi` (the last 40 are kept).

Every frame carries when it was read (`captured_monotonic_s`, `captured_epoch_s`; the time it left the USB buffer, **not**
the exposure) and where the head was told to look (`head_deg`, `head_pose_known`, `head_moving`). A frame read while the
head moves, settles or could still be in the USB buffer is labelled moving. Nobody waits for the camera: "newer than" is a
filter, and a camera that stopped gives a clear error instead of an old picture.

## The neck

The head servos have no sensor, and the pan servo ran to one side and stuck there until it broke (December 2026). So:

- Pan is on only with `TONYPI_PAN=1` in `/home/pi/tonypi/.env` (the owner's word, 2026-12-23: carefully, never hard to one
  side; the servo has not been replaced). Tilt works.
- Every look goes in small steps (`motion/neck.py`). After each step the camera tells how far the view really turned.
  The head never stays far to one side: turned further than 12 degrees it looks ahead again after 8 seconds. More than 20
  degrees to the side is a job for the body (`turn_body_deg`). `motion/around.py` looks to both sides and makes one wide
  picture of it.
- Somebody who carries him, or stands up in front of him, changes the view like a servo that shoots off. That is probably
  how his sound tilt servo came to be locked on 2026-12-23. So he starts only while the view holds still. After a step that
  looks wrong the head goes back; when the old view does not return, a small step the other way shows whether the head
  still follows. If not, or if it shoots off twice, that axis is locked until the owner clears it.
- A new look, a stop or the latch overrules a look at once. `looked` on the bus tells how it went.
- Startup does not move the head; its pose is unknown until the first look.

A scan is one picture per angle (default 30, 0, -30), each taken after the head has settled, then the head returns. A stop
or a newer look ends the scan and leaves the head where that wants it.

## Checks

`tests/test_camera_head.py` and `tests/test_neck.py` cover this with a simulated head and camera. On the robot, once the
owner wants him to move: look 5 degrees up and back, and compare `looked.seen` with your own eyes. Then small angles to the
sides, and only then further.
