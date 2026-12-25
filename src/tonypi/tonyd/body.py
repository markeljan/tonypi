"""Runs skills and moves on the robot under guards that never depend on an LLM. Owns the Board (/dev/ttyAMA0).

A move starts from what the senses already know (nothing is read first), and while it plays every IMU sample checks the
guards: heat, battery for everyday moves, how far he leans and where the lean is going. A tripped guard stops the servos
and lets go of them within 20 ms; everyday jobs then get up once and go on, unless somebody said stop.

Everyday jobs (`perform`) play verified library moves only. Raw jobs (`run`, `play_frames`) are what a learning brain
recorded or made up itself: their tilt guard is opt-in, and a fall ends them.
"""

from __future__ import annotations

import functools
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable

from tonypi import config
from tonypi.hal.board import Board
from tonypi.hal.proto import BusCmd
from tonypi.motion.balance import LEGS, felt, lean
from tonypi.motion.library import Motion
from tonypi.motion.recovery import TRIES, posture
from tonypi.tonyd.leash import At
from tonypi.tonyd.legs import Legs
from tonypi.tonyd.motor import IDS, Motor
from tonypi.tonyd.movebook import READY, Later, MoveBook, Steered
from tonypi.tonyd.senses import Senses
from tonypi.tonyd.studio import Studio, parse_frames

log = logging.getLogger(__name__)
Say = Callable[[str], None]

HOT_SKIP_C = 81  # don't start a motion if a servo it uses is this hot
HOT_STOP_C = 83  # stop a running motion (servo self-protects at 85)
EVERYDAY_HOT_C, EVERYDAY_MV = 70, 10_900  # everyday moves need every servo below and the battery at or above this
LOW_BATTERY_MV = 10_500
EVERYDAY_TILT = 40  # guard angle of everyday moves
POSTURE_TILT = 85  # ... and on the way to his knees or his seat (up to 65 in the simulator). He drops the last bit onto
# his hands, so where the lean is heading (90 at most) says nothing there: FALL_AHEAD_DEG past this it never is
SAG_COUNTS = 40  # a joint under power may be this far from its target (10 degrees); further away something blocks it
FALL_HOLD_S = 0.3  # the tilt guard trips after this long past its angle ...
FALL_AHEAD_DEG = 6  # ... or at once (3 samples) when the lean is heading this far past it (senses.ahead)
UPRIGHT_DEG, LYING_DEG = 20, 60
PROPPED_S = 1.0  # leaning somewhere in between and this still, not in someone's hands: he lies, on his own arm perhaps
IMU_SILENT_S = 0.3
EEPROM_CHECK_S = 1800  # the servos' own settings are compared with config/robot.yaml at start and this often

RAW = {"sleep": "lie down and switch the motors off", "settle": "back into the stand; nothing when he lies"}
JOINT_NAMES = {1: "left ankle", 2: "left ankle", 3: "left knee", 4: "left hip", 5: "left hip", 6: "left elbow",
               7: "left shoulder", 8: "left shoulder", 9: "right ankle", 10: "right ankle", 11: "right knee",
               12: "right hip", 13: "right hip", 14: "right elbow", 15: "right shoulder", 16: "right shoulder"}
ARMS = (6, 7, 8, 14, 15, 16)
ALREADY = {"lying": "I'm already lying down.", "kneeling": "I'm already on my knees.",
           "sitting": "I'm already sitting."}


@dataclass
class Guard:
    """What has to stay true while something plays."""

    ids: tuple[int, ...]
    tilt: float | None  # degrees; None = nothing reacts to tilt
    everyday: bool
    over: int = 0
    falling: int = 0
    tight: bool = False  # his cables end here: he is putting his feet together


@dataclass
class Report:
    """What an everyday job went through."""

    got_up_first: bool = False  # he was lying when it began
    recoveries: int = 0  # falls on the way that he got up from
    segments: int = 0  # finished ones
    rose: list[str] = field(default_factory=list)  # the get-ups that brought him back on his feet


class Body:
    def __init__(self, device: str = "/dev/ttyAMA0", board=None, studio: Studio | None = None) -> None:
        self.board = board if board is not None else Board(device)
        self.studio = studio or Studio()
        self.senses = Senses(self.board, self.studio.user_dir / "accelerometer.json")
        self.motor = Motor(self.board, self.senses)
        self.motor.tick = self._check_imu
        self.motor.may_let_go = lambda sid: sid in ARMS or self.lying()  # legs carry him, and a loaded one may lag
        self.motor.on_caught = self._caught
        self.book = MoveBook(self.studio, self.joints, kneels=lambda: self.posture() == "kneeling")
        self.legs = Legs(self.senses, self.book.degrees, lambda: self.rising)
        self.cancelled = threading.Event()
        self.overtaken = False  # by a newer job; while he gets up that one waits until he stands
        self.rising = False
        self.abort_reason: str | None = None  # which guard ended the last motion
        self.report = Report()
        self.notify: Callable[..., None] = lambda topic, **data: None  # tonyd puts these on the bus
        self.in_hands: Callable[[], bool] = lambda: False  # when the job was asked for; tonyd knows from touch.py
        self.strained: Callable[[], bool] = lambda: False  # his cables reach no further; tonyd knows from leash.py
        self.asleep = False
        self.job = 0  # the number tonyd gave to what he is doing
        self._guard: Guard | None = None
        self._tripping = threading.Lock()  # a job ends only after its guard has let go of the servos
        self._everyday = False
        self._eeprom_t = -1e9
        self.reload_calibration()
        self.senses.on_sample.append(self._check)
        self.senses.start()
        self.relax()

    def close(self) -> None:
        self.senses.close()
        self.board.close()

    def reload_calibration(self) -> dict:
        cal = self.studio.calibration()
        self.motor.transform = lambda targets: self.studio.to_servo(cal, targets)
        self._cal = cal
        return cal

    # ---- state ------------------------------------------------------------------------------------------------------

    def tilt_deg(self) -> float | None:
        """Tilt from upright (degrees): gyro + accelerometer fused."""
        return self.senses.tilt

    def lying(self) -> bool:
        return (self.senses.tilt or 0) > LYING_DEG

    def posture(self) -> str | None:
        """"standing", "kneeling", "sitting" or "lying", as he is now and not what he did last: with the motors off
        anybody can put him on his feet. "leaning" is in between, None without a sense of balance."""
        s = self.senses
        if s.tilt is None:
            return None
        if s.tilt > UPRIGHT_DEG:
            return "lying" if s.tilt > LYING_DEG else "leaning"
        return posture({"up": s.up, "joints": self.book.degrees(s.positions())})

    def on_his_feet(self) -> bool:
        """Upright, or bent by nothing but his own pose, as in the middle of a bow: a foot is flat on the floor."""
        s = self.senses
        if s.tilt is None or s.tilt > EVERYDAY_TILT:
            return False
        if s.tilt <= UPRIGHT_DEG:
            return self.posture() == "standing"
        pose = self.book.degrees(s.positions())
        return None not in pose.values() and any(math.dist(felt(s)[:2], lean(pose, leg)) <= UPRIGHT_DEG for leg in LEGS["both"])

    def temps(self, ids=IDS) -> dict[int, int | None]:
        return self.senses.temps(ids)

    def hottest(self, ids=IDS) -> tuple[int, str, int] | None:
        """(servo, joint, degrees C) from the last readings."""
        known = {i: t for i in ids if (t := self.senses.temp[i]) is not None}
        sid = max(known, key=known.get, default=None)
        return None if sid is None else (sid, JOINT_NAMES[sid], known[sid])

    def joints(self) -> dict:
        """Bus servo positions, as raw servo counts and in motion space (raw minus the calibration trim). held = raw
        too, but of a joint under power the target it holds: his weight bends it a few degrees away from that, and a
        move that began where it is would let him sink a little every time."""
        raw, trim, goals = self.senses.positions(), self._cal["trim"], self.motor.goals
        told = {i: g + trim.get(i, 0) for i, g in goals.items()}
        return {"raw": raw, "pos": {i: None if p is None else p - trim.get(i, 0) for i, p in raw.items()},
                "held": {i: told[i] if p is not None and i in told and abs(told[i] - p) <= SAG_COUNTS else p
                         for i, p in raw.items()}}

    # ---- the guards -------------------------------------------------------------------------------------------------

    def _check(self) -> None:
        """After every IMU sample (board thread, 102 a second)."""
        g = self._guard
        if g is None or self.abort_reason or self.motor.halted:
            return
        s = self.senses
        if g.everyday and (self.board.battery_mv or 0) < EVERYDAY_MV:
            self._trip("low_battery")
        elif any((s.temp[i] or 0) >= HOT_STOP_C for i in g.ids):
            self._trip("hot")
        elif g.tilt is not None:
            tilt = s.tilt or 0.0
            g.over = g.over + 1 if tilt > g.tilt else 0
            g.falling = g.falling + 1 if s.ahead > g.tilt + FALL_AHEAD_DEG and tilt > 12 else 0
            if g.falling >= 3 or g.over >= FALL_HOLD_S * 100:
                self._trip("tilt")

    def _check_imu(self) -> None:
        """While something plays, at least 10 times a second (player thread): a guard needs its sense of balance."""
        g, age = self._guard, self.senses.imu_age()
        if g is not None and g.tilt is not None and not self.abort_reason and (age is None or age > IMU_SILENT_S):
            self._trip("no_imu")

    def _trip(self, reason: str) -> None:
        with self._tripping:
            self.abort_reason, during = reason, self.motor.playing
            self.motor.halt()
            if reason != "no_imu":  # hot, empty or falling: let go (soft joints also take a fall better than stiff ones)
                self.relax()
        log.warning("guard: %s during %s (tilt %.0f, heading for %.0f)", reason, during, self.senses.tilt or 0, self.senses.ahead)
        if reason == "tilt":
            self.notify("falling", tilt=round(self.senses.tilt or 0, 1), ahead=round(self.senses.ahead, 1), move=during)

    def _caught(self, sid: int, at: int, goal: int) -> None:
        log.warning("servo %d (%s) is caught at %d on its way to %d: letting go for a moment", sid, JOINT_NAMES[sid], at, goal)
        self.notify("caught", servo=sid, joint=JOINT_NAMES[sid], at=at, goal=goal, times=self.motor.caught[sid])

    # ---- control ----------------------------------------------------------------------------------------------------

    def begin(self) -> None:
        """A new job may move. Only its worker calls this, never a recovery."""
        self.overtaken = False
        self.cancelled.clear()
        self.motor.caught = {}
        self.motor.ready()
        self.abort_reason = None
        self.count_from_here()

    def count_from_here(self) -> None:
        """How far he leans, turns and goes in this job starts at zero now."""
        self.senses.reset_peaks()
        self.zero = self.senses.heading, list(self.senses.rot)
        self.stood = self.legs.at, time.monotonic()

    def went(self) -> At | None:
        """Where his legs have carried him since then. None: for a while he did not feel them."""
        start, t = self.stood
        return None if self.legs.lost_t > t else self.legs.at.since(start)

    def cancel(self) -> None:
        """End the job, a newer one takes over: the servos finish the frame they are in or follow the new move. Only a
        get-up is played to its end: half way up nothing else can begin."""
        self.overtaken = True
        if not self.rising:
            self.cancelled.set()
            self.motor.halt(freeze=False)

    def stop(self) -> None:
        """Stand still, now."""
        self.cancelled.set()
        self.motor.halt()

    def relax(self) -> None:
        """All bus servo torque off. Safe in any pose: nothing is carried, and the next move() turns it back on."""
        self.motor.limp()

    def torque(self, ids, on: bool) -> None:
        self.motor.torque([int(i) for i in ids if 1 <= int(i) <= 16], on)

    def _sleep(self, s: float) -> bool:
        return not self.cancelled.wait(s)

    def _motions(self, names: list, say: Say, guard_tilt: float | None = None) -> bool:
        motions = [self.studio.load_motion(n) if isinstance(n, str) else n for n in names]
        ids = IDS if not all(isinstance(m, Motion) for m in motions) else tuple(sorted(
            {i for m in motions for f in m.frames for i in f.pos if i <= 16}))
        self.temps(ids)  # at most 5 s old
        hot = self.hottest(ids)
        if hot and hot[2] >= HOT_SKIP_C:
            log.warning("skip %s: %s", names, hot)
            say(f"My {hot[1]} is too hot, at {hot[2]} degrees. I need to cool down first.")
            return False
        if self.cancelled.is_set():
            return False
        self.abort_reason = None
        self.motor.ready()  # a tripped guard halted it; a stop also set `cancelled`, checked right after
        if self.cancelled.is_set():
            self.motor.halt()
            return False
        guard = self._guard = Guard(ids, guard_tilt, self._everyday)
        try:
            for m in motions:
                if isinstance(m, Later):
                    m = m.make()  # not before: it begins where his joints are by now
                if isinstance(m, Motion) and not m.frames:
                    continue
                log.info("motion %s", m.name)
                self.notify("moving", job=self.job, move=m.name, to_floor=self.book.near_the_floor(m.name),
                            **(m.plan if isinstance(m, Steered) else {"frames": [[f.ms, f.pos] for f in m.frames]}))
                if not (self.motor.control(m.name, functools.partial(self._steer, m, guard)) if isinstance(m, Steered)
                        else self.motor.play(m)):
                    break
                if guard.tight:
                    with self._tripping:  # he may fall in this very moment
                        self.abort_reason = self.abort_reason or "cables"
                    break
            else:
                return not (self.cancelled.is_set() or self.abort_reason)
        finally:
            with self._tripping:
                self._guard = None
        if self.abort_reason == "hot":
            say("I'm getting too hot, so I stopped and switched my motors off to cool down.")
        elif self.abort_reason == "tilt":
            say(f"I tilted past {guard_tilt:.0f} degrees, so I stopped.")
        elif self.abort_reason == "no_imu":
            say("I lost my sense of balance, so I stopped.")
        elif self.abort_reason == "low_battery":
            say("My battery ran too low, so I stopped and switched my motors off.")
        elif self.abort_reason == "cables":
            say("My cables don't reach any further, so I stopped.")
        return False

    def _steer(self, m: Steered, guard: Guard, dt: float) -> dict[int, int] | None:
        """The next targets of a move that watches where he leans. A walk ends where his cables do, on both feet."""
        if m.finish and self.strained():
            guard.tight = True
            m.finish()
        return m.step(self.senses, dt)

    # ---- everyday: verified library moves ---------------------------------------------------------------------------

    def ready(self) -> None:
        """Measured conditions, checked before each segment and before any get-up. Raises ValueError with the reason, in words
        that he can pass on."""
        if self.cancelled.is_set():
            raise ValueError("motion cancelled; no recovery")
        age = self.senses.imu_age()
        if age is None or not 0 <= age <= 1:
            raise ValueError("my sense of balance (IMU) is silent, and without it I don't move")
        if (mv := self.board.battery_mv) is None:
            raise ValueError("I can't tell how full my battery is, and without that I don't move")
        if mv < EVERYDAY_MV:
            raise ValueError(f"my battery is down to {mv / 1000:.2f} V, and below {EVERYDAY_MV / 1000} V I don't move")
        if silent := next((JOINT_NAMES[i] for i, t in self.temps().items() if t is None), None):
            raise ValueError(f"I can't tell the temperature of my {silent}, and without that I don't move")
        if (hot := self.hottest())[2] >= EVERYDAY_HOT_C:
            raise ValueError(f"my {hot[1]} has a temperature of {hot[2]} C, and from {EVERYDAY_HOT_C} C on I rest")

    def check_eeprom(self, max_age_s: float = EEPROM_CHECK_S) -> None:
        """The servos' stored offsets and limits are still the ones all moves were made with (config/robot.yaml)."""
        if time.monotonic() - self._eeprom_t < max_age_s:
            return
        stored = self.servo_calibration()
        if wrong := [i for i, want in config.eeprom().items() if stored.get(i) != want]:
            raise ValueError(f"the settings stored in servo {', '.join(map(str, wrong))} (EEPROM calibration) are not the "
                             "ones all moves were made with: no everyday moves before somebody has looked at that")
        self._eeprom_t = time.monotonic()

    def perform(self, action: str, count: int, say: Say, aside: bool = False) -> bool:
        """An everyday job. False when it was cancelled or did not work out; ValueError when it may not start. aside: a
        gesture by the way, for which he never gets up."""
        self.report = Report()
        self._everyday = True
        try:
            self.ready()
            self.check_eeprom()
            return self._perform(action, count, say, aside)
        finally:
            self._everyday = False

    def _perform(self, action: str, count: int, say: Say, aside: bool) -> bool:
        """One fall recovery per job, never after a stop, heat or an empty battery. A segment that was finished is not
        repeated after a fall; the interrupted one is tried once more."""
        if action.startswith("get_up"):
            if action != "get_up" and [action] != self.book.recovery(self._lying_state(0)):
                raise ValueError("this get-up does not fit how I am on the floor")
            return self.recover(say)
        now, ends = self.posture(), self.book.ends(action)
        moves = self.book.resolve(action, count if ends == "standing" else 1)  # once he is down he is down
        if now == ends != "standing" and self.book.is_way_down(action):
            say(ALREADY[ends])
            return now != "kneeling" or self._perform("stand", 1, say, aside=True)  # there his arms come down
        to_floor, recovered = ends == "lying", False
        arms_alone = now == "kneeling" and (aside or self.book.is_aside(action))  # there his hands are free
        if not self.on_his_feet() and not arms_alone:
            if now != "lying" and self.in_hands():
                raise ValueError("I can't begin while somebody is holding me")
            if now == "leaning" and not self._wait_still(PROPPED_S):  # on his own arm perhaps
                return False
            if not self.recover(say):
                return False
            self.report.got_up_first = bool(self.report.rose)
            recovered = self.report.got_up_first and now == "lying"
            self.count_from_here()
        self.asleep = False
        guard = {"standing": EVERYDAY_TILT, "lying": None}.get(ends, POSTURE_TILT)
        for move in moves:
            self.ready()
            ok = self._motions([move], say, guard)
            if self.cancelled.is_set():
                return False
            if not to_floor and not recovered and (self.abort_reason == "tilt" or (ok and self.lying())):
                say("I fell; trying one library get-up before continuing.")
                if not self.recover(say):
                    return False
                recovered = True
                self.report.recoveries += 1
                if not ok:
                    self.ready()
                    ok = self._motions([move], say, guard)
            if not ok or (not to_floor and self.lying()):
                return False
            self.report.segments += 1
        return not self.cancelled.is_set()

    def recover(self, say: Say) -> bool:
        """From the floor to standing with verified get-ups, each chosen from how he lies now. True when he stands. A
        newer job waits for that, a stop does not."""
        self.rising = True
        try:
            return self._recover(say)
        finally:
            self.rising = False
            if self.overtaken:
                self.cancelled.set()

    def _recover(self, say: Say) -> bool:
        for attempt in range(TRIES):  # all within the one recovery a job may use
            if not self._wait_still():
                return False
            self.ready()
            tilt = self.senses.tilt
            if tilt is None:
                raise ValueError("I don't feel how I lie, so I can't get up")
            if self.posture() == "standing":
                return True
            names = self.book.recovery(self._lying_state(attempt))
            if names and attempt == 0 and tilt > UPRIGHT_DEG:  # not from his knees
                self.notify("fell", tilt=round(tilt, 1), up=[round(x, 2) for x in self.senses.up])
            if not names and tilt <= LYING_DEG:  # sagged against his own joint stops, not lying: straighten up
                names = [READY]
            if not names:
                raise ValueError("I know no get-up that fits how I lie")
            log.info("get up, try %d: %s", attempt + 1, names)
            if not self._motions([m for n in names for m in self.book.resolve(n, 1)], say):
                if self.cancelled.is_set() or self.abort_reason:
                    return False
            if not self._sleep(0.4):  # the balance estimate follows the last pose within this time
                return False
            if self.posture() == "standing":
                self.report.rose += names
                self.notify("recovered", tries=attempt + 1, moves=names)
                return True
        say("I tried to get up, but I'm still lying down.")
        return False

    def _wait_still(self, seconds: float = 0.25, timeout: float = 4.0) -> bool:
        """Until he stopped rolling. False when cancelled."""
        end = time.monotonic() + timeout
        while self.senses.still_for() < seconds:
            if not self._sleep(0.02):
                return False
            if time.monotonic() > end:  # nobody rolls this long by himself
                raise ValueError("I can't get up while somebody is holding or moving me")
        return not self.cancelled.is_set()

    def _lying_state(self, attempt: int) -> SimpleNamespace:
        """What motion/recovery.py chooses a get-up from (docs/CORE.md)."""
        s, raw = self.senses, self.senses.positions()
        return SimpleNamespace(attempt=attempt, acc=s.acc, up=tuple(s.up), tilt=s.tilt, joints=self.book.degrees(raw),
                               counts=raw, battery_mv=self.board.battery_mv)

    # ---- raw jobs: learning and the offline agent -------------------------------------------------------------------

    def run(self, action: str, count: int, say: Say, guard_tilt: float | None = None) -> bool:
        """One of RAW, or a sequence of recordings that somebody saved (studio.py). False if it was refused, cancelled or
        ended by a guard. guard_tilt (degrees, opt-in) stops it when Tony tilts past that angle; nothing else reacts to
        tilt."""
        if self.cancelled.is_set():
            return False
        if action == "sleep":
            return self.sleep(say)
        self.asleep = False  # any body move re-enables torque; getting up first is the brain's call
        if action == "settle":
            return self.posture() in ALREADY or self._motions(self.book.resolve(READY), say)
        names = []
        for n in self.studio.skills()[action]["motions"]:
            names += [n[1:]] * count if n.startswith("*") else [n]
        return self._motions(names, say, guard_tilt)

    def play_frames(self, frames, say: Say, guard_tilt: float | None = None, name: str = "_play",
                    balance: str | None = None, balance_from: int = 0) -> bool:
        """A brain's own keyframes (not saved), under the same guards as any skill. balance: the legs that carry him from
        frame `balance_from` on; their ankles answer his lean."""
        frames = parse_frames(frames)
        k = balance_from if balance else len(frames)
        if k and not self._motions([Motion(name, frames[:k])], say, guard_tilt):
            return False
        return not balance or self._motions([self.book.balancing(Motion(name, frames[k:]), balance)], say, guard_tilt)

    def sleep(self, say: Say) -> bool:
        """Lie down, then switch all servo torque off (they cool down; the agent keeps listening). On his knees or his
        seat he carries nothing either and stays there."""
        try:
            lay = self.posture() in ALREADY or self._motions(self.book.resolve("lie_down"), say)
        finally:
            self.relax()  # even if lying down was refused or interrupted
        if not lay:
            return False
        self.board.rgb([(i, 0, 0, 0) for i in (1, 2)])
        self.asleep = True
        return True

    # ---- the servos' own settings -----------------------------------------------------------------------------------

    def servo_calibration(self, ids=IDS) -> dict:
        """What the servos themselves store (EEPROM): offset (-125..125) and angle limits [lo, hi]."""
        out = {}
        for i in ids:
            lim = self.board.bus_read(i, BusCmd.READ_ANGLE_LIMIT)
            out[i] = {"offset": self.board.bus_read(i, BusCmd.READ_OFFSET), "limits": None if lim is None else list(lim)}
        return out

    def servo_calibrate(self, sid: int, offset: int | None = None, limits: list[int] | None = None,
                        save: bool = False) -> dict:
        if not 1 <= sid <= 16:
            raise ValueError("servo ids 1..16")
        self._eeprom_t = -1e9  # compare again before the next everyday move
        if offset is not None:
            if not -125 <= int(offset) <= 125:
                raise ValueError("offset: -125..125")
            self.board.set_offset(sid, int(offset), save=save)  # save=True writes the servo's EEPROM
        if limits is not None:
            lo, hi = int(limits[0]), int(limits[1])
            if not 0 <= lo < hi <= 1000:
                raise ValueError("limits: 0 <= lo < hi <= 1000")
            self.board.set_angle_limit(sid, lo, hi)  # the servo keeps these (EEPROM)
        return self.servo_calibration([sid])[sid]
