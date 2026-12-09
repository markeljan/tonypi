"""Brainstem + hypothalamus: interoception, homeostatic drives, affect and vetoes. No learning, no LLM.

The brainstem relays body state into a normalised ``Interoception`` and posts *changes* (fell, latched, camera lost)
to the workspace. The hypothalamus turns interoception into drives in 0..1 (need for energy, cooling, stability,
novelty), a two-dimensional affect (valence, arousal) and a set of vetoed action families. The vetoes mirror the
robot's real limits (CLAUDE.md): a stop latch vetoes all motion until the owner speaks; battery < 11.0 V or hottest
servo >= 70 C vetoes body work except resting; lying vetoes everything except get_up (and get_up itself only when
the auto-recover policy is on, since recovery normally belongs to tonyd and the owner).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tonypi.cortex.workspace import Content, Workspace

MOTION_FAMILIES = frozenset({"move", "posture", "gesture", "get_up", "look", "scan"})


@dataclass
class Interoception:
    battery_v: float | None = None
    hottest_c: float | None = None
    tilt_deg: float | None = None
    heading_deg: float | None = None
    lying: bool = False
    latched: bool = False
    camera_ok: bool = True
    head_pan: float = 0.0

    @classmethod
    def from_state(cls, st: dict) -> "Interoception":
        hottest = st.get("hottest")
        hot = None
        if isinstance(hottest, (list, tuple)) and len(hottest) == 2:
            hot = float(hottest[1])
        elif isinstance(hottest, (int, float)):
            hot = float(hottest)
        mv = st.get("battery_mv")
        tilt = st.get("tilt_deg")
        return cls(battery_v=None if mv is None else mv / 1000.0, hottest_c=hot,
                   tilt_deg=None if tilt is None else float(tilt),
                   heading_deg=st.get("heading_deg"), lying=bool(st.get("lying")),
                   latched=bool(st.get("stop_latched")), camera_ok=bool((st.get("camera") or {}).get("ok", True)),
                   head_pan=float((st.get("head_deg") or {}).get("pan", 0.0)))


class Brainstem:
    name = "brainstem"

    def __init__(self, ws: Workspace) -> None:
        self.ws = ws
        self.intero = Interoception()

    def sense(self, state: dict) -> Interoception:
        new = Interoception.from_state(state)
        old = self.intero
        if new.lying != old.lying:
            self.ws.post(Content("percept", self.name, "posture", {"lying": new.lying, "tilt_deg": new.tilt_deg},
                                 salience=0.95, surprise=1.0 if new.lying else 0.2))
        if new.latched != old.latched:
            self.ws.post(Content("percept", self.name, "stop_latch", {"latched": new.latched}, salience=1.0))
        if new.camera_ok != old.camera_ok:
            self.ws.post(Content("percept", self.name, "camera", {"ok": new.camera_ok}, salience=0.7))
        self.intero = new
        return new


@dataclass
class Drives:
    energy: float = 0.0  # need to rest/charge
    heat: float = 0.0  # need to cool
    stability: float = 0.0  # need to regain balance
    curiosity: float = 0.3  # need for novelty
    valence: float = 0.0  # -1..1
    arousal: float = 0.0  # 0..1
    vetoes: set[str] = field(default_factory=set)

    def as_dict(self) -> dict:
        return {k: round(v, 3) for k, v in self.__dict__.items() if isinstance(v, float)} | {
            "vetoes": sorted(self.vetoes)}


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


class Hypothalamus:
    name = "hypothalamus"

    def __init__(self, ws: Workspace, curiosity_tau_s: float = 60.0, auto_get_up: bool = False,
                 battery_floor_v: float = 11.0, heat_limit_c: float = 70.0) -> None:
        self.ws = ws
        self.curiosity_tau_s = curiosity_tau_s
        self.auto_get_up = auto_get_up
        self.battery_floor_v = battery_floor_v
        self.heat_limit_c = heat_limit_c
        self.drives = Drives()
        self.reward_ema = 0.0
        self._posted: dict[str, float] = {}

    def update(self, intero: Interoception, dt: float, novelty: float = 0.0, reward: float | None = None) -> Drives:
        d = self.drives
        if intero.battery_v is not None:
            d.energy = _clamp((11.6 - intero.battery_v) / (11.6 - self.battery_floor_v))
        if intero.hottest_c is not None:
            d.heat = _clamp((intero.hottest_c - 55.0) / (self.heat_limit_c - 55.0))
        d.stability = 1.0 if intero.lying else _clamp(abs(intero.tilt_deg or 0.0) / 30.0)
        d.curiosity = _clamp(d.curiosity + dt / self.curiosity_tau_s - novelty)
        if reward is not None:
            self.reward_ema = 0.8 * self.reward_ema + 0.2 * reward
        d.arousal = _clamp(max(d.energy, d.heat, d.stability, 0.5 * d.curiosity))
        d.valence = max(-1.0, min(1.0, self.reward_ema - (d.energy + d.heat + d.stability) / 3))

        v: set[str] = set()
        if intero.latched:
            v |= MOTION_FAMILIES
        else:
            low = intero.battery_v is not None and intero.battery_v < self.battery_floor_v
            hot = intero.hottest_c is not None and intero.hottest_c >= self.heat_limit_c
            if low or hot:
                v |= {"move", "gesture", "get_up", "scan"}  # posture:rest stays allowed
            if intero.lying:
                v |= {"move", "gesture", "posture", "scan"}
                if not self.auto_get_up:
                    v.add("get_up")
        d.vetoes = v

        # Attention gains: strong needs make drive content win the workspace; curiosity favours percepts.
        self.ws.gains["drive"] = 1.0 + d.arousal
        self.ws.gains["percept"] = 1.0 + 0.5 * d.curiosity
        self.ws.gains["object"] = 1.0 + 0.5 * d.curiosity
        for name in ("energy", "heat", "stability"):
            level = getattr(d, name)
            if level >= 0.6 and self._posted.get(name, 0.0) < 0.6:
                self.ws.post(Content("drive", self.name, f"drive:{name}", {"level": round(level, 2)},
                                     salience=0.6 + 0.4 * level))
            self._posted[name] = level
        return d
