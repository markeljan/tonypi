"""Self-made moves, simulation reports and body trials, as plain JSON under ~/.local/share/tonypi/lab/.

    moves/<name>.json    {"move": {...}, "created", "updated", "trials": {"ok": n, "failed": n}, "last_report"}
    reports/<id>.json    one gate evaluation: compiled frames, physics, checks, verdict (images beside it)
    trials.jsonl         every body run with its sim-to-real comparison
    poses.json           named start poses besides stand and home (every joint at zero)

The basic moves (data/moves/) can be read and simulated here too, but not changed.
"""

from __future__ import annotations

import base64
import contextlib
import json
import threading
import time
import uuid
from pathlib import Path

from tonypi.core.files import keep, kept
from tonypi.motion.library import REPO_DATA_DIR

from .moves import NAME_RE, MoveError, read_file, standing, validate

BASIC = REPO_DATA_DIR / "moves"


class Library:
    def __init__(self, root: Path, basic: Path = BASIC) -> None:
        self.root, self.basic = Path(root), basic
        self.moves_dir = self.root / "moves"
        self.reports_dir = self.root / "reports"
        for d in (self.moves_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # ---- moves ------------------------------------------------------------------------------------------------------

    def _path(self, name: str) -> Path | None:
        if NAME_RE.match(name):
            for folder in (self.moves_dir, self.basic):
                if read_file(p := folder / f"{name}.json"):
                    return p
        return None

    def has(self, name: str) -> bool:
        return self._path(name) is not None

    def own(self) -> list[dict]:
        """The moves he or a brain made up."""
        return [self._row(row) for p in sorted(self.moves_dir.glob("*.json")) if (row := kept(p))]

    def list(self) -> list[dict]:
        """Those, and the basic ones (walks are not moves: they are steered while they run)."""
        own = self.own()
        basic = {p.stem: read_file(p) for p in sorted(self.basic.glob("*.json"))}
        return own + [self._row(row | {"basic": True}) for name, row in basic.items()
                      if "move" in row and name not in {r["name"] for r in own}]

    @staticmethod
    def _row(row: dict) -> dict:
        m = row["move"]
        ms = sum(k["ms"] + k.get("hold_ms", 0) for k in m["keyframes"]) + m.get("return_ms", 900) * bool(m.get("return_to_start"))
        return {"name": m["name"], "description": m.get("description", ""), "tags": m.get("tags", []),
                "keyframes": len(m["keyframes"]), "author": "basic" if row.get("basic") else m.get("author"), "duration_ms": ms,
                "updated": row.get("updated"), "trials": row.get("trials", {"ok": 0, "failed": 0}), "last_sim": row.get("last_sim")}

    def get(self, name: str) -> dict:
        p = self._path(name)
        row = read_file(p) if p else {}
        if "move" not in row:
            raise MoveError(f"no saved move {name!r}")
        return row

    def save(self, move: dict, overwrite: bool = True, note: str = "") -> dict:
        m = validate(move)
        p = self.moves_dir / f"{m['name']}.json"
        if (self.basic / p.name).exists():
            raise MoveError(f"{m['name']} is a basic move; choose another name")
        with self._lock:
            old = kept(p)
            if old and not overwrite:
                raise MoveError(f"a move named {m['name']} exists; pass overwrite or choose another name")
            now = time.strftime("%Y-%m-%dT%H:%M:%S")
            row = {"move": m, "created": old["created"] if old else now, "updated": now,
                   "trials": {"ok": 0, "failed": 0} if not old or old["move"] != m else old.get("trials"),
                   "last_sim": old.get("last_sim") if old and old["move"] == m else None,
                   "history": ((old or {}).get("history", []) + [{"t": now, "note": note[:200]}])[-50:]}
            keep(p, row)
        return {"saved": m["name"], "overwrote": bool(old)}

    def delete(self, name: str) -> dict:
        p = self._path(name)
        if p is None or p.parent != self.moves_dir:
            raise MoveError(f"no self-made move {name!r}")
        trash = self.root / "deleted"
        trash.mkdir(exist_ok=True)
        p.replace(trash / f"{name}-{int(time.time())}.json")  # kept, never silently destroyed
        return {"deleted": name}

    def note_sim(self, name: str, report: dict) -> None:
        p = self.moves_dir / f"{name}.json"
        with self._lock:
            if (row := kept(p)) and row["move"] == report["compiled"]["move"]:
                row["last_sim"] = {"report": report["id"], "passed": report["verdict"]["passed"], "t": report["t"],
                                   "calibration": report["compiled"]["calibration"]}
                keep(p, row)

    def note_trial(self, move: dict, trial: dict) -> None:
        """How it went on the body. It counts for the saved move if that is exactly this one, and if nothing else ended it."""
        with self._lock:
            with open(self.root / "trials.jsonl", "a") as f:
                f.write(json.dumps(trial) + "\n")
            p = self.moves_dir / f"{move['name']}.json"
            if not trial["broken_off"] and (row := kept(p)) and row["move"] == move:
                t = row.setdefault("trials", {"ok": 0, "failed": 0})
                t["ok" if trial["ok"] else "failed"] += 1
                keep(p, row)

    def trials(self, name: str | None = None, limit: int = 20) -> list[dict]:
        p = self.root / "trials.jsonl"
        if not p.exists():
            return []
        rows = []
        for line in p.read_text(errors="replace").splitlines():
            with contextlib.suppress(ValueError):  # half a line: he was switched off
                rows.append(json.loads(line))
        if name:
            rows = [r for r in rows if r.get("move") == name]
        return rows[-limit:]

    # ---- reports ----------------------------------------------------------------------------------------------------

    def save_report(self, report: dict) -> dict:
        rid = report.get("id") or uuid.uuid4().hex[:12]
        report["id"] = rid
        images = report["physics"].pop("images", []) or []
        paths = []
        for n, img in enumerate(images):
            path = self.reports_dir / f"{rid}-{n}.jpg"
            path.write_bytes(base64.b64decode(img))
            paths.append(path.name)
        report["images"] = paths
        (self.reports_dir / f"{rid}.json").write_text(json.dumps(report, indent=1))  # his body does not wait for the disk
        self._prune()
        return report

    def report(self, rid: str) -> dict:
        if not rid.isalnum():
            raise MoveError("bad report id")
        if (report := kept(self.reports_dir / f"{rid}.json")) is None:
            raise MoveError(f"no simulation report {rid}")
        c = report["compiled"]  # JSON turned the servo-id keys into strings
        c["start_raw"] = {int(k): v for k, v in c["start_raw"].items()}
        c["start_deg"] = {int(k): v for k, v in c["start_deg"].items()}
        c["raw_frames"] = [{"ms": f["ms"], "pos": {int(k): v for k, v in f["pos"].items()}} for f in c["raw_frames"]]
        c["frames_deg"] = [f | {"pose": {int(k): v for k, v in f["pose"].items()}} for f in c["frames_deg"]]
        if report.get("physics", {}).get("end_joints_deg"):
            report["physics"]["end_joints_deg"] = {int(k): v for k, v in report["physics"]["end_joints_deg"].items()}
        return report

    def recent_reports(self, limit: int = 30) -> list[dict]:
        rows = []
        for p in sorted(self.reports_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
            if (r := kept(p)) is None:
                continue
            rows.append({"id": r["id"], "t": r["t"], "move": r["compiled"]["move"]["name"],
                         "passed": r["verdict"]["passed"], "summary": r["verdict"]["summary"],
                         "executed": bool(r.get("trial"))})
        return rows

    def attach_trial(self, rid: str, trial: dict) -> None:
        r = self.report(rid)
        r["trial"] = trial
        keep(self.reports_dir / f"{rid}.json", r)

    def _prune(self, newest: int = 500) -> None:
        files = sorted(self.reports_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for p in files[:-newest]:
            for img in self.reports_dir.glob(f"{p.stem}-*.jpg"):
                img.unlink(missing_ok=True)
            p.unlink(missing_ok=True)

    # ---- named poses ------------------------------------------------------------------------------------------------

    def poses(self) -> dict:
        data = kept(self.root / "poses.json", {})
        return {"home": {str(s): 0.0 for s in range(1, 17)}, "stand": {str(s): v for s, v in standing().items()}} | data

    def save_pose(self, name: str, pose_deg: dict) -> dict:
        if not NAME_RE.match(name) or name in ("home", "stand"):
            raise MoveError("pose name: lowercase letters/digits/_ (home and stand are built in)")
        p = self.root / "poses.json"
        with self._lock:
            data = kept(p, {})
            data[name] = {str(k): round(float(v), 2) for k, v in pose_deg.items()}
            keep(p, data)
        return {"saved_pose": name}
