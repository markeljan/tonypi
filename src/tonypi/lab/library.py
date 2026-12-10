"""Saved moves, simulation reports and body trials, as plain JSON under ~/.local/share/tonypi/lab/.

    moves/<name>.json    {"move": {...}, "created", "updated", "trials": {"ok": n, "failed": n}, "last_report"}
    reports/<id>.json    one gate evaluation: compiled frames, physics, checks, verdict (images beside it)
    trials.jsonl         every body run with its sim-to-real comparison
    poses.json           named start poses (home, Tony's measured stand, ...)
"""

from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from pathlib import Path

from .moves import NAME_RE, MoveError, validate


class Library:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.moves_dir = self.root / "moves"
        self.reports_dir = self.root / "reports"
        for d in (self.moves_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seed()

    def _seed(self) -> None:
        """A first library (one arm up, waves, a small squat) so a new lab has something to simulate and copy.
        Written once into an empty library; never over a saved move."""
        marker = self.root / ".seeded"
        if marker.exists() or any(self.moves_dir.glob("*.json")):
            return
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        for move in json.loads((Path(__file__).parent / "starter_moves.json").read_text()):
            m = validate(move | {"author": "starter"})
            self._write(self.moves_dir / f"{m['name']}.json", {"move": m, "created": now, "updated": now,
                                                               "trials": {"ok": 0, "failed": 0}, "last_sim": None,
                                                               "history": [{"t": now, "note": "starter move"}]})
        marker.write_text(now)

    @staticmethod
    def _write(path: Path, data) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(path)

    # ---- moves ------------------------------------------------------------------------------------------------------

    def list(self) -> list[dict]:
        out = []
        for p in sorted(self.moves_dir.glob("*.json")):
            row = json.loads(p.read_text())
            m = row["move"]
            out.append({"name": m["name"], "description": m["description"], "tags": m.get("tags", []),
                        "keyframes": len(m["keyframes"]), "author": m.get("author"), "updated": row.get("updated"),
                        "trials": row.get("trials", {"ok": 0, "failed": 0}), "last_sim": row.get("last_sim")})
        return out

    def get(self, name: str) -> dict:
        p = self.moves_dir / f"{name}.json"
        if not NAME_RE.match(name) or not p.exists():
            raise MoveError(f"no saved move {name!r}")
        return json.loads(p.read_text())

    def save(self, move: dict, overwrite: bool = True, note: str = "") -> dict:
        m = validate(move)
        p = self.moves_dir / f"{m['name']}.json"
        with self._lock:
            old = json.loads(p.read_text()) if p.exists() else None
            if old and not overwrite:
                raise MoveError(f"a move named {m['name']} exists; pass overwrite or choose another name")
            now = time.strftime("%Y-%m-%dT%H:%M:%S")
            row = {"move": m, "created": old["created"] if old else now, "updated": now,
                   "trials": {"ok": 0, "failed": 0} if not old or old["move"] != m else old.get("trials"),
                   "last_sim": old.get("last_sim") if old and old["move"] == m else None,
                   "history": ((old or {}).get("history", []) + [{"t": now, "note": note[:200]}])[-50:]}
            self._write(p, row)
        return {"saved": m["name"], "overwrote": bool(old)}

    def delete(self, name: str) -> dict:
        p = self.moves_dir / f"{name}.json"
        if not NAME_RE.match(name) or not p.exists():
            raise MoveError(f"no saved move {name!r}")
        trash = self.root / "deleted"
        trash.mkdir(exist_ok=True)
        p.replace(trash / f"{name}-{int(time.time())}.json")  # kept, never silently destroyed
        return {"deleted": name}

    def note_sim(self, name: str, report: dict) -> None:
        p = self.moves_dir / f"{name}.json"
        if not p.exists():
            return
        with self._lock:
            row = json.loads(p.read_text())
            if row["move"] == report["compiled"]["move"]:
                row["last_sim"] = {"report": report["id"], "passed": report["verdict"]["passed"], "t": report["t"],
                                   "calibration": report["compiled"]["calibration"]}
                self._write(p, row)

    def note_trial(self, name: str, trial: dict) -> None:
        with self._lock:
            with open(self.root / "trials.jsonl", "a") as f:
                f.write(json.dumps(trial) + "\n")
            p = self.moves_dir / f"{name}.json"
            if p.exists():
                row = json.loads(p.read_text())
                t = row.setdefault("trials", {"ok": 0, "failed": 0})
                t["ok" if trial["ok"] else "failed"] += 1
                self._write(p, row)

    def trials(self, name: str | None = None, limit: int = 20) -> list[dict]:
        p = self.root / "trials.jsonl"
        if not p.exists():
            return []
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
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
        self._write(self.reports_dir / f"{rid}.json", report)
        self._prune()
        return report

    def report(self, rid: str) -> dict:
        if not rid.isalnum():
            raise MoveError("bad report id")
        p = self.reports_dir / f"{rid}.json"
        if not p.exists():
            raise MoveError(f"no simulation report {rid}")
        report = json.loads(p.read_text())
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
            r = json.loads(p.read_text())
            rows.append({"id": r["id"], "t": r["t"], "move": r["compiled"]["move"]["name"],
                         "passed": r["verdict"]["passed"], "summary": r["verdict"]["summary"],
                         "executed": bool(r.get("trial"))})
        return rows

    def attach_trial(self, rid: str, trial: dict) -> None:
        r = self.report(rid)
        r["trial"] = trial
        self._write(self.reports_dir / f"{rid}.json", r)

    def _prune(self, keep: int = 500) -> None:
        files = sorted(self.reports_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for p in files[:-keep]:
            for img in self.reports_dir.glob(f"{p.stem}-*.jpg"):
                img.unlink(missing_ok=True)
            p.unlink(missing_ok=True)

    # ---- named poses ------------------------------------------------------------------------------------------------

    def poses(self) -> dict:
        p = self.root / "poses.json"
        data = json.loads(p.read_text()) if p.exists() else {}
        return {"home": {str(s): 0.0 for s in range(1, 17)}} | data

    def save_pose(self, name: str, pose_deg: dict) -> dict:
        if not NAME_RE.match(name) or name == "home":
            raise MoveError("pose name: lowercase letters/digits/_ (home is built in)")
        p = self.root / "poses.json"
        with self._lock:
            data = json.loads(p.read_text()) if p.exists() else {}
            data[name] = {str(k): round(float(v), 2) for k, v in pose_deg.items()}
            self._write(p, data)
        return {"saved_pose": name}
