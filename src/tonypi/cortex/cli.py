"""tonypi-cortex: run the brain-region harness in simulation, compare presets, or drive the real robot.

  tonypi-cortex sim "go to the red ball" --preset balanced --seed 3 --stream
  tonypi-cortex experiment --presets all --scenarios all --seeds 20 --out runs/cortex-2026-12-09
  tonypi-cortex presets
  tonypi-cortex run "find the red ball"                     # real robot, observe-only (head and camera only)
  tonypi-cortex run "go to the red ball" --allow-motion --deliberate fable

Perception and deliberation run on flagship cloud models (Claude Opus 5.5) over wifi; nothing runs locally.

On the robot, motion needs --allow-motion and the shared robot lock; every body call is tonyd's everyday
``execute`` (curated catalog, reflexes, stop latch). The cerebellum's forward models persist in
~/.local/share/tonypi/cortex/cerebellum.json and are seeded from tonyd's jobs.jsonl on first use.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from tonypi.cortex.brain import PRESETS, Brain


def _sim(a) -> int:
    from tonypi.cortex.experiment import SCENARIOS
    from tonypi.cortex.body import SimBody

    sc = SCENARIOS[a.scenario]
    body = SimBody(sc.objects(), seed=a.seed, **sc.body_kw)
    cfg = PRESETS[a.preset].with_(log_dir=a.log_dir) if a.log_dir else PRESETS[a.preset]
    brain = Brain(body, cfg, seed=a.seed)
    for name, model in sc.known.items():
        brain.columns.learn(name, model)
    goals = brain.request(a.request or sc.request)
    if not goals:
        print("no goal adopted:", brain.prefrontal.thoughts[-1:] or "unparsed request", file=sys.stderr)
        return 2
    seen = 0
    start = body.clock()
    while brain.cycles < a.max_cycles and body.clock() - start < a.seconds and brain.prefrontal.active():
        p = brain.step()
        if a.stream:
            for r in list(brain.ws.stream)[seen:]:
                print(f"[{r['t']:7.1f}s] aware  {r['kind']:<16} {r['key']:<28} {json.dumps(r['data'])}")
            seen = len(brain.ws.stream)
            if p is not None:
                print(f"[{body.clock():7.1f}s] act    {p.label():<45} <- {p.source}: {p.reason}")
    s = brain.summary(body.clock() - start)
    s["true_distance_m"] = round(body.distance_to(sc.target), 3) if any(o.name == sc.target for o in body.objects) \
        else None
    print(json.dumps(s, indent=1))
    return 0 if s["success"] else 1


def _experiment(a) -> int:
    from tonypi.cortex import experiment

    presets = list(PRESETS) if a.presets == "all" else a.presets.split(",")
    scenarios = list(experiment.SCENARIOS) if a.scenarios == "all" else a.scenarios.split(",")
    rows = experiment.run(presets, scenarios, list(range(a.seeds)), Path(a.out) if a.out else None,
                          log_streams=a.log_streams)
    print(experiment.table(rows))
    return 0


def _run(a) -> int:
    from tonypi.cortex.body import TonydBody, claude_vision, lab_color_vision
    from tonypi.tonyd.studio import USER_DIR

    vision = {"claude": claude_vision, "colors": lab_color_vision}.get(a.vision, lambda: None)()
    body = TonydBody(allow_motion=a.allow_motion, vision=vision)
    deliberator = None
    if a.deliberate in ("claude", "fable"):
        from tonypi.cortex.prefrontal import CLAUDE_DEFAULT_MODEL, CLAUDE_ESCALATION_MODEL, claude_deliberator
        deliberator = claude_deliberator(CLAUDE_ESCALATION_MODEL if a.deliberate == "fable" else CLAUDE_DEFAULT_MODEL)
    elif a.deliberate == "gemini":
        from tonypi.cortex.prefrontal import gemini_deliberator
        deliberator = gemini_deliberator()
    log_dir = Path(a.log_dir or USER_DIR / "cortex")
    cfg = PRESETS[a.preset].with_(log_dir=str(log_dir), auto_get_up=a.auto_get_up)
    brain = Brain(body, cfg, deliberator=deliberator)
    cb_path = log_dir / "cerebellum.json"
    if cb_path.exists():
        brain.cerebellum.load(cb_path)
    else:
        n = brain.cerebellum.seed_from_jobs(USER_DIR / "jobs.jsonl")
        print(f"cerebellum seeded from {n} measured jobs", file=sys.stderr)
    brain.request(a.request)
    try:
        s = brain.run(max_seconds=a.seconds)
    except KeyboardInterrupt:
        body.stop()
        s = brain.summary()
    finally:
        body.close()
    print(json.dumps(s, indent=1))
    return 0 if s["success"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tonypi-cortex", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sim", help="one simulated run")
    s.add_argument("request", nargs="?", default="")
    s.add_argument("--scenario", default="fetch_behind")
    s.add_argument("--preset", default="balanced", choices=sorted(PRESETS))
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--seconds", type=float, default=900)
    s.add_argument("--max-cycles", type=int, default=2000)
    s.add_argument("--stream", action="store_true", help="print the stream of consciousness and actions")
    s.add_argument("--log-dir")
    s.set_defaults(fn=_sim)

    e = sub.add_parser("experiment", help="presets x scenarios x seeds in simulation")
    e.add_argument("--presets", default="all")
    e.add_argument("--scenarios", default="all")
    e.add_argument("--seeds", type=int, default=10)
    e.add_argument("--out")
    e.add_argument("--log-streams", action="store_true")
    e.set_defaults(fn=_experiment)

    p = sub.add_parser("presets", help="list the configuration hypotheses")
    p.set_defaults(fn=lambda a: print(json.dumps({k: asdict(v) for k, v in PRESETS.items()}, indent=1)) or 0)

    r = sub.add_parser("run", help="the real robot through tonyd (observe-only unless --allow-motion)")
    r.add_argument("request")
    r.add_argument("--preset", default="balanced", choices=sorted(PRESETS))
    r.add_argument("--seconds", type=float, default=300)
    r.add_argument("--allow-motion", action="store_true")
    r.add_argument("--no-auto-get-up", dest="auto_get_up", action="store_false")
    r.add_argument("--vision", choices=["claude", "colors", "none"], default="claude",
                   help="claude = Opus 5.5 on the head camera (default); colors = LAB colour blobs (opencv)")
    r.add_argument("--deliberate", choices=["claude", "fable", "gemini", "none"], default="claude",
                   help="System 2 on impasses: claude = Opus 5.5 (default), fable = Fable 5.2 for hard cases")
    r.add_argument("--log-dir")
    r.set_defaults(fn=_run)

    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
