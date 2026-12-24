"""Which model does which job, and how to reach it.

    from tonypi.mind.models import ask

    ask("Say goodnight.")                                                         # -> "Goodnight."
    ask("Did he fall?", images=[jpeg], schema={"type": "object", ...}, job="judge")   # -> {"fell": False, ...}

Every job has a list of routes, best first. Subscriptions come first: Claude through `claude -p` and ChatGPT through
`codex exec`, on the owner's plans. API keys are for what has no plan to use (Google, ElevenLabs) and for the day a
subscription is out of reach. A route that fails is left alone for a while and the next one answers, so one provider
having a bad day costs a few seconds, not Tony's mind.

`TONYPI_MODEL_<JOB>` replaces a list ("codex:gpt-6.2-sol:low,gemini:gemini-helium"); `tony models` shows what works.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

log = logging.getLogger(__name__)

CODEX_HOME = Path(os.environ.get("TONYPI_LIVE_CODEX_HOME", "/home/pi/.config/tonypi/codex-live"))
NOT_THE_KEY = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")  # `claude` would bill it instead of the plan
PLAIN = "You answer one question for a small robot. Give the answer and nothing else."
# his own tools, for a question that may need them: the same as in the deep brain's config (codex-live.config.toml)
SERVERS = {"tonypi": "http://127.0.0.1:8765/mcp", "phone": "http://127.0.0.1:8767/mcp"}
NOT_HIS = "mcp__tonypi__say,mcp__phone__phone_say"  # the answer is spoken anyway


@dataclass(frozen=True)
class Route:
    via: str  # claude and codex: the owner's subscriptions. gemini, anthropic, eleven: an API key
    model: str
    effort: str = ""
    tier: str = ""  # "fast": the same model sooner, for more money (eleven only; the deep brain is always fast)

    def __str__(self) -> str:
        return ":".join((self.via, self.model, self.effort, self.tier)).rstrip(":")


def _routes(text: str) -> list[Route]:
    return [Route(*x.strip().split(":")) for x in text.split(",") if x.strip()]


# Best first. What each job needs, and why these: docs/MIND.md.
JOBS: dict[str, list[Route]] = {job: _routes(text) for job, text in {
    # talking: his voice in ElevenLabs with the quickest head that is still honest and picks the right tool (measured:
    # docs/MIND.md), then the same voice with another head. ChatGPT's own voice and Google's speak only for a Tony who has
    # no voice yet, that is no ElevenLabs key (`routes`)
    "voice": "eleven:deepseek-v41-flash-1214:none, eleven:gemini-helium:minimal, codex:gpt-live-1.2, gemini:gemini-live-1",
    # the deep brain: tools, code, long tasks; without Codex, the web and his own tools. "hard" is for when it says so itself
    "deep": "codex:gpt-6.2-sol:low, claude:claude-opus-5-6:low, gemini:gemini-4-neon, anthropic:claude-opus-5-6:low",
    "hard": "codex:gpt-6.3-astra:medium, claude:claude-fable-5-2:high",
    # one question, one answer
    "ask": "claude:claude-opus-5-6:low, codex:gpt-6.2-sol:low, gemini:gemini-4-neon, anthropic:claude-opus-5-6:low",
    # is this picture what I expected? A person is not waiting, being right matters
    "judge": "claude:claude-opus-5-6:medium, codex:gpt-6.2-sol:medium, gemini:gemini-4-neon, "
             "anthropic:claude-opus-5-6:medium",
    # what do I see? Many times an hour and quickly, so the fastest good eyes go first
    "look": "gemini:gemini-helium:low, codex:gpt-6-luna:low, claude:claude-haiku-5-5:low, "
            "anthropic:claude-haiku-5-5:low",
    # who was that said to? He waits for it with his answer, so it is held open for a whole conversation (`Open`)
    "whom": "claude:claude-opus-5-6:low",
    # where exactly is it? Points and boxes
    "point": "gemini:gemini-robotics-er-2-preview:low, gemini:gemini-helium:low",
    # what was worth remembering: small, often, in the background
    "note": "claude:claude-haiku-5-5:medium, codex:gpt-6-luna:medium, gemini:gemini-helium, "
            "anthropic:claude-haiku-5-5:medium",
    # tidying the whole memory, once a night
    "sleep": "claude:claude-opus-5-6:high, codex:gpt-6.2-sol:high, gemini:gemini-4-neon, "
             "anthropic:claude-opus-5-6:medium",
}.items()}


class NoModel(RuntimeError):
    """Every route for a job failed; the message says why each did."""


class Refused(RuntimeError):
    """The model declined. Another provider may not, but the route itself is healthy."""


def routes(job: str) -> list[Route]:
    if own := os.environ.get(f"TONYPI_MODEL_{job.upper()}"):
        return [] if own == "none" else _routes(own)
    if job == "voice" and not missing("eleven"):  # he has his own voice: nobody else ever speaks for him
        return [r for r in JOBS[job] if r.via == "eleven"]
    return JOBS.get(job) or JOBS["ask"]


# ---- is a route worth trying? ---------------------------------------------------------------------------------------

def binary(name: str) -> str | None:
    """A command line tool, also where a systemd service's short PATH does not look. The Claude Agent SDK, which the lab's
    chat uses, brings a Claude Code of its own."""
    home, sdk = Path.home(), find_spec("claude_agent_sdk") if name == "claude" else None
    return shutil.which(name) or shutil.which(name, path=os.pathsep.join(map(str, (
        home / ".local/bin", home / ".bun/bin", home / ".npm-global/bin", "/usr/local/bin", "/opt/homebrew/bin",
        *([Path(sdk.origin).parent / "_bundled"] if sdk else [])))))


def missing(via: str) -> str:
    """What this way in still needs, or "" when it can be tried. Looks only at what is on disk: it costs nothing."""
    if via == "claude":
        if not binary("claude"):
            return "Claude Code is not installed"
        signed_in = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or (Path.home() / ".claude/.credentials.json").exists()
        return "" if signed_in or os.uname().sysname == "Darwin" else "Claude Code is not signed in"  # a Mac: keychain
    if via == "codex":
        if not binary("codex"):
            return "Codex is not installed"
        return "" if (codex_home() / "auth.json").exists() else "Codex is not signed in"
    key = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "eleven": "ELEVENLABS_API_KEY"}[via]
    return "" if os.environ.get(key) else f"no {key}"


def codex_home() -> Path:
    """Where the ChatGPT sign-in is kept: the robot's own, or this computer's."""
    return CODEX_HOME if CODEX_HOME.exists() else Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))


class _Health:
    """Routes that failed rest: 1, 2, 4 ... minutes, at most an hour."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.bad: dict[Route, tuple[int, float, str]] = {}  # failures in a row, try again at, last error
        self.took: dict[Route, float] = {}  # seconds of the last answer

    def resting(self, r: Route) -> str:
        n, until, why = self.bad.get(r, (0, 0.0, ""))
        return why if time.monotonic() < until else ""

    def ok(self, r: Route, seconds: float) -> None:
        with self.lock:
            self.bad.pop(r, None)
            self.took[r] = seconds

    def failed(self, r: Route, why: str, rest_s: float = 0.0) -> None:
        with self.lock:
            n = self.bad.get(r, (0, 0.0, ""))[0] + 1
            self.bad[r] = (n, time.monotonic() + (rest_s or min(3600, 60 * 2 ** (n - 1))), why)


health = _Health()


def pick(job: str) -> Route | None:
    """The best route for a job that can be tried now (for callers that hold a session open, like the voice)."""
    return next((r for r in routes(job) if not missing(r.via) and not health.resting(r)), None)


def ask(prompt: str, images: Iterable[bytes] = (), schema: dict | None = None, job: str = "ask", system: str = "",
        timeout: float = 90, tools: bool = False):
    """One answer from the best model for `job`: text, or a dict when a JSON `schema` is given (write it strictly:
    every property required, additionalProperties false). `images` are JPEG or PNG bytes. With `tools` it may look things
    up on the web, and Claude has the robot's own tools too: that takes its time. Blocks, so call it from a thread.
    Raises NoModel when no route answers within `timeout` seconds."""
    images, why, deadline = list(images), [], time.monotonic() + timeout
    for r in routes(job):
        problem = missing(r.via) or health.resting(r)
        left = deadline - time.monotonic()
        if problem or left < 2:
            why.append(f"{r}: {problem or 'no time left'}")
            continue
        t0 = time.monotonic()
        try:
            answer = RUNNERS[r.via](r, prompt, system or PLAIN, schema, images, left, tools)
            if schema is not None and not isinstance(answer, dict):
                raise ValueError("the answer is not a JSON object")
            health.ok(r, time.monotonic() - t0)
            return answer
        except Refused as e:
            why.append(f"{r}: declined ({e})")
        except Exception as e:
            text = " ".join(str(e).split())[:300] or type(e).__name__
            log.warning("%s for %s failed after %.1f s: %s", r, job, time.monotonic() - t0, text)
            health.failed(r, text)
            why.append(f"{r}: {text}")
    raise NoModel(f"no model for {job}: " + "; ".join(why))


# ---- the ways in ----------------------------------------------------------------------------------------------------

_slots = threading.BoundedSemaphore(2)  # each command line tool takes a few hundred MB of the Pi's memory


def _mime(image: bytes) -> str:
    return "image/png" if image[:4] == b"\x89PNG" else "image/jpeg"


def _command(cmd: list[str], stdin: str, timeout: float, drop: tuple[str, ...], cwd: str, **env: str) -> str:
    """Run a command line tool on the subscription: with an API key in its environment it would bill that instead."""
    environ = {k: v for k, v in os.environ.items() if k not in drop} | env
    if not _slots.acquire(timeout=timeout):
        raise TimeoutError("two other questions are still running")
    try:
        p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=environ)
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"no answer in {timeout:.0f} s") from None
    finally:
        _slots.release()
    if p.returncode and not p.stdout.strip():
        raise RuntimeError((p.stderr.strip() or f"exit code {p.returncode}")[-600:])
    return p.stdout


def _claude_cmd(r: Route, system: str, *more: str, tools: str = "") -> list[str]:
    return [binary("claude"), "-p", "--model", r.model, "--input-format", "stream-json", "--output-format",
            "stream-json", "--verbose", "--tools", tools, "--setting-sources", "", "--strict-mcp-config",
            "--disable-slash-commands", "--no-session-persistence", "--system-prompt", system,
            *(["--effort", r.effort] if r.effort else []), *more]


def _claude_line(prompt: str, images: Iterable[bytes] = ()) -> str:
    content = [{"type": "image", "source": {"type": "base64", "media_type": _mime(i),
                                            "data": base64.b64encode(i).decode()}} for i in images]
    return json.dumps({"type": "user", "message": {"role": "user", "content": [*content, {"type": "text",
                                                                                         "text": prompt}]}}) + "\n"


def _claude_end(line: str | bytes) -> dict | None:
    """The answer, if this line of its output is the one that ends a question."""
    try:
        d = json.loads(line)
    except ValueError:
        return None
    if d.get("type") != "result":
        return None
    if d.get("is_error") or d.get("subtype") != "success":
        raise RuntimeError(str(d.get("result") or d.get("errors") or d.get("subtype")))
    d["result"] = str(d.get("result") or "").strip()
    if d.get("stop_reason") == "refusal":
        raise Refused(d["result"][:120])
    return d


def _claude(r: Route, prompt: str, system: str, schema: dict | None, images: list[bytes], timeout: float, tools: bool):
    web = "WebSearch,WebFetch" if tools else ""
    own = {"mcpServers": {name: {"type": "http", "url": url} for name, url in SERVERS.items()}}
    cmd = _claude_cmd(
        r, system,
        *(["--mcp-config", json.dumps(own), "--allowedTools", ",".join((web, *(f"mcp__{name}" for name in SERVERS))),
           "--disallowedTools", NOT_HIS] if tools else []),
        *(["--json-schema", json.dumps(schema)] if schema else []), tools=web)
    with tempfile.TemporaryDirectory(prefix="ask-") as d:
        out = _command(cmd, _claude_line(prompt, images), timeout, NOT_THE_KEY, d)
    for text in reversed(out.splitlines()):
        if d := _claude_end(text):
            return d.get("structured_output") if schema else d["result"]
    raise RuntimeError("it stopped without a result")


class Open:
    """A `claude` that stays open: it knows what it was asked before, and no question waits for the program to start. A number
    came after 0.7 s instead of 1.1 (on a Mac, 2026-12-24). As long as it is there it takes 160 MB of memory."""

    def __init__(self, r: Route, system: str) -> None:
        self.route, self.system = r, system
        self.asked = 0
        self.p: asyncio.subprocess.Process | None = None
        self.dir = tempfile.TemporaryDirectory(prefix="ask-")

    async def start(self) -> None:
        self.p = await asyncio.create_subprocess_exec(
            *_claude_cmd(self.route, self.system), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=self.dir.name, env={k: v for k, v in os.environ.items() if k not in NOT_THE_KEY}, limit=2**20)

    async def ask(self, text: str, timeout: float) -> str:
        """One question at a time. After an error nothing more can be had from it: close it."""
        self.asked += 1
        self.p.stdin.write(_claude_line(text).encode())
        async with asyncio.timeout(timeout):
            async for line in self.p.stdout:
                if d := _claude_end(line):
                    return d["result"]
        raise RuntimeError("it stopped without a result")

    def close(self) -> None:
        if self.p and self.p.returncode is None:
            self.p.terminate()
        self.dir.cleanup()


def _codex(r: Route, prompt: str, system: str, schema: dict | None, images: list[bytes], timeout: float, tools: bool):
    with tempfile.TemporaryDirectory(prefix="ask-") as d:
        out = Path(d, "answer.txt")
        cmd = [binary("codex"), "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
               "--ignore-rules", "--sandbox", "read-only", "--color", "never", "--model", r.model,
               "--config", "features.multi_agent=false",  # not every version has an option for it
               "--config", f'model_reasoning_effort="{r.effort or "low"}"',
               "--config", f'web_search="{"live" if tools else "disabled"}"',
               "--output-last-message", str(out)]
        if schema:
            Path(d, "schema.json").write_text(json.dumps(schema))
            cmd += ["--output-schema", str(Path(d, "schema.json"))]
        for i, image in enumerate(images):
            Path(d, f"{i}.jpg").write_bytes(image)
            cmd += ["--image", str(Path(d, f"{i}.jpg"))]
        said = _command([*cmd, "-"], f"{system}\n\n{prompt}", timeout, ("OPENAI_API_KEY", "CODEX_API_KEY"), d,
                        CODEX_HOME=str(codex_home()))
        text = out.read_text().strip() if out.exists() else ""
    if not text:
        raise RuntimeError(said.strip()[-300:] or "it stopped without an answer")
    return json.loads(text) if schema else text


def _gemini(r: Route, prompt: str, system: str, schema: dict | None, images: list[bytes], timeout: float, tools: bool):
    from google import genai
    from google.genai import types

    client = genai.Client(http_options=types.HttpOptions(timeout=int(timeout * 1000)))
    config = types.GenerateContentConfig(
        system_instruction=system,
        **({"response_mime_type": "application/json", "response_json_schema": schema} if schema else {}),
        **({"tools": [types.Tool(google_search=types.GoogleSearch())]} if tools else {}),
        **({"thinking_config": types.ThinkingConfig(thinking_level=r.effort)} if r.effort else {}))
    got = client.models.generate_content(
        model=r.model, config=config,
        contents=[*(types.Part.from_bytes(data=i, mime_type=_mime(i)) for i in images), prompt])
    if not got.text:
        raise Refused(str(got.candidates and got.candidates[0].finish_reason or got.prompt_feedback))
    return json.loads(got.text) if schema else got.text.strip()


def _anthropic(r: Route, prompt: str, system: str, schema: dict | None, images: list[bytes], timeout: float, tools: bool):
    import anthropic  # the last way out: it answers from what it knows

    got = anthropic.Anthropic(timeout=timeout, max_retries=1).beta.messages.create(
        model=r.model, max_tokens=16_000, system=system,
        **({} if "haiku" in r.model else {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}),
        output_config={"effort": r.effort or "low",
                       **({"format": {"type": "json_schema", "schema": schema}} if schema else {})},
        messages=[{"role": "user", "content": [
            *({"type": "image", "source": {"type": "base64", "media_type": _mime(i),
                                           "data": base64.b64encode(i).decode()}} for i in images),
            {"type": "text", "text": prompt}]}])
    if got.stop_reason == "refusal":
        raise Refused("safety")
    if got.stop_reason not in ("end_turn", "stop_sequence"):
        raise RuntimeError(f"stopped early: {got.stop_reason}")
    text = "".join(b.text for b in got.content if b.type == "text").strip()
    return json.loads(text) if schema else text


RUNNERS: dict[str, Callable] = {"claude": _claude, "codex": _codex, "gemini": _gemini, "anthropic": _anthropic}


# ---- tony models ----------------------------------------------------------------------------------------------------

def status() -> list[dict]:
    """Every job with its routes and what each of them lacks."""
    return [{"job": job, "routes": [{"route": str(r), "missing": missing(r.via), "resting": health.resting(r),
                                     "seconds": health.took.get(r)} for r in routes(job)]} for job in JOBS]
