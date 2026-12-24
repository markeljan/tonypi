"""The agent's tools for the desk camera and the home, for Tony's MCP server: register(mcp). All of them ask
tonypi-home; none of them can move Tony."""

from __future__ import annotations

import json
import time
from typing import Annotated, Literal

from pydantic import Field

from . import desk

NAMES = ("see_myself", "home_devices", "home_set", "home_camera", "home_scan", "home_setup")


def register(mcp) -> tuple[str, ...]:
    """Adds the tools to an MCPServer and returns their names."""
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.server.mcpserver.utilities.types import Audio, Image

    def ask(fn, what: str, **given):
        try:
            return fn(what, **given)
        except desk.HomeError as e:
            raise ToolError(str(e)) from e

    def save(answer: desk.Answer, kind: str) -> str:
        from .settings import DATA

        folder = DATA / "captures"
        folder.mkdir(parents=True, exist_ok=True)
        for old in sorted(folder.iterdir())[:-100]:
            old.unlink(missing_ok=True)
        path = folder / time.strftime(f"%Y%m%d-%H%M%S.{kind}")
        path.write_bytes(answer.data)
        return str(path)

    @mcp.tool()
    def see_myself(seconds: Annotated[float, Field(ge=0, le=30)] = 0, job: int = 0, where: bool = False) -> list:
        """See yourself from outside, through the camera on the desk. seconds=0: one live picture. seconds=1..30: what
        you did in that time, as one sheet of pictures in reading order. job=N: how that finished move looked, with its
        score. where=true: whether you are on your place, with your feet in the picture, and may walk (may_walk,
        why_not), which ways you may take a step (may_go), how much free floor you have each way (free_cm), and how the
        camera would have to look when it cuts you off (aim; how it stands is up to your human); ask it before and after
        you walk. It takes up to half a minute to open, and the picture stops for a second or two at times. Use it to
        check a pose, to see where you are in the room, or to judge a move; never to steer a running one."""
        if where:
            return [json.dumps(ask(desk.get, "where", max_age_s=60, timeout=165).json())]
        if job:
            found = ask(desk.get, "moves", job=job, n=1).json()
            if not found:
                raise ToolError(f"job {job} was not seen from the desk (nobody was watching, or it is not scored yet)")
            sheet = [Image(data=ask(desk.get, "sheet", job=job).data, format="jpeg")] if "sheet" in found[0] else []
            return [json.dumps(found[0]), *sheet]
        if seconds:
            a = ask(desk.get, "sheet", last=seconds, n=9)
            return [f"The desk camera's last {seconds:g} s in reading order; each picture says its second.",
                    Image(data=a.data, format="jpeg")]
        a = ask(desk.get, "picture")
        return [f"Live from the desk camera, taken {a.headers['x-age-s']} s ago.",
                Image(data=a.data, format="jpeg")]

    @mcp.tool()
    def home_devices(name: str = "") -> list[dict]:
        """The devices in the home (Homebridge): lights, plugs, sensors, locks, cameras, with their state now and what
        can be switched. name: only that one."""
        out = ask(desk.get, "devices", name=name).json()
        return [{"name": d["name"], "kinds": d["kinds"], "maker": d["maker"], "state": d["state"],
                 "controls": {k: {x: v for x, v in c.items() if x not in ("id", "type")}
                              for k, c in d["controls"].items()},
                 **({"owner_only": True} if d["guarded"] else {})} for d in out]

    @mcp.tool()
    def home_set(device: str, control: str, value: str) -> dict:
        """Switch a device in the home, e.g. ("Desk lamp", "On", "on") or ("Desk lamp", "Brightness", "40"). Names and
        limits come from home_devices. Locks, doors and alarms are refused unless the owner has allowed them."""
        return ask(desk.post, "set", device=device, control=control, value=value)

    @mcp.tool()
    def home_camera(camera: str = "", show: Literal["picture", "video", "sound", "still"] = "picture",
                    seconds: Annotated[float, Field(ge=1, le=60)] = 6) -> list:
        """See or hear through any camera in the home; without a name, the one on the desk. picture: live now. still:
        its last stored picture, at once, but it can be an hour old. video: the next seconds as a sheet of pictures,
        and the MP4's path. sound: what it hears, as audio and the WAV's path."""
        wait = seconds + 100
        if show == "video":
            a = ask(desk.get, "clip", camera=camera, last=seconds, timeout=wait)
            sheet = ask(desk.get, "sheet", camera=camera, t0=a.headers["x-from"], t1=a.headers["x-to"])
            return [f"Video with sound: {save(a, 'mp4')}", Image(data=sheet.data, format="jpeg")]
        if show == "sound":
            a = ask(desk.get, "sound", camera=camera, last=seconds, timeout=wait)
            return [f"{seconds:g} s of sound, average {a.headers['x-loudness-dbfs']} dBFS (below -55 is silence): "
                    f"{save(a, 'wav')}", Audio(data=a.data, format="wav")]
        a = ask(desk.get, show, camera=camera)
        age = a.headers.get("x-age-s")
        return [f"Taken {age} s ago." if age else "The camera's last stored picture; it can be an hour old.",
                Image(data=a.data, format="jpeg")]

    @mcp.tool()
    def home_scan(seconds: Annotated[float, Field(ge=2, le=30)] = 6) -> list[dict]:
        """Which devices are on the home network now: address, name, maker, model and what they speak. To add one to
        Homebridge, search a plugin for its maker or model with home_setup."""
        return ask(desk.get, "scan", seconds=seconds).json()

    @mcp.tool()
    def home_setup(do: Literal["search", "installed", "install", "settings", "configure", "restart"], what: str = "",
                   settings: dict | None = None) -> dict | list:
        """Add devices to Homebridge, in this order: search (what = a maker or device; prefer verified plugins), install
        (what = the plugin's name), settings (which settings it has), configure (what = plugin, settings = the ones to
        change), restart (devices are back after about 20 s). Passwords, account names and codes are the owner's to
        type in Homebridge's own page; the answer says so and gives the page. Never ask for them in a conversation."""
        if do == "restart":
            return ask(desk.post, "restart", timeout=150)
        if do == "installed":
            return ask(desk.get, "plugins").json()
        if not what:
            raise ToolError(f"{do} needs what: a plugin's name" + (" or a maker" if do == "search" else ""))
        if do == "search":
            return ask(desk.get, "plugins", search=what).json()[:8]
        if do == "settings":
            return ask(desk.get, "plugins", name=what).json()
        if do == "install":
            return ask(desk.post, "install", plugin=what, timeout=220)
        return ask(desk.post, "configure", plugin=what, settings=settings or {})

    return NAMES
