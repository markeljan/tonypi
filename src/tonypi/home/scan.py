"""What is on the home network: everything that announces itself over mDNS (HomeKit, Matter, Google Cast, AirPlay, Hue,
Shelly, ESPHome, printers ...) or SSDP (TVs, speakers, routers). Devices that only talk to their maker's cloud, like
Blink cameras, stay silent here; Homebridge finds those through their plugin."""

from __future__ import annotations

import asyncio
import re
import socket
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

NAME = ("fn", "friendly_name", "name")  # where the announcements of the common brands say it
MODEL = ("md", "model", "modelid", "am", "app", "ty", "platform")
MAKER = ("manufacturer", "mf", "vendor", "usb_MFG", "integrator")


@dataclass
class Found:
    address: str
    name: str = ""
    maker: str = ""
    model: str = ""
    speaks: list[str] = field(default_factory=list)
    label = ""  # what an announcement is called, often only a number: its name if it says no other. Only for scan()


def scan(seconds: float = 6.0) -> list[Found]:
    with ThreadPoolExecutor(2) as pool:
        said = [f for part in pool.map(lambda look: look(seconds), (_mdns, _ssdp)) for f in part]
    here, devices = _own_addresses(), {}
    for f in said:
        d = devices.setdefault(f.address, Found(f.address))
        d.name, d.maker, d.model = d.name or f.name, d.maker or f.maker, d.model or f.model
        d.label = d.label or f.label
        d.speaks += [s for s in f.speaks if s not in d.speaks]
    for d in devices.values():
        d.name = d.name or d.label
    for a in here & devices.keys():
        devices[a].name = "this robot"
    return sorted(devices.values(), key=lambda d: tuple(int(x) for x in d.address.split(".")))


def _own_addresses() -> set[str]:
    from .hap import local_address

    try:
        return {"127.0.0.1", local_address("192.0.2.1")}  # the address used towards the network; nothing is sent
    except OSError:
        return {"127.0.0.1"}


# ---- mDNS -----------------------------------------------------------------------------------------------------------

def _mdns(seconds: float) -> list[Found]:
    return asyncio.run(_ask_mdns(seconds))


async def _ask_mdns(seconds: float) -> list[Found]:
    from zeroconf import IPVersion
    from zeroconf.asyncio import AsyncServiceBrowser, AsyncServiceInfo, AsyncZeroconf, AsyncZeroconfServiceTypes

    async with AsyncZeroconf(ip_version=IPVersion.V4Only) as zc:
        types = await AsyncZeroconfServiceTypes.async_find(aiozc=zc, timeout=seconds / 2)
        names: set[tuple[str, str]] = set()
        if types:
            AsyncServiceBrowser(zc.zeroconf, sorted(types),
                                handlers=[lambda zeroconf, service_type, name, state_change:
                                          names.add((service_type, name))])
        await asyncio.sleep(seconds / 2)

        async def ask(kind: str, name: str) -> Found | None:
            info = AsyncServiceInfo(kind, name)
            if not await info.async_request(zc.zeroconf, 2000) or not info.parsed_addresses(IPVersion.V4Only):
                return None
            return _described(kind, name, info.parsed_addresses(IPVersion.V4Only)[0], info.decoded_properties)

        return [f for f in await asyncio.gather(*(ask(*n) for n in names)) if f]


def _described(kind: str, name: str, address: str, says: dict[str, str | None]) -> Found:
    def first(keys: tuple[str, ...]) -> str:
        return next((v for k in keys if (v := says.get(k))), "")

    short = kind.split(".")[0].lstrip("_")
    if short == "hap":
        short += " (HomeKit, not paired yet)" if _bit(says.get("sf")) else " (HomeKit, paired)"
    elif short == "matterc":
        short = "matter (waiting to be set up)"
    found = Found(address, first(NAME), first(MAKER), first(MODEL), [short])
    found.label = name.removesuffix("." + kind).split("@")[-1]
    return found


def _bit(value: str | None) -> bool:
    return bool(value and value.isdigit() and int(value) & 1)


# ---- SSDP -----------------------------------------------------------------------------------------------------------

ASK = ("M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\nMAN: \"ssdp:discover\"\r\nMX: 2\r\nST: ssdp:all\r\n\r\n")


def _ssdp(seconds: float) -> list[Found]:
    pages: dict[str, set[str]] = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.sendto(ASK.encode(), ("239.255.255.250", 1900))
            deadline = time.monotonic() + seconds
            while (left := deadline - time.monotonic()) > 0:
                s.settimeout(left)
                data, (address, _) = s.recvfrom(8192)
                m = re.search(rb"^location:\s*(http://\S+)", data, re.I | re.M)
                pages.setdefault(address, set())
                if m and urllib.parse.urlsplit(m[1].decode("latin1")).hostname == address:
                    pages[address].add(m[1].decode("latin1"))
        except OSError:  # nothing more to hear, or no network
            pass
    asks = [(a, p) for a, ps in pages.items() for p in sorted(ps)[:3]]
    with ThreadPoolExecutor(8) as pool:
        return [f for f in pool.map(lambda x: _read_page(*x), asks) if f]


def _read_page(address: str, page: str) -> Found | None:
    """The device's own description. Only four words of it are used, so it is searched, not parsed."""
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(page, timeout=2) as r:
            text = r.read(65_536).decode("utf-8", "replace")
    except (OSError, ValueError):
        return None

    def tag(name: str) -> str:
        m = re.search(rf"<{name}>\s*([^<]{{1,120}}?)\s*</{name}>", text)
        return m[1] if m else ""

    kind = tag("deviceType").split(":")[-2:-1]
    return Found(address, tag("friendlyName"), tag("manufacturer"), tag("modelName"), [f"ssdp {kind[0]}" if kind else
                                                                                      "ssdp"])
