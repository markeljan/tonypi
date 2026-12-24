#!/usr/bin/env python3
"""Numbers from the log of his voice and from his memory: how soon he answers in real life, whether he hears himself, what
stopped him and how loud people are. It prints no word of what was said, and only looks.

    .venv/bin/python tools/voice_numbers.py                       the last 24 hours
    .venv/bin/python tools/voice_numbers.py "2026-12-23 17:16"    since then
"""

from __future__ import annotations

import ast
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterable

from tonypi.mind.memory import memory
from tonypi.voice.live import part_of
from tonypi.voice.talk import TOOLS

LINE = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3}) [A-Z]+ [\w.]+: (.*)")
HIS_S = 30.0  # what he hears of himself he has said since then
CUT_IN_S = 2.0  # who talks over him so soon after his first sound had not finished


def spread(numbers: list[float], digits: int = 0) -> str:
    if not numbers:
        return "none"
    tenth = sorted(numbers)[int(0.9 * len(numbers))]
    return (f"{len(numbers)}: median {statistics.median(numbers):.{digits}f}, the highest tenth from {tenth:.{digits}f}, "
            f"highest {max(numbers):.{digits}f}")


def read(text: str):
    """What he logged as Python writes it; None if there is no telling."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def his_own(text: str, t: float, said: list[tuple[float, str]]) -> bool:
    return any(part_of(text, line) for at, line in said if -HIS_S < at - t < 3)


def numbers(lines: Iterable[str], said: list[tuple[float, str]]) -> list[str]:
    """What his voice logged, and what he said himself (when, and which words)."""
    count, tools, refused = Counter(), Counter(), Counter()
    loud: dict[str, list[float]] = {"yes": [], "maybe": [], "no": []}
    soon, shouts, known, waited, began = [], [], [], [], 0.0
    for line in lines:
        if not (m := LINE.match(line)):
            continue
        t, text = time.mktime(time.strptime(m[1], "%Y-%m-%d %H:%M:%S")) + int(m[2]) / 1000, m[3]
        if (m := re.match(r"companion: (heard|stop) (\{.*\})$", text)) and (d := read(m[2])):
            if m[1] == "heard":
                count["heard " + d["addressed"]] += 1
                loud[d["addressed"]] += [d["db"]] if d["db"] else []
                if len(d["text"].split()) > 2:
                    count["long"] += 1
                    count["long, his own"] += his_own(d["text"], t, said)
            elif db := re.search(r"\((\d+) dB\)", d["why"]):
                shouts.append(int(db[1]))
            else:
                count["stop by " + ("words" if d["why"].startswith("heard") else "hands")] += 1
        elif (m := re.match(r"somebody talked over him: (.*)", text)) and (words := read(m[1])):
            count["over"] += 1
            count["over, his own"] += (own := his_own(words, t, said))
            count["he cut in"] += t - began < CUT_IN_S and not own
        elif m := re.match(r"he answers ([\d.]+) s after", text):
            soon.append(float(m[1]))
            began = t
        elif m := re.match(r"for him: \d+ of 100, known after ([\d.]+) s", text):
            known.append(float(m[1]))
        elif m := re.match(r"he waited ([\d.]+) s to know", text):
            waited.append(float(m[1]))
        elif (m := re.match(r"(\w+)\(\{.*\): (\{.*)", text)) and m[1] in TOOLS:  # long ones are cut off in the middle
            tools[m[1]] += 1
            refused[m[1]] += m[2].startswith("{'ok': False")
        else:
            for start in ("waking the voice", "the voice broke off", "the voice dropped", "he stays silent", "no live voice",
                          "that was for somebody else", "that was for somebody else, and he falls silent",
                          "nobody has told in time", "nobody tells whom", "it was for him after all", "nothing more after"):
                count[start] += text.startswith(start)
    return [
        f"conversations: {count['waking the voice']}, broken off {count['the voice broke off']}, "
        f"dropped {count['the voice dropped']}, not to be had {count['no live voice']}",
        f"sentences he heard: {count['heard yes']} for him, {count['heard maybe']} perhaps, {count['heard no']} not",
        f"of {count['long']} with three words or more, his own: {count['long, his own']}",
        f"somebody talked over him: {count['over']}, his own words: {count['over, his own']}",
        f"he stayed silent: {count['he stays silent']}",
        f"seconds from the last word to his first sound: {spread(soon, 1)}; did not wait for more "
        f"{count['nothing more after']} times, cut in perhaps {count['he cut in']} times",
        f"seconds until it was known whom a sentence was for: {spread(known, 1)}; not in time "
        f"{count['nobody has told in time']}, nobody could tell {count['nobody tells whom']}",
        f"for somebody else: {count['that was for somebody else']}, he fell silent in the middle: "
        f"{count['that was for somebody else, and he falls silent']}, for him after all: {count['it was for him after all']}",
        f"seconds he waited to know that he was meant: {spread(waited, 1)}",
        *(f"loudness {who}, dB over the quiet: {spread(loud[key])}"
          for key, who in (("yes", "for him"), ("maybe", "perhaps for him"), ("no", "not for him"))),
        f"stopped by words: {count['stop by words']}, by hands: {count['stop by hands']}, by a loud sound: "
        f"{len(shouts)} {sorted(shouts)} dB",
        "tools: " + (", ".join(f"{name} {n}" + f" ({refused[name]} refused)" * bool(refused[name])
                               for name, n in tools.most_common()) or "none")]


def main() -> None:
    since = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - 86400))
    begin = time.mktime(time.strptime(since, "%Y-%m-%d %H:%M"))
    log = subprocess.run(["journalctl", "-u", "tonypi-voice", "-o", "cat", "--no-pager", "--since", since],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    said = [(e["t"], e["text"]) for e in memory().events(("said",), since=begin - HIS_S, n=100_000)]
    print(f"since {since}, {len(log)} lines of log", *numbers(log, said), sep="\n")


if __name__ == "__main__":
    main()
