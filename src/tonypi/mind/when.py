"""Time in words: find "last Tuesday" or "two weeks ago" in a sentence, and say how long ago something was."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Iterator
from contextlib import suppress
from datetime import datetime, timedelta

_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "couple of": 2, "couple": 2, "three": 3, "few": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "several": 4}
_ONES = ("", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
         "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_WORDS = (*_ONES, *(f"{t}-{one}".strip("-") for t in _TENS for one in _ONES[:10]))  # _WORDS[45] is "forty-five"
_DIGITS = {w: str(n) for n, w in enumerate(_WORDS) if w}
_UNIT = {"minute": 60, "min": 60, "hour": 3600, "day": 86400, "week": 7 * 86400, "month": 30 * 86400,
         "year": 365 * 86400}
EVERY = ("day", "weekday", "week")  # how often a reminder may come again, or after a length: "2 hours"
_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december")
# "Do I have anything on Tuesday?" is about the next one, "what happened on Tuesday?" about the last
_AHEAD = re.compile(r"\b(do i have|have i got|am i|will|going to|plans?|appointments?|schedule|calendar|due|remind(ers?)?)\b",
                    re.I)
_BEHIND = re.compile(r"\b(did|was|were|had|happened|said|told)\b", re.I)
_EACH = re.compile(r"\b(do|does|usually|always|every|each|often|normally|mostly|habits?|routine)\b", re.I)
_LISTED = re.compile(r"[\s,;/-]*(?:and|or|to|till|until|through)?\s*", re.I)  # between two times that are meant together
_SINCE = re.compile(r"^since\b|\bsince\s*$", re.I)
_LONG = re.compile(r"(?:(\d+(?:\.\d+)?) ?|\b(half )?an? )(s|m|h|d|w)(?:ec(?:ond)?|in(?:ute)?|(?:ou)?r|ay|eek)?s?(?![a-z])",
                   re.I)
_WHICH = re.compile(rf"\b(?:(next) |this |on )?(today|tonight|tomorrow|{'|'.join(_DAYS)})\b,?", re.I)
_CLOCK = re.compile(r"(?:at )?([01]?\d|2[0-3])(?:[:.]([0-5]\d))?(?: ?([ap])\.?m\.?)?", re.I)
_HOURS = {w for n in _WORDS for w in n.split("-") if w} | {"half", "quarter", "noon", "midnight"}
_TELLS = _HOURS | {*"a afternoon already am an and at clock evening exactly in is it just m minute minutes morning night now o "
                   "of oh p past pm s sharp the to".split()}  # "it's a quarter past seven in the morning" has no other words
_MORE = re.compile(r"\b(?:more|another|longer|extra|later)\b ?", re.I)
_LESS = re.compile(r"\b(?:less|fewer|shorter|sooner|earlier)\b ?", re.I)
_CLAUSE = re.compile(r"[.,;:!?]+(?:\s|$)")
_ALL = re.compile(r"\b(?:in all|in total|altogether|make (?:it|that|them))\b", re.I)
_PART = {"morning": (5, 12), "afternoon": (12, 18), "evening": (17, 24), "night": (18, 32)}  # hours; 32 = 8 am next day
_DATED = _HOURS | {w + s for w in (*_UNIT, *_DAYS, *_PART, "second", "today", "tonight", "tomorrow") for s in ("", "s")}
_N = r"(\d{1,3}|" + "|".join(sorted(_NUM, key=len, reverse=True)) + r")"
_U = r"(minute|min|hour|day|week|month|year)s?"
_D = r"(" + "|".join(_DAYS) + r")"
_M = r"(" + "|".join(_MONTHS) + r"|" + "|".join(m[:3] for m in _MONTHS if m != "may") + r")"
_TH = r"(\d{1,2})(?:st|nd|rd|th)?"
_LAST = re.compile(rf"\b(?:last|latest|newest)\b(?: {_N}\b)?+(?! (?:{_U}|{_D}|{'|'.join(_PART)}|time|summer|winter)\b)", re.I)
_ON = re.compile(rf"\b(?:on )?(?:the )?(?:{_TH}(?: of)? {_M}|{_M}\.? {_TH})\b(?:,? (20\d\d))?,?", re.I)  # "26 December"


def _n(s: str) -> int:
    return int(s) if s.isdigit() else _NUM[re.sub(r"\s+", " ", s.lower())]


def last_ones(words: str) -> int:
    """How many "the last two pictures" are. 0: it is not about the last ones, but about last night or the last two hours."""
    found = _LAST.search(words)
    return (_n(found[1]) if found[1] else 1) if found else 0


def _month(s: str) -> int:
    return next(i for i, m in enumerate(_MONTHS, 1) if m.startswith(s.lower()[:3]))


def _day(d: datetime) -> datetime:
    return d.replace(hour=0, minute=0, second=0, microsecond=0)


def _span(day: datetime, days: float = 1, part: str | None = None) -> tuple[datetime, datetime]:
    if part:
        a, b = _PART[part.strip().lower()]
        return day + timedelta(hours=a), day + timedelta(hours=b)
    return day, day + timedelta(days=days)


def _year_for(month: int, day: int, now: datetime) -> int:
    """The latest year in which that date is not in the future."""
    return now.year if (month, day) <= (now.month, now.day) else now.year - 1


def _date(year: int, month: int, day: int) -> datetime | None:
    try:
        return datetime(year, month, day)
    except ValueError:
        return None


def _rules():
    """(pattern, function(match, now) -> (start, end) or None), the first match wins."""
    part = r"(?: (morning|afternoon|evening|night))?"

    def iso(m, now):
        d = _date(int(m[1]), int(m[2]), int(m[3]))
        return d and _span(d)

    def past_n(m, now):
        return now - timedelta(seconds=_n(m[1] or "one") * _UNIT[m[2].lower()]), now

    def ago(m, now):
        n, u = _n(m[1]), _UNIT[m[2].lower()]
        if u == 86400:
            return _span(_day(now) - timedelta(days=n))
        half = max(u / 2, 0.25 * n * u)  # "two hours ago" is not a time on a clock
        mid = now - timedelta(seconds=n * u)
        return mid - timedelta(seconds=half), mid + timedelta(seconds=half)

    def yesterday(m, now):
        back = 2 if m[1] else 1
        return _span(_day(now) - timedelta(days=back), 1, m[2])

    def last_night(m, now):
        return _span(_day(now) - timedelta(days=1), 1, "night")

    def today(m, now):
        return _span(_day(now), 1, m[1] if m[1] else None)

    def tonight(m, now):
        return _span(_day(now) - timedelta(days=now.hour < 5), 1, "night")

    def tomorrow(m, now):
        return _span(_day(now) + timedelta(days=1), 1, m[1])

    def period(m, now):
        which, unit = m[1].lower(), m[2].lower()
        d = _day(now)
        if unit == "week":
            start = d - timedelta(days=d.weekday())
            step = timedelta(days=7)
            if which == "last":
                return start - step, start
            return (start + step, start + 2 * step) if which == "next" else (start, start + step)
        if unit == "weekend":
            sat = d - timedelta(days=(d.weekday() - 5) % 7)
            if which == "next" or (which == "this" and d.weekday() < 5):
                sat += timedelta(days=7)
            elif which == "last" and d.weekday() >= 5:
                sat -= timedelta(days=7)
            return sat, sat + timedelta(days=2)
        if unit == "month":
            first = d.replace(day=1)
            before = (first - timedelta(days=1)).replace(day=1)
            after = (first + timedelta(days=32)).replace(day=1)
            if which == "last":
                return before, first
            return (after, (after + timedelta(days=32)).replace(day=1)) if which == "next" else (first, after)
        y = now.year + {"last": -1, "this": 0, "next": 1}[which]
        return datetime(y, 1, 1), datetime(y + 1, 1, 1)

    def weekday(m, now):
        which, day = (m[1] or "").strip().lower(), _DAYS.index(m[2].lower())
        d = _day(now)
        ahead = _AHEAD.search(m.string) and not _BEHIND.search(m.string)
        if which in ("next", "this", "this coming") or not which and ahead:
            return _span(d + timedelta(days=(day - d.weekday()) % 7 or 7), 1, m[3])
        return _span(d - timedelta(days=(d.weekday() - day) % 7 or 7), 1, m[3])

    def month_day(m, now):
        month, day = (_month(m[1]), int(m[2]))
        d = _date(int(m[3]) if m[3] else _year_for(month, day, now), month, day)
        return d and _span(d)

    def day_month(m, now):
        month, day = (_month(m[2]), int(m[1]))
        d = _date(int(m[3]) if m[3] else _year_for(month, day, now), month, day)
        return d and _span(d)

    def month(m, now):
        k = _month(m[1])
        y = int(m[2]) if m[2] else (now.year if k <= now.month else now.year - 1)
        return datetime(y, k, 1), datetime(y + k // 12, k % 12 + 1, 1)

    def year(m, now):
        return datetime(int(m[1]), 1, 1), datetime(int(m[1]) + 1, 1, 1)

    def lately(m, now):
        return now - timedelta(days=7), now

    def just_now(m, now):
        return now - timedelta(minutes=15), now

    return [(re.compile(p, re.I), f) for p, f in (
        (r"\b(\d{4})-(\d\d)-(\d\d)\b", iso),
        (rf"\b(?:in|over|during|within|for)?\s*the (?:last|past) (?:{_N} )?{_U}\b", past_n),
        (rf"\b(?:about |around )?{_N} {_U} (?:ago|back|earlier)\b", ago),
        (rf"\b(the day before )?yesterday{part}\b", yesterday),
        (r"\b(?:last night|overnight|(?:during|in|through|all) (?:the )?night|(?:your|the|my) night)\b", last_night),
        (r"\b(?:earlier )?(?:today|this (morning|afternoon|evening))\b", today),
        (r"\btonight\b", tonight),
        (rf"\btomorrow{part}\b", tomorrow),
        (r"\b(last|this|next) (week|weekend|month|year)\b", period),
        (rf"\b(?:on )?(last |this past |next |this coming |this )?{_D}{part}\b", weekday),
        (rf"\b(?:on )?{_M}\.? (\d{{1,2}})(?:st|nd|rd|th)?(?:,? (\d{{4}}))?\b", month_day),
        (rf"\b(?:on )?(?:the )?(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? {_M}(?:,? (\d{{4}}))?\b", day_month),
        (rf"\b(?:in|last|during|since|this) {_M}(?: (\d{{4}}))?\b", month),
        (r"\bin (20\d\d)\b", year),
        (r"\b(?:recent|recently|lately|these days)\b", lately),
        (r"\b(?:just now|a moment ago|a minute ago)\b", just_now),
    )]


def _part_alone(m, now):
    """"Did anybody come in the morning?" is about the last morning that is at least half over, "What do I drink in the
    morning?" about any of them."""
    if (_EACH.search(m.string) or m[0].lower().startswith("at ")) and not _BEHIND.search(m.string):
        return None
    start, end = _span(_day(now), 1, m[1])
    back = timedelta(days=now < start + (end - start) / 2)
    return start - back, end - back


_RULES = _rules()
_LOOSE = (re.compile(r"\b(?<!good )(?:in the |the |at )?(morning|afternoon|evening|night)\b", re.I), _part_alone)


def window(text: str, now: float | None = None, loosely: bool = False) -> tuple[tuple[float, float] | None, str]:
    """((start, end), the text without the time phrase), or (None, text) when it names no time. Times that are listed
    together ("last night, yesterday evening") or that run into one another are taken together. loosely: "morning" alone
    is a time too."""
    at, found = datetime.fromtimestamp(time.time() if now is None else now), []
    for rx, fn in (*_RULES, *([_LOOSE] if loosely else [])):
        for m in rx.finditer(text):
            if all(m.end() <= a or b <= m.start() for a, b, _ in found) and (got := fn(m, at)):
                since = _SINCE.search(text[:m.start()]) or _SINCE.search(m[0])
                found.append((*m.span(), (got[0], max(at, got[1])) if since else got))
    if not found:
        return None, text
    a, b, (start, end) = found.pop(0)  # the first rule that fits has the say
    taken = [(a, b)]
    for a, b, (from_, to) in sorted(found, key=lambda f: abs(f[0] - taken[0][0])):
        within = from_ <= start and end <= to or start <= from_ and to <= end
        if (any(_LISTED.fullmatch(text[min(b, y):max(a, x)]) for x, y in taken)
                or from_ < end and start < to and not within):
            taken.append((a, b))
            start, end = min(start, from_), max(end, to)
    for a, b in sorted(taken, reverse=True):
        text = f"{text[:a]} {text[b:]}"
    return (start.timestamp(), end.timestamp()), text.strip()


def length(text: str) -> float | None:
    """A length of time, in seconds: "10 minutes", "1h30m", "two hours", "an hour and a half", "five more minutes"."""
    text = re.sub(r"\banother (?=sec|min|hour|day|week)", "a ", text.lower())
    text = re.sub(r"[a-z]+(-[a-z]+)?", lambda m: _DIGITS.get(m[0], m[0]), _MORE.sub("", text))
    text = re.sub(r"\bhours? and a half\b", "hour 30 minutes", re.sub(r"(\d) and a half\b", r"\1.5", text))
    parts = _LONG.findall(text)
    if not parts or re.sub(r"\b(?:in(?: all| total)?|altogether|and|from now)\b|[\s,]", "", _LONG.sub("", text)):
        return None
    return sum((float(n) if n else 0.5 if half else 1) * {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}[u]
               for n, half, u in parts)


def _runs(clause: str) -> Iterator[str]:
    """Its words, one after the other, and all runs of them: the longest first."""
    said = clause.split()
    return (" ".join(said[i:i + n]) for n in range(len(said), 1, -1) for i in range(len(said) - n + 1))


def more(text: str) -> float | None:
    """The seconds that are to come on top, when a sentence says one such length: 120 in "Give them two more minutes.", and
    -600 in "ten minutes earlier"."""
    found = set()
    for clause in _CLAUSE.split(text):
        if part := next((p for p in _runs(clause) if (_MORE.search(p) or _LESS.search(p)) and length(_LESS.sub("", p))), ""):
            found.add(length(_LESS.sub("", part)) * (-1 if _LESS.search(part) else 1))
    return found.pop() if len(found) == 1 else None


def whole(text: str) -> float | None:
    """The seconds that a sentence says are to be all of it: 240 in "Make it four minutes in all."."""
    found = {s for clause in _CLAUSE.split(text)
             if _ALL.search(clause) and (s := next(filter(None, map(length, _runs(clause))), None))}
    return found.pop() if len(found) == 1 and not more(text) else None


def moment(text: str, now: float) -> float | None:
    """A time to come, as a model writes it down: "18:30" (the next time a clock shows that), "tomorrow 08:00", "Monday
    8 am", "2026-12-31T18:00", or how long it is until then: "10 minutes". Which day that is the model need not work out."""
    text, at = text.strip(), datetime.fromtimestamp(now)
    with suppress(ValueError):
        d = datetime.fromisoformat(text).replace(tzinfo=None)  # some add a Z to the local time
        return (d if ":" in text else d.replace(hour=9)).timestamp()  # a day alone does not mean midnight
    if s := length(text):
        return now + s
    text, on = _ON.sub("", re.sub(r"\bnoon\b", "12:00", text, flags=re.I), count=1), _ON.search(text)
    day, clock = _WHICH.search(text), _CLOCK.fullmatch(_WHICH.sub("", text, count=1).strip())
    if not clock or not clock[2] and not clock[3]:  # "at 8": in the morning?
        return None
    hour = int(clock[1]) % 12 + 12 * (clock[3] in "pP") if clock[3] else int(clock[1])
    d, which = at.replace(hour=hour, minute=int(clock[2] or 0), second=0, microsecond=0), day[2].lower() if day else ""
    if on:
        with suppress(ValueError):
            d = d.replace(int(on[5] or at.year), _month(on[2] or on[3]), int(on[1] or on[4]))
            return (d if d > at or on[5] else d.replace(at.year + 1)).timestamp()
        return None  # 31 November
    if which in _DAYS:
        d += timedelta(days=(_DAYS.index(which) - d.weekday()) % 7)
        d += timedelta(days=7 * (d <= at or bool(day[1]) and d.date() == at.date()))
    elif which == "tomorrow":
        d += timedelta(days=not at.hour < 5 <= hour)  # said at one in the night: when it gets light
    elif which != "today":
        d += timedelta(days=d <= at)
    return d.timestamp()


def this_morning(due: float, said: str, now: float) -> float | None:
    """The same time today, when somebody has said "tomorrow" after midnight, and not which day of the week. "Tomorrow you
    can wake me at eight instead" was a day late: the model had worked out the weekday by itself (2026-12-25)."""
    d, at = datetime.fromtimestamp(due), datetime.fromtimestamp(now)
    if (at.hour < 5 <= d.hour and d.date() == at.date() + timedelta(days=1)
            and re.search(r"\b(?<!after )tomorrow\b", said, re.I) and f"{d:%A}".lower() not in said.lower()):
        return (d - timedelta(days=1)).timestamp()
    return None


def that_day(day: str, t: float, now: float) -> float | None:
    """The same time of the clock on that day: "tomorrow", "Friday", "2026-12-31"."""
    name = _WHICH.search(day)
    return moment(f"{name[0] if name else day} {datetime.fromtimestamp(t):%H:%M}", now)


def is_timer(due: float) -> bool:
    """Was this time given as a length, "in ten minutes"? One that the clock shows has no odd seconds."""
    return due % 60 != 0


def moved(text: str, since: float, due: float, now: float) -> float | None:
    """The new time of a reminder, noted at `since`, when somebody gives it as a length. "Five more minutes" come on top of
    it, and once it has rung they begin now. "Make it five minutes" is the whole length of a timer, however long that has been
    running."""
    if on_top := more(text):
        return max(due, now) + on_top
    if (s := length(text)) is None:
        return None
    return since + s if is_timer(due) and since + s > now else now + s


def often(every: str) -> str:
    """How often something comes again, put in one way: "day", "weekday", "week", "hour", "2 hours". "" if that is no answer."""
    every = every.lower().strip().removeprefix("every ")
    if (one := every.removesuffix("s")) in EVERY:
        return one
    s = length(every) or length(f"1 {every}") or 0
    for unit in ("week", "day", "hour", "minute"):
        if s and not s % _UNIT[unit]:
            return unit if s == _UNIT[unit] else f"{s / _UNIT[unit]:.0f} {unit}s"
    return ""


def step(every: str) -> float:
    """The seconds from one time to the next; 0 when it does not come again."""
    every = often(every)
    return 86400 if every == "weekday" else length(every) or length(f"1 {every}") or 0


def again(due: float, every: str, now: float) -> float | None:
    """When something that comes round is due next: at the same time of the clock, or after so many minutes or hours."""
    if not (s := step(every)):
        return None
    if s % 86400:
        return due + max(0, math.floor((now - due) / s) + 1) * s
    d = datetime.fromtimestamp(due)
    while d.timestamp() <= now or often(every) == "weekday" and d.weekday() > 4:
        d += timedelta(seconds=s)
    return d.timestamp()


def comes_on(day: float, due: float, every: str) -> bool:
    """Does something that is due then, and comes round, come on the day of this time?"""
    begins = datetime.fromtimestamp(day).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    return date((again(due, every, begins - 1) if every else None) or due) == date(day)


def date(t: float) -> str:
    return f"{datetime.fromtimestamp(t):%Y-%m-%d}"


def stamp(t: float, now: float | None = None) -> str:
    """A date that stays true: "14:05" today, "Mon 21 Dec 14:05" this year, "3 Oct 2025" before that."""
    a, b = datetime.fromtimestamp(t), datetime.fromtimestamp(time.time() if now is None else now)
    if a.date() == b.date():
        return a.strftime("%H:%M")
    if abs((b - a).days) < 300:
        return f"{a:%a} {a.day} {a:%b} {a:%H:%M}"
    return f"{a.day} {a:%b %Y}"


def day(t: float, now: float | None = None) -> str:
    """The date alone: "21 Dec", with the year when it was long ago."""
    a, b = datetime.fromtimestamp(t), datetime.fromtimestamp(time.time() if now is None else now)
    return f"{a.day} {a:%b}" + ("" if abs((b - a).days) < 300 else f" {a.year}")


def ago(t: float, now: float | None = None) -> str:
    """"5 minutes ago", "yesterday", "3 weeks ago"; "in 2 hours" for the future."""
    now = time.time() if now is None else now
    s = now - t
    if abs(s) < 60:
        return "just now"
    days = (_day(datetime.fromtimestamp(now)) - _day(datetime.fromtimestamp(t))).days
    if abs(days) == 1 and abs(s) > 6 * 3600:
        return "yesterday" if days > 0 else "tomorrow"
    n = abs(s)
    for name, unit, upto in (("minute", 60, 3600), ("hour", 3600, 86400), ("day", 86400, 14 * 86400),
                             ("week", 7 * 86400, 60 * 86400), ("month", 30.4 * 86400, 730 * 86400),
                             ("year", 365.25 * 86400, float("inf"))):
        if n < upto:
            k = abs(days) if name == "day" else max(1, round(n / unit))
            text = f"{k} {name}{'s' if k != 1 else ''}"
            return f"{text} ago" if s > 0 else f"in {text}"
    return ""


def left(t: float, now: float) -> str:
    """How long it still is until then, less than two hours: "5 minutes and 50 seconds". Of rounder words, "almost six minutes",
    his model took something off once more, 13 of 39 times, and of these 3 of 42 times (2026-12-25)."""
    s = max(t - now, 5)
    s = 5 * round(s / 5) if s < 60 else 10 * round(s / 10) if s < 1200 else 60 * round(s / 60)
    return " and ".join(f"{n} {unit}{'s' * (n != 1)}" for n, unit in zip(divmod(s, 60), ("minute", "second")) if n)


def spoken(t: float, now: float) -> str:
    """A time to come as he says it: "in 3 minutes", "in 90 minutes, at ten at night", "tomorrow at half past six in the
    morning"."""
    s = t - now
    if s < 1:
        return ago(t, now)
    return clock(t, now) if s >= 6000 else f"in {left(t, now)}" + (f", {clock(t, now)}" if s >= 3600 else "")


def number(n: int) -> str:
    """Up to 99, in words."""
    return _WORDS[n]


def clock(t: float, now: float) -> str:
    """The same by the clock alone: "at ten at night", "at nine forty-two in the evening". A model that has to make words of
    22:00 said "half past ten", and of 20:53 "three minutes past eight"; of "eighteen minutes to ten" it made "ten to ten", and
    of "five to nine" "a quarter to nine", 2 of 34 times."""
    d, at = datetime.fromtimestamp(t), datetime.fromtimestamp(now)  # 23:18:50 is eleven eighteen, as on every clock
    h, m, days = d.hour, d.minute, (_day(d) - _day(at)).days
    n, hour, near = min(m, 60 - m), _WORDS[h % 12 or 12], _WORDS[(h + (m > 30)) % 12 or 12]
    part = "at night" if h < 1 or h > 21 else "in the morning" if h < 12 else "in the afternoon" if h < 18 else "in the evening"
    if not m:
        words = {0: "midnight", 12: "noon"}.get(h, f"{hour} {part}")
    elif m % 5 or m > 30 and m != 45:
        words = f"{hour} {'oh ' * (m < 10)}{_WORDS[m]} {part}"
    else:
        words = f"{ {15: 'a quarter', 30: 'half'}.get(n) or _WORDS[n]} {'past' if m <= 30 else 'to'} {near} {part}"
    if not days or t - now < 12 * 3600 and h < 5:  # after midnight "tomorrow at noon" is today, and he says so
        return f"{'today ' * (at.hour < 5 <= h)}at {words}"
    date = f"{d:%A} {d.day} {d:%B}" + (f" {d.year}" if days > 300 else "")
    return f"{'tomorrow' if days == 1 else f'on {d:%A}' if days < 7 else f'on {date}'} at {words}"


def with_time(say: str, t: float) -> str:
    """What he says to wake somebody begins with what time it is then. Left to the model it was the time of the alarm before,
    when they had asked for ten more minutes (3 of 3)."""
    rest = ""
    for part in re.findall(r"[^.,;:!?]+[.,;:!?]*\s*", re.sub(r"\b([ap])\.m\b", r"\1m", say)):
        words = set(re.findall(r"[a-z]+", part.lower()))
        if not words <= _TELLS or not (words & _HOURS or re.search(r"\d", part)):
            rest += part
    return f"It is {clock(t, t).removeprefix('at ')}. {rest[:1].upper() + rest[1:].strip() or 'Time to get up.'}"


def timeless(text: str) -> str:
    """Of these sentences the ones that hold at any other time, too: "Call the bank.", but not "It is noon." or "Your ten
    minutes are over."."""
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+", text.strip())
                    if not (re.search(r"\d", s) or _DATED & set(re.findall(r"[a-z]+", s.lower()))))


def calendar(now: float | None = None) -> str:
    """The days to come with their dates: small models get them wrong when they have to count."""
    at = datetime.fromtimestamp(time.time() if now is None else now)
    days = [at + timedelta(days=n) for n in range(1, 8)]
    return "The days to come: " + ", ".join(f"{d:%A} {d.day}" + (f" {d:%B}" if d.day == 1 or d is days[-1] else "")
                                            for d in days) + "."
