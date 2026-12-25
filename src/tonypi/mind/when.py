"""Time in words: find "last Tuesday" or "two weeks ago" in a sentence, and say how long ago something was."""

from __future__ import annotations

import re
import time
from datetime import datetime, timedelta

_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "couple of": 2, "couple": 2, "three": 3, "few": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "several": 4}
_UNIT = {"minute": 60, "min": 60, "hour": 3600, "day": 86400, "week": 7 * 86400, "month": 30 * 86400,
         "year": 365 * 86400}
EVERY = ("day", "weekday", "week")  # how often a reminder may come again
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
_PART = {"morning": (5, 12), "afternoon": (12, 18), "evening": (17, 24), "night": (18, 32)}  # hours; 32 = 8 am next day
_N = r"(\d{1,3}|" + "|".join(sorted(_NUM, key=len, reverse=True)) + r")"
_U = r"(minute|min|hour|day|week|month|year)s?"
_D = r"(" + "|".join(_DAYS) + r")"
_M = r"(" + "|".join(_MONTHS) + r"|" + "|".join(m[:3] for m in _MONTHS if m != "may") + r")"


def _n(s: str) -> int:
    return int(s) if s.isdigit() else _NUM[re.sub(r"\s+", " ", s.lower())]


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


def moment(text: str, now: float) -> float | None:
    """A time to come: "2026-12-31T18:00", or how long it is until then: "10 minutes", "1 hour 30 minutes"."""
    try:
        return datetime.fromisoformat(text.strip()).timestamp()
    except ValueError:
        parts = _LONG.findall(text)
        if not parts or re.sub(r"\b(?:in|and|from now)\b|[\s,]", "", _LONG.sub("", text), flags=re.I):
            return None
        return now + sum((float(n) if n else 0.5 if half else 1) *
                         {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}[u.lower()] for n, half, u in parts)


def again(due: float, every: str, now: float) -> float | None:
    """When something that comes round every day, weekday or week is due next: at the same time of the clock."""
    if every not in EVERY:
        return None
    d = datetime.fromtimestamp(due)
    while d.timestamp() <= now or every == "weekday" and d.weekday() > 4:
        d += timedelta(days=7 if every == "week" else 1)
    return d.timestamp()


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


def until(t: float, now: float) -> str:
    """How long it is until then, more exactly than `ago` says it: "in 90 seconds", "in 75 minutes"."""
    s = t - now
    return f"in {s:.0f} seconds" if 1 <= s < 120 else f"in {s / 60:.0f} minutes" if 120 <= s < 6000 else ago(t, now)
