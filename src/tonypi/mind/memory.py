"""Teddy's memory: what happened, and what is worth knowing from it.

One SQLite file, no server, no model anywhere in the read path:

  events  the log of everything heard, said, seen, felt and done. Written as it happens, never rewritten.
  notes   what he knows: one dated line each, distilled from events by the observer (mind/observer.py) while nobody is
          waiting. A note says who it is about, where it came from, how much it matters, until when it was true and
          what it replaced, so both "I live in Bilbao now" and "where did I live before?" work.

`working()` is the text every prompt starts from: the notes that matter now and the last things said. `recall()` finds
the rest in a few milliseconds: full-text search over both tables, with "last Tuesday" turned into a time window and a
misheard name matched to the nearest one he knows. `forget()` really deletes. Why it is built this way and what it was
measured against: docs/MIND.md.
"""

from __future__ import annotations

import collections
import contextlib
import difflib
import functools
import json
import math
import re
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

from tonypi.brain import root
from tonypi.mind import when

KINDS = ("fact", "event", "promise", "habit", "lesson", "day")  # day: one line about a whole day, written asleep
SOURCES = ("owner", "heard", "seen", "felt", "self", "web")  # who or what a note rests on
HALF_LIFE_D = {1: 1, 2: 5, 3: 30, 4: 180}  # days until an unused note of this weight counts half; 5 never fades
FADED = 0.03  # below this a note is only found by recall()
COMMON = 4000  # a word in this many entries tells nothing apart, and ranking all of them takes time
NOTE_MAX = 300  # characters: a note is one line
TALK = ("heard", "said")
MANY_MOVES = 6  # in the time asked about: then they are told as one memory
SIGHTS = 5  # so many of the last ones are in front of a conversation
_FALLS = "kind = 'fell' OR kind = 'felt' AND text LIKE 'Got up again%'"
VERSION = 2

_SCHEMA = """
CREATE TABLE events (
  id INTEGER PRIMARY KEY, t REAL NOT NULL, kind TEXT NOT NULL, src TEXT NOT NULL DEFAULT '', text TEXT NOT NULL,
  data TEXT, weight REAL NOT NULL DEFAULT 1, n INTEGER NOT NULL DEFAULT 1, t_last REAL NOT NULL,
  noted INTEGER NOT NULL DEFAULT 0);
CREATE INDEX events_t ON events(t);
CREATE INDEX events_kind ON events(kind, src, id);
CREATE INDEX events_new ON events(id) WHERE noted = 0;
CREATE TABLE notes (
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL, about TEXT NOT NULL, text TEXT NOT NULL, keys TEXT NOT NULL DEFAULT '',
  weight INTEGER NOT NULL DEFAULT 3, source TEXT NOT NULL DEFAULT 'self', t REAL NOT NULL, made REAL NOT NULL,
  until REAL, due REAL, say TEXT NOT NULL DEFAULT '', used REAL NOT NULL, uses INTEGER NOT NULL DEFAULT 0,
  was TEXT NOT NULL DEFAULT '', evidence TEXT NOT NULL DEFAULT '', every TEXT NOT NULL DEFAULT '',
  wake INTEGER NOT NULL DEFAULT 0, skip TEXT NOT NULL DEFAULT '');
CREATE INDEX notes_now ON notes(kind) WHERE until IS NULL;
CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
CREATE VIRTUAL TABLE events_fts USING fts5(text, content='events', content_rowid='id',
  tokenize='porter unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE notes_fts USING fts5(text, about, keys, content='notes', content_rowid='id',
  tokenize='porter unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE notes_words USING fts5vocab(notes_fts, 'row');
CREATE TRIGGER events_ai AFTER INSERT ON events BEGIN
  INSERT INTO events_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER events_ad AFTER DELETE ON events BEGIN
  INSERT INTO events_fts(events_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE TRIGGER notes_ai AFTER INSERT ON notes BEGIN
  INSERT INTO notes_fts(rowid, text, about, keys) VALUES (new.id, new.text, new.about, new.keys); END;
CREATE TRIGGER notes_ad AFTER DELETE ON notes BEGIN
  INSERT INTO notes_fts(notes_fts, rowid, text, about, keys) VALUES ('delete', old.id, old.text, old.about, old.keys);
  END;
CREATE TRIGGER notes_au AFTER UPDATE OF text, about, keys ON notes BEGIN
  INSERT INTO notes_fts(notes_fts, rowid, text, about, keys) VALUES ('delete', old.id, old.text, old.about, old.keys);
  INSERT INTO notes_fts(rowid, text, about, keys) VALUES (new.id, new.text, new.about, new.keys); END;
INSERT INTO events_fts(events_fts, rank) VALUES ('secure-delete', 1);
INSERT INTO notes_fts(notes_fts, rank) VALUES ('secure-delete', 1);
"""

# Words that say nothing about which memory is meant.
_STOP = frozenset("""a about after again ago all also am an and any anything are as at be because been before but by can
could did do does doing done ever every everything for from get go going got had happen happened happening happens has
have having he her here hers him his how i if in into is it its just know let like ll make me mine more most much my
no not now of off ok okay on once one or our out over please really remember right s said say she should since so some
something still t teddy tell than that the their them then there these they thing things think this those to told tony
too up us used usually ve very want was we well went were what when where which while who whom whose why will with
would yes you your yours""".split())
_PAST = re.compile(r"\b(used to|before|previous(ly)?|former(ly)?|original(ly)?|at first|back then|no longer|any ?more|"
                   r"(my|his|her|the|their|our) old)\b", re.I)
_AWAY = re.compile(r"\bbeen (?:up to|doing)\b|\bwhile [\w' ]{1,30}?\b(?:asleep|sleeping|slept|away|out|gone|in bed|at work)\b|"
                   r"\bwhen \w+ (?:was|were) (?:asleep|sleeping|away|out|gone|in bed|at work)\b", re.I)
_ASLEEP = re.compile(r"\b(?:asleep|sleeping|slept|in bed)\b", re.I)
_NOT = re.compile(r"\b(no|not|never|without|cannot|nobody|nothing|(?:do|does|did|is|are|was|were|has|have|had|ca|wo|could|"
                  r"would|should)n['’]?t)\b", re.I)
# Forms the stemmer cannot join: asked "did you fall?", the memory says "fell".
_IRREGULAR = """bring brought|begin began begun|break broke broken|build built|buy bought|
catch caught|choose chose chosen|cut|drink drank drunk|drive drove driven|eat ate eaten|fall fell fallen|feel felt|
fight fought|find found|fly flew flown|forget forgot forgotten|freeze froze frozen|get got|give gave given|grow grew grown|
hang hung|hear heard|hide hid hidden|hold held|keep kept|leave left|lend lent|lose lost|make made|meet met|pay paid|
ride rode ridden|ring rang rung|run ran|see saw seen|sell sold|send sent|sing sang sung|sit sat|sleep slept|
speak spoke spoken|spend spent|stand stood|steal stole stolen|stick stuck|swim swam swum|take took taken|teach taught|
tear tore torn|tell told|think thought|throw threw thrown|wake woke woken|wear wore worn|win won|write wrote written|
child children|person people|man men|woman women|foot feet|tooth teeth|mouse mice|wife wives|knife knives|shelf shelves"""
_SYNONYMS = "mum mom mother|dad father|tv television|phone telephone iphone|bike bicycle|fridge refrigerator|photo picture"
_HUMAN = {"human", "owner", "user", "my human", "the human", "the owner", "my owner", "the user", "boss"}
_SELF = {"self", "me", "myself", "i", "teddy", "tony", "robot", "the robot", "tonypi", "assistant", "you"}


# ---- words ----------------------------------------------------------------------------------------------------------

def clean(text: str, limit: int = 0) -> str:
    """One line of plain words: no control characters, no tags that could pass for part of a prompt."""
    text = re.sub(r"</?[a-zA-Z_][^<>\n]{0,80}>", " ", str(text or ""))
    text = re.sub(r"[\x00-\x1f\x7f\s]+", " ", text).strip()
    return text if not limit or len(text) <= limit else text[:limit - 1].rsplit(" ", 1)[0].rstrip(",;: ") + "…"


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", (text or "").lower())


def terms(text: str) -> list[str]:
    """The words of a question that say what it is about ("what do you know about me?" has none)."""
    return list(dict.fromkeys(w for w in words(text) if w not in _STOP and (len(w) > 1 or w.isdigit())))[:12]


@functools.lru_cache(20_000)
def _stem(w: str) -> str:
    """The word without its ending, as the index sees it: "likes", "liked" and "liking" are all "lik"."""
    if len(w) < 3:
        return w
    w = re.sub(r"(?<=ss)es$|(?<=i)es$|(?<=\w\w[^s\W])s$", "", w)
    w = re.sub(r"^(\w*[aeiouy]\w*)(?:(?<!e)ed|ing)$", r"\1", w)
    w = re.sub(r"([bdgmnprt])\1$", r"\1", w)
    return re.sub(r"(?<=[^aeiou\W])y$", "i", re.sub(r"(?<=\w)e$", "", w))


_GROUPS = [(g.split(), many) for text, many in ((_IRREGULAR, False), (_SYNONYMS, True))
           for g in text.replace("\n", "").split("|")]
_SAME = {w: g for g, _ in _GROUPS for w in g}
_ENDS = {_stem(w): g for g, many in _GROUPS for w in (g if many else g[:1])}  # "makes" and "making" are "make" too


def _forms(w: str) -> dict[str, None]:
    """The word and the others that mean the same."""
    s = _stem(w)
    return dict.fromkeys([w, *(_SAME.get(w) or (_ENDS.get(s) if s != w else None) or ())])


def related(a: str, b: str) -> bool:
    """Can one line be a correction of the other? "Ana lives in York" and "Ana moved to Leeds" can. "Woken" is "wake" here."""
    x, y = ({_stem(_SAME.get(w, [w])[0]) for w in words(line) if w not in _STOP} for line in (a, b))
    return len(x & y) >= 0.3 * min(len(x), len(y))


def _any_form(w: str) -> str:
    """An FTS5 expression for a word in any of its forms."""
    return "(" + " OR ".join(f'"{f}"' for f in _forms(w)) + ")"


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in words(text) if w not in _STOP}


def alike(a: str, b: str) -> float:
    """How much two lines say the same, 0 to 1, by their words. 7 pm is not 8 pm, and a "not" turns it around."""
    x, y = _stems(a), _stems(b)
    if not x or not y:
        return float(words(a) == words(b))
    if {w for w in x if w.isdigit()} != {w for w in y if w.isdigit()} or bool(_NOT.search(a)) != bool(_NOT.search(b)):
        return 0.0
    return len(x & y) / len(x | y)


def _sound(w: str) -> str:
    """A rough key for how a word sounds, so "Cayley" finds "Kayleigh"."""
    w = re.sub(r"[^a-z]", "", w)
    for a, b in (("ph", "f"), ("gh", ""), ("ck", "k"), ("qu", "k"), ("c", "k"), ("q", "k"), ("z", "s"), ("x", "ks"),
                 ("j", "g"), ("v", "f"), ("d", "t"), ("b", "p"), ("wr", "r"), ("kn", "n")):
        w = w.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", w[:1] + re.sub(r"[aeiouyhw]", "", w[1:]))


def subject(about: str) -> str:
    a = clean(about, 40).lower().strip(" .")
    return "human" if a in _HUMAN else "self" if a in _SELF else a or "human"


# ---- the store ------------------------------------------------------------------------------------------------------

class Memory:
    """Safe to use from several threads and processes: one connection per thread, WAL, short transactions."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else root() / "memory.sqlite"
        self._backup = self.path.with_suffix(".bak.sqlite")
        self._local = threading.local()
        self.shown = 0.0, set(), 0  # what he was told would go for good (tools.forget): when, what, the newest event then

    @property
    def db(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            con = sqlite3.connect(self.path, timeout=5, isolation_level=None)
            con.row_factory = sqlite3.Row
            _use_wal(con)
            for p in ("synchronous = NORMAL", "secure_delete = ON", "cache_size = -8000", "temp_store = MEMORY"):
                con.execute(f"PRAGMA {p}")
            self._local.con = con
            if con.execute("PRAGMA user_version").fetchone()[0] < VERSION:
                self._create(con)
        return con

    def _create(self, con: sqlite3.Connection) -> None:
        con.execute("BEGIN IMMEDIATE")
        try:
            version, statement = con.execute("PRAGMA user_version").fetchone()[0], ""
            if version == 1:  # until 2026-12-24 a reminder came only once, and woke nobody
                con.execute("ALTER TABLE notes ADD COLUMN every TEXT NOT NULL DEFAULT ''")
                con.execute("ALTER TABLE notes ADD COLUMN wake INTEGER NOT NULL DEFAULT 0")
                con.execute("ALTER TABLE notes ADD COLUMN skip TEXT NOT NULL DEFAULT ''")
            elif not version:
                for line in _SCHEMA.splitlines():
                    statement += line + "\n"
                    if sqlite3.complete_statement(statement):
                        con.execute(statement)
                        statement = ""
            con.execute(f"PRAGMA user_version = {VERSION}")
        except BaseException:
            con.execute("ROLLBACK")
            raise
        con.execute("COMMIT")

    @contextlib.contextmanager
    def writing(self) -> Iterator[sqlite3.Connection]:
        """One transaction; nested uses join the outer one."""
        db = self.db
        if db.in_transaction:
            yield db
            return
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
        except BaseException:
            db.execute("ROLLBACK")
            raise
        db.execute("COMMIT")

    def close(self) -> None:
        con = getattr(self._local, "con", None)
        if con is not None:
            con.close()
            self._local.con = None

    def get(self, key: str, default: str = "") -> str:
        row = self.db.execute("SELECT v FROM meta WHERE k = ?", (key,)).fetchone()
        return row[0] if row else default

    def put(self, key: str, value: str) -> None:
        with self.writing() as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, str(value)))

    # ---- events: what happened --------------------------------------------------------------------------------------

    def event(self, kind: str, text: str, data: dict | None = None, weight: float | None = None,
              t: float | None = None, src: str = "", noted: bool = False) -> int | None:
        """Log one thing that happened. The same thing again (a repeated line, a view that has not changed) only counts
        up on the entry that is already there; every picture has its own. Returns the entry's id."""
        text = clean(text, 4000)
        if not text:
            return None
        t = time.time() if t is None else t
        within = 20 if kind in TALK else {"seen": 1800, "picture": 0}.get(kind, 600)
        with self.writing() as db:
            last = db.execute("SELECT id, text, t_last FROM events WHERE kind = ? AND src = ? ORDER BY id DESC LIMIT 1",
                              (kind, src)).fetchone()
            if last and 0 <= t - last["t_last"] < within and (
                    words(text) == words(last["text"]) or kind == "seen" and alike(text, last["text"]) >= 0.8):
                db.execute("UPDATE events SET n = n + 1, t_last = ? WHERE id = ?", (t, last["id"]))
                return last["id"]
            return db.execute(
                "INSERT INTO events (t, kind, src, text, data, weight, t_last, noted) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (t, kind, src, text, json.dumps(data, ensure_ascii=False) if data else None,
                 1 if weight is None else weight, t, int(noted))).lastrowid

    def was_to_me(self, event: int, yes: bool = True) -> None:
        """Something he heard and took for talk between others was meant for him, or the other way round."""
        now = "json_remove(data, '$.to_me')" if yes else "json_set(coalesce(data, '{}'), '$.to_me', json('false'))"
        with self.writing() as db:
            db.execute(f"UPDATE events SET data = {now} WHERE id = ?", (event,))

    def events(self, kinds: Iterable[str] = (), since: float = 0, n: int = 50) -> list[dict]:
        """The newest n events of these kinds, oldest first."""
        kinds = tuple(kinds)
        only = f"AND +kind IN ({','.join('?' * len(kinds))})" if kinds else ""  # + : not worth an index here
        rows = self.db.execute(f"SELECT * FROM events WHERE t >= ? {only} ORDER BY +id DESC LIMIT ?" if since else
                               f"SELECT * FROM events WHERE id > ? {only} ORDER BY id DESC LIMIT ?",
                               (since, *kinds, n)).fetchall()
        return [_event(r) for r in reversed(rows)]

    def unnoted(self, max_chars: int = 24_000) -> list[dict]:
        """Events the observer has not read yet, oldest first, up to max_chars."""
        out, size = [], 0
        for r in self.db.execute("SELECT * FROM events WHERE noted = 0 ORDER BY id"):
            size += len(r["text"])
            if out and size > max_chars:
                break
            out.append(_event(r))
        return out

    def backlog(self) -> tuple[int, int, float]:
        """(events, characters, time of the last talk) the observer has not read yet."""
        n, size, talk = self.db.execute("SELECT count(*), sum(length(text)), max(CASE WHEN kind IN ('heard', 'said') "
                                        "THEN t_last END) FROM events WHERE noted = 0").fetchone()
        return n, size or 0, talk or 0.0

    def mark_noted(self, ids: Iterable[int]) -> None:
        with self.writing() as db:
            db.executemany("UPDATE events SET noted = 1 WHERE id = ?", [(i,) for i in ids])

    # ---- notes: what he knows ---------------------------------------------------------------------------------------

    def note(self, text: str, kind: str = "fact", about: str = "human", keys: str = "", weight: int = 3,
             source: str = "owner", t: float | None = None, due: float | None = None, say: str = "", every: str = "",
             wake: bool = False, replaces: Iterable[int] = (), evidence: Iterable[int] = (), now: float | None = None) -> int:
        """Keep one line. If he knows it already the old note is confirmed instead; `replaces` ends the notes that are
        no longer true (they stay findable as the past). every: a promise that comes again (when.often), wake: one that is to
        wake somebody. Returns the note's id."""
        text = clean(text, NOTE_MAX)
        if not text:
            raise ValueError("nothing to remember")
        now = time.time() if now is None else now
        kind = kind if kind in KINDS else "fact"
        about, replaces = subject(about), [int(i) for i in replaces]
        every = when.often(every) if due else ""
        with self.writing() as db:
            for r in db.execute("SELECT id, text, evidence FROM notes WHERE until IS NULL AND kind = ? AND about = ? "
                                "AND due IS ? AND every = ?", (kind, about, due, every)):
                if r["id"] not in replaces and kind != "day" and alike(text, r["text"]) >= 0.85:
                    db.execute("UPDATE notes SET used = ?, uses = uses + 1, weight = max(weight, ?), evidence = ? "
                               "WHERE id = ?", (now, weight, _join({*_ids(r["evidence"]), *evidence}), r["id"]))
                    self.end(replaces, now if t is None else t)
                    return r["id"]
            nid = db.execute(
                "INSERT INTO notes (kind, about, text, keys, weight, source, t, made, due, say, used, was, evidence, every, "
                "wake) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (kind, about, text, clean(keys, 200), min(5, max(1, int(weight))),
                 source if source in SOURCES else "self", now if t is None else t, now, due, clean(say, NOTE_MAX), now,
                 _join(replaces), _join(evidence), every, bool(due and wake))).lastrowid
            self.end(replaces, now if t is None else t)
            return nid

    def end(self, ids: Iterable[int], t: float | None = None) -> int:
        """These notes stop being true (or the promise is kept)."""
        with self.writing() as db:
            return sum(db.execute("UPDATE notes SET until = ? WHERE id = ? AND until IS NULL",
                                  (time.time() if t is None else t, int(i))).rowcount for i in ids)

    def confirm(self, ids: Iterable[int], now: float | None = None) -> None:
        """These notes were useful or came up again: they fade from now."""
        with self.writing() as db:
            db.executemany("UPDATE notes SET used = ?, uses = uses + 1 WHERE id = ?",
                           [(time.time() if now is None else now, int(i)) for i in ids])

    def notes(self, kinds: Iterable[str] = (), current: bool = True) -> list[dict]:
        kinds = tuple(kinds)
        where = [f"kind IN ({','.join('?' * len(kinds))})"] if kinds else []
        where += ["until IS NULL"] if current else []
        return [_note(r) for r in self.db.execute(
            "SELECT * FROM notes" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id", kinds)]

    def due(self, now: float | None = None) -> list[dict]:
        """Promises whose time has come."""
        return [_note(r) for r in self.db.execute(
            "SELECT * FROM notes WHERE kind = 'promise' AND until IS NULL AND due <= ? ORDER BY due",
            (time.time() if now is None else now,))]

    def kept(self, promise: dict, now: float | None = None) -> None:
        """He has done what was promised: that ends it, or it comes again."""
        now, nid = time.time() if now is None else now, int(promise["id"][1:])
        if due := when.again(promise["due"], promise["every"], now):
            while when.date(due) in promise["skip"]:
                due = when.again(due, promise["every"], due)
            with self.writing() as db:
                db.execute("UPDATE notes SET due = ? WHERE id = ? AND until IS NULL", (due, nid))
        else:
            self.end([nid], now)

    def leave_out(self, promise: dict, t: float) -> dict:
        """What comes again and again does not come on the day of this time. Returns the promise as it is now."""
        day, today = when.date(t), when.date(time.time())
        promise = {**promise, "skip": " ".join(sorted({d for d in promise["skip"].split() if d >= today} | {day}))}
        with self.writing() as db:
            db.execute("UPDATE notes SET skip = ? WHERE id = ?", (promise["skip"], int(promise["id"][1:])))
        if when.date(promise["due"]) == day:
            self.kept(promise, promise["due"])
        return next(n for n in self.notes() if n["id"] == promise["id"])

    # ---- recall -----------------------------------------------------------------------------------------------------

    def recall(self, query: str, k: int = 6, kinds: Iterable[str] = (), now: float | None = None,
               touch: bool = False) -> list[dict]:
        """The k memories that best answer `query`, best first. kinds limits it to event kinds and/or note kinds;
        touch keeps the notes found from fading."""
        now, kinds = time.time() if now is None else now, tuple(kinds)
        away = _AWAY.search(query)
        span, rest = when.window(query[:away.start()] + query[away.end():] if away else query, now, loosely=True)
        if away and not span:  # "while I was asleep last night" says itself when that was
            span = _ASLEEP.search(away[0]) and self._asleep(now) or self._alone(now)
        want = terms(rest)
        if not want:  # "what happened yesterday?", "what do you know about me?"
            hits = self._during(span, k, kinds, now) if span else sorted(
                self.notes(kinds), key=lambda n: (n["about"] != "human", -strength(n, now)))[:k]
        else:
            want = self._heard_right(want)
            seen = {w: {t: self._seen_in(t, w, COMMON) for t in ("notes", "events")} for w in want}
            hits, past = self._search(seen, span, kinds), bool(_PAST.search(rest))
            total = sum(self.db.execute(f"SELECT coalesce(max(id), 0) FROM {t}").fetchone()[0] for t in ("notes", "events"))
            rare = {w: math.log(1 + (max(0, total - sum(n.values())) + 0.5) / (sum(n.values()) + 0.5))
                    for w, n in seen.items()}
            for h in hits:
                h["score"] = self._score(h, rare, span, past, now)
            hits = _distinct(sorted(hits, key=lambda h: -h["score"]), k)
            if span and len(hits) < k:  # "my moves last night": whatever else happened then
                found = {h["id"] for h in hits}
                hits += [h for h in self._during(span, k, kinds, now) if h["id"] not in found][:k - len(hits)]
            self._neighbours(hits)
        if touch and (ids := [int(h["id"][1:]) for h in hits if h["id"][0] == "n"]):
            self.confirm(ids, now)
        return hits

    def _search(self, seen: dict[str, dict[str, int]], span, kinds: tuple[str, ...]) -> list[dict]:
        """Candidates: what has every word, what has any telling one, and the same within the time asked about."""
        out, want = [], list(seen)
        for table, make, weights, limit in (("notes", _note, ", 1.0, 2.0, 0.7", 40), ("events", _event, "", 60)):
            only = f" AND kind IN ({','.join('?' * len(kinds))})" if kinds else ""
            sql = (f"SELECT {table}.*, bm25({table}_fts{weights}) AS r FROM {table}_fts JOIN {table} ON {table}.id = "
                   f"{table}_fts.rowid WHERE {table}_fts MATCH ?{only}%s ORDER BY r LIMIT {limit}")
            rows = self.db.execute(sql % "", [" AND ".join(map(_any_form, want)), *kinds]).fetchall()
            telling = " OR ".join(map(_any_form, [w for w in want if seen[w][table] < COMMON] or want[:2]))
            if len(want) > 1:
                rows += self.db.execute(sql % "", [telling, *kinds]).fetchall()
            if span and table == "events":
                lo, hi = self.db.execute("SELECT min(id), max(id) FROM events WHERE t >= ? AND t < ?", span).fetchone()
                if lo is not None:
                    rows += self.db.execute(sql % " AND events_fts.rowid BETWEEN ? AND ? AND t >= ? AND t < ?",
                                            [telling, *kinds, lo, hi, *span]).fetchall()
            best = min((r["r"] for r in rows), default=-1) or -1
            out += {r["id"]: {**make(r), "match": r["r"] / best} for r in rows}.values()
        return out

    def _seen_in(self, table: str, word: str, upto: int) -> int:
        """How many entries have this word, counting no further than `upto`."""
        return self.db.execute(f"SELECT count(*) FROM (SELECT 1 FROM {table}_fts WHERE {table}_fts MATCH ? LIMIT ?)",
                               (_any_form(word), upto)).fetchone()[0]

    def _score(self, h: dict, rare: dict[str, float], span, past: bool, now: float) -> float:
        """The full-text rank, the share of the question it covers (a rare word counts more), and a little for weight,
        freshness and the right time. The numbers are measured: docs/MIND.md."""
        have = _stems(h["text"] + " " + h.get("about", "") + " " + h.get("keys", ""))
        cover = sum(r for w, r in rare.items() if any(_stem(f) in have for f in _forms(w)))
        age_d = max(0.0, now - (h.get("used") or h["t"])) / 86400
        s = 0.6 * h["match"] + 0.4 * cover / (sum(rare.values()) or 1) + 0.10 * h["weight"] / 5 + 0.10 * 0.5 ** (age_d / 14)
        if span and span[0] <= (h.get("due") or h["t"]) < span[1]:
            s += 0.20
        if h["id"][0] == "n":
            s += 0.20
            if h["until"]:
                s += 0.15 if past else -0.35
        return s

    def _during(self, span: tuple[float, float], k: int, kinds: tuple[str, ...], now: float) -> list[dict]:
        """What happened in a stretch of time, when the question names nothing else. Not the question itself."""
        only = f" AND kind IN ({','.join('?' * len(kinds))})" if kinds else ""
        if did := [] if kinds else self._did(span):
            only = f" AND kind != 'moved' AND NOT ({_FALLS})"
        notes = self.db.execute("SELECT * FROM notes WHERE (due >= ? AND due < ? OR due IS NULL AND kind IN "
                                f"('event', 'day') AND t >= ? AND t < ?){only} ORDER BY weight DESC, t DESC LIMIT ?",
                                (*span, *span, *kinds, k)).fetchall()
        events = self.db.execute(f"SELECT * FROM events WHERE t >= ? AND t < ?{only} AND NOT (kind IN ('heard', 'said') "
                                 "AND t > ?) ORDER BY weight DESC, id DESC LIMIT ?",
                                 (*span, *kinds, now - 60, 3 * k)).fetchall()
        hits = did + _distinct([_note(r) for r in notes] + [_event(r) for r in events], k - len(did))
        return sorted(hits, key=lambda h: h.get("due") or h["t"])

    def _did(self, span: tuple[float, float]) -> list[dict]:
        """What his body did in that time as one memory, when it was a lot: a night of practice, not a hundred moves."""
        n, text, first = self._moves(span)
        return [{**_event(first), "id": "e0", "kind": "moved", "text": text, "n": 1}] if n >= MANY_MOVES else []

    def lately(self, now: float | None = None) -> str:
        """What he did last night and since then, and whom he has seen, for the beginning of a conversation. Asked what he
        had done last night, he said without looking it up that he had been still, and he had practised for five hours. Told
        what "his body" had done from 18:00 to 08:00, he said that he had moved in his sleep and remembered none of it, and
        nothing of the evening. Asked who had come by, he did not look it up, 1 of 3 times, and asked in the evening, he had
        not practised "while I was asleep", 2 of 3 times: moves were not practice to him (2026-12-24)."""
        now = time.time() if now is None else now
        (night, morning), _ = when.window("last night", now)
        last, since = (self._moves(span)[1] for span in ((night, morning), (morning, now)))
        bed = last and self._asleep(now)
        alone = bed and self._moves((bed[0], min(bed[1], morning)))[0]
        seen = "; ".join(f"{when.stamp(e['t'], now)} {clean(e['text'], 100).rstrip('.')}"
                         for e in self.events(("seen",), since=night, n=SIGHTS))
        return " ".join(filter(None, [
            f"Last night you did {last}." if last else "Last night you did not move.",
            bed and f"{f'{alone} of these were practice' if alone else 'None of these'} while your human slept: nobody talked "
                    f"to you from {' to '.join(when.stamp(t, t) for t in bed)}.",
            now > morning and (f"Since then you have done {since}." if since else "Since then you have not moved."),
            seen and f"Who has come by since last evening, and what else you have seen: {seen}."]))

    def _moves(self, span: tuple[float, float]) -> tuple[int, str, sqlite3.Row | None]:
        """How many moves his body did in that time, all of them in one line with the time of the first and of the last, and
        the first thing that happened to it."""
        rows = [r for r in self.db.execute(
            f"SELECT * FROM events WHERE t >= ? AND t < ? AND (kind = 'moved' OR {_FALLS}) ORDER BY t", span)
            if r["text"].partition(": ")[0] not in ("stand", "rest")]
        moves, broken_off, falls = collections.Counter(), 0, 0
        for r in rows:
            name, _, how = r["text"].partition(": ")
            if r["kind"] == "fell":
                falls += r["n"]
            elif r["kind"] == "moved":
                moves[name] += r["n"]
                broken_off += 0 if how.startswith("done") else r["n"]
        if not (n := moves.total()) and not falls:
            return 0, "", None
        first, last = rows[0]["t"], rows[-1]["t_last"]
        at = when.stamp if last - first < 20 * 3600 else when.day
        begun, over = at(first, first), at(last, last)
        most = ", ".join(f"{name} {n}" for name, n in moves.most_common(7)) + (", and others" if len(moves) > 7 else "")
        return n, (f"{n or 'no'} move{'s' * (n != 1)} {f'at {begun}' if begun == over else f'from {begun} to {over}'}"
                   f"{most and f': {most}'}. Broken off: {broken_off or 'none'}. Falls: {falls or 'none'}"), rows[0]

    def _alone(self, now: float) -> tuple[float, float]:
        """The last time that nobody said a word to him for an hour or more."""
        pauses = self._pauses(now)
        return next((p for p in reversed(pauses) if p[1] - p[0] > 3600), max(pauses, key=lambda p: p[1] - p[0]))

    def _asleep(self, now: float) -> tuple[float, float] | None:
        """That of last night, from the last word before 2 o'clock to the first one after 6. Whoever asks may have been up for
        hours since. Who said nothing for 16 hours was somewhere else."""
        (_, eight), _ = when.window("last night", now)
        bed = [(a, b) for a, b in self._pauses(now)
               if 3600 < b - a < 16 * 3600 and a < eight - 2 * 3600 and b > eight - 6 * 3600]
        return (bed[0][0], bed[-1][1]) if bed else None

    def _pauses(self, now: float) -> list[tuple[float, float]]:
        said = [now - 1.5 * 86400, *(r[0] for r in self.db.execute(
            "SELECT t FROM events WHERE kind = 'heard' AND t > ? AND t < ? ORDER BY t", (now - 1.5 * 86400, now))), now]
        return list(zip(said, said[1:]))

    def _heard_right(self, want: list[str]) -> list[str]:
        """Swap a word he has never come across for the closest one he knows: names arrive misheard."""
        out = []
        for w in want:
            if len(w) > 3 and not self._seen_in("notes", w, 1) and not self._seen_in("events", w, 1):
                close = [r[0] for r in self.db.execute(
                    "SELECT term FROM notes_words WHERE length(term) BETWEEN ? AND ?", (len(w) - 3, len(w) + 3))]
                same = [v for v in close if len(_sound(w)) > 1 and _sound(v) == _sound(w)]
                near = same or difflib.get_close_matches(w, [v for v in close if v[0] == w[0]], 1, 0.8)
                w = near[0] if near else w
            out.append(w)
        return list(dict.fromkeys(out))

    def _neighbours(self, hits: list[dict]) -> None:
        """A line of talk makes sense with the line before and after it."""
        for h in hits:
            if h["kind"] not in TALK:
                continue
            i = int(h["id"][1:])
            for key, sql in (("before", "id < ? ORDER BY id DESC"), ("after", "id > ? ORDER BY id")):
                r = self.db.execute(f"SELECT kind, t, text FROM events WHERE +kind IN ('heard', 'said') AND {sql} LIMIT 1",
                                    (i,)).fetchone()
                if r and abs(r["t"] - h["t"]) < 120:
                    h[key] = f"{_WHO.get(r['kind'])}: {clean(r['text'], 200)}"

    # ---- what is on his mind ----------------------------------------------------------------------------------------

    def working(self, budget: int = 12_000, now: float | None = None, ids: bool = False, talk: int = 14,
                own: int = 1000) -> str:
        """What he has in mind right now, as text for a prompt: his human, others, promises, what he learned about
        himself, lately, and the last things said. The parts that change least come first, so a provider's prompt cache
        keeps working. ids=True marks each note with its id (for the observer). own: at most so many lessons about
        himself; most of them are about servos and simulations, and no help in a conversation."""
        now = time.time() if now is None else now
        recent = self._talk(now, talk, ids)
        room = budget - len(recent)
        picked, size = [], 0
        for n in sorted(self.notes(), key=lambda n: -strength(n, now)):
            if strength(n, now) < FADED:
                break
            if _own(n):
                own -= 1
                if own < 0:
                    continue
            size += len(n["text"]) + 24
            if size > room:
                break
            picked.append(n)
        out = []
        for title, take in _SECTIONS:
            lines = [n for n in picked if take(n)]
            picked = [n for n in picked if not take(n)]
            if title == "Promises":
                lines.sort(key=lambda n: n["due"] or now + 1e9)
            elif title == "Lately":
                lines.sort(key=lambda n: n["t"])
            else:
                lines.sort(key=lambda n: (n["about"] not in ("human", "self"), n["about"], int(n["id"][1:])))
            if lines:
                out.append(f"## {title}\n" + "\n".join(  # a promise can be changed or called off by its id
                    "- " + (f"[{n['id']}] " if ids or n["kind"] == "promise" else "") + _line(n, now) for n in lines))
        return "\n\n".join(out + ([recent] if recent else []))

    def _talk(self, now: float, n: int, ids: bool) -> str:
        rows = [e for e in self.events(TALK, since=now - 6 * 3600, n=n)]
        if not rows:
            return ""
        return "## The last things said\n" + "\n".join(
            f"- {when.stamp(e['t'], now)} {_WHO[e['kind']]}: {clean(e['text'], 300)}" for e in rows)

    # ---- forgetting -------------------------------------------------------------------------------------------------

    def forget(self, what: str = "", ids: Iterable[str] = (), limit: int = 60, shots: int = 60,
               now: float | None = None) -> dict:
        """Delete memories for good: these ids ("n12", "e345") or everything that contains all the words of `what`.
        Notes take the events they rest on and their older versions with them. Asked to delete more than `limit`, or more
        than `shots` pictures, it deletes nothing and says how many there are, and which: all "ids", the "pictures" and some
        "hits". Else "gone" has the events it deleted: (text, first time, last time)."""
        notes, events = {int(i[1:]) for i in ids if i[:1] == "n"}, {int(i[1:]) for i in ids if i[:1] == "e"}
        span, rest = when.window(what, now) if what else (None, "")
        want = self._heard_right(terms(rest)) if rest else []
        if what and (want or span):
            match = " AND ".join(f'"{w}"' for w in want)
            for table, found in (("notes", notes), ("events", events)):
                sql = f"SELECT id FROM {table} WHERE 1" + (
                    f" AND id IN (SELECT rowid FROM {table}_fts WHERE {table}_fts MATCH ?)" if want else "") + (
                    " AND t >= ? AND t < ?" if span else "")
                found |= {r[0] for r in self.db.execute(sql, [*([match] if want else []), *(span or ())])}
        texts = []
        with self.writing() as db:
            todo, seen = list(notes), set()
            while todo:  # a note, what it replaced, and the events only it rests on
                nid = todo.pop()
                r = db.execute("SELECT * FROM notes WHERE id = ?", (nid,)).fetchone()
                if r is None or nid in seen:
                    continue
                seen.add(nid)
                texts.append(r["text"])
                todo += _ids(r["was"])
                events |= {e for e in _ids(r["evidence"]) if not want or self._about(e, want)}
            for r in db.execute("SELECT id, text, evidence FROM notes").fetchall():  # notes left with no ground
                rests = set(_ids(r["evidence"]))
                if r["id"] not in seen and rests and rests <= events:
                    seen.add(r["id"])
                    texts.append(r["text"])
            pictures = [_event(r) for i in sorted(events) for r in db.execute(
                "SELECT * FROM events WHERE id = ? AND kind = 'picture'", (i,))]
            if len(seen) + len(events) > limit or len(pictures) > shots:
                return {"notes": 0, "events": 0, "found": len(seen) + len(events), "texts": texts[:5], "pictures": pictures,
                        "ids": {*(f"n{i}" for i in seen), *(f"e{i}" for i in events)},
                        "hits": [_note(r) for i in sorted(seen)[-6:] for r in db.execute(
                            "SELECT * FROM notes WHERE id = ?", (i,))] + [_event(r) for i in sorted(events)[-6:]
                            for r in db.execute("SELECT * FROM events WHERE id = ?", (i,))]}
            db.executemany("DELETE FROM notes WHERE id = ?", [(i,) for i in seen])
            gone = [tuple(r) for i in events for r in db.execute("SELECT text, t, t_last FROM events WHERE id = ?", (i,))]
            db.executemany("DELETE FROM events WHERE id = ?", [(i,) for i in events])
            self.put("forgot", str(time.time()))  # whoever is reading or tidying just now has to begin again
        texts += [r[0] for r in gone]
        if seen or events:
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._backup.unlink(missing_ok=True)  # it still knows; tonight writes a new one
        return {"notes": len(seen), "events": len(gone), "found": len(seen) + len(gone), "texts": texts, "gone": gone}

    def _about(self, event_id: int, want: list[str]) -> bool:
        r = self.db.execute("SELECT text FROM events WHERE id = ?", (event_id,)).fetchone()
        return bool(r) and any(_stem(w) in _stems(r["text"]) for w in want)

    # ---- upkeep -----------------------------------------------------------------------------------------------------

    def checkpoint(self) -> None:
        """Move the write-ahead log into the database (done from the background so no one waits for the disk)."""
        self.db.execute("PRAGMA wal_checkpoint(PASSIVE)")

    def backup(self) -> Path:
        """A clean copy next to the database."""
        tmp = self.path.with_suffix(".tmp.sqlite")
        tmp.unlink(missing_ok=True)
        self.db.execute("VACUUM INTO ?", (str(tmp),))
        return tmp.replace(self._backup)

    def stats(self) -> dict:
        n, e = (self.db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("notes", "events"))
        new, size, _ = self.backlog()
        return {"notes": n, "current": len(self.notes()), "events": e, "unread_events": new, "unread_chars": size,
                "bytes": self.path.stat().st_size if self.path.exists() else 0}


# ---- rows to text ---------------------------------------------------------------------------------------------------

_WHO = {"heard": "human", "said": "you"}


def _own(n: dict) -> bool:
    """About himself. So is a "fact" about his human that rests on nothing but his own words."""
    return n["kind"] == "lesson" or n["kind"] in ("fact", "habit") and (
        n["about"] == "self" or n["about"] == "human" and n["source"] == "self")


_SECTIONS = (
    ("Your human", lambda n: n["about"] == "human" and n["kind"] in ("fact", "habit") and not _own(n)),
    ("People, places and things", lambda n: n["about"] not in ("human", "self") and n["kind"] in ("fact", "habit")),
    ("What you have learned about yourself", _own),
    ("Promises", lambda n: n["kind"] == "promise"),
    ("Lately", lambda n: True),
)


def _ids(s: str) -> list[int]:
    return [int(x) for x in s.split()]


def _join(ids: Iterable[int]) -> str:
    """Ids as stored: the 20 newest are plenty to show where a note comes from."""
    return " ".join(map(str, sorted({int(i) for i in ids})[-20:]))


def _note(r: sqlite3.Row) -> dict:
    return {"id": f"n{r['id']}", **{k: r[k] for k in ("kind", "about", "text", "keys", "weight", "source", "t", "until",
                                                       "due", "say", "every", "wake", "skip", "used", "uses")},
            "was": _ids(r["was"]), "evidence": _ids(r["evidence"])}


def _event(r: sqlite3.Row) -> dict:
    return {"id": f"e{r['id']}", **{k: r[k] for k in ("kind", "src", "text", "weight", "t", "t_last", "n")},
            "data": json.loads(r["data"]) if r["data"] else {}}


def strength(n: dict, now: float) -> float:
    """How present a note is, 0 to 1: its weight, fading since it was last used. An open promise does not fade."""
    half = HALF_LIFE_D.get(n["weight"])
    if n["kind"] == "promise" and (n["due"] is None or n["due"] > now - 86400) or half is None:
        return n["weight"] / 5 if n["kind"] != "promise" else 1.0
    return n["weight"] / 5 * 0.5 ** (max(0.0, now - max(n["used"], n["t"])) / 86400 / half)


def _again(promise: dict) -> str:
    return (f", every {promise['every']}" if promise["every"] else "") + (", to wake them" if promise["wake"] else "")


def _line(n: dict, now: float) -> str:
    text = n["text"]
    if n["about"] not in ("human", "self") and n["about"] not in text.lower():
        text = f"{n['about']}: {text}"
    if n["kind"] == "promise":
        return f"{text} (due {when.clock(n['due'], now)}{_again(n)})" if n["due"] else text
    if n["kind"] in ("event", "day"):
        return f"{when.day(n['t'], now)}: {text}"
    doubt = {"heard": " (overheard, not sure)", "self": " (your own guess)", "web": " (read online)"}
    return text + (doubt.get(n["source"], "") if n["about"] != "self" else "")


def _distinct(hits: list[dict], k: int) -> list[dict]:
    """The first k that each say something new: nothing that a chosen note already covers, no two alike, and other
    occasions before more of the same conversation ("how often did I ...?" needs them all)."""
    out: list[dict] = []
    more: list[dict] = []
    covered: set[str] = set()
    for h in hits:
        if h["id"] in covered or any(o["kind"] == h["kind"] and alike(o["text"], h["text"]) >= 0.8 for o in out):
            continue
        if h["kind"] in TALK:
            same = [o for o in out if o["kind"] in TALK and abs(o["t"] - h["t"]) < 3600]
            if any(abs(int(o["id"][1:]) - int(h["id"][1:])) == 1 for o in same):
                continue  # told with its neighbour anyway
            if same:
                more.append(h)
                continue
        out.append(h)
        covered |= {f"e{i}" for i in h.get("evidence", [])}
        if len(out) >= k:
            break
    return (out + more)[:k]


_VERB = {"heard": "your human said", "said": "you said", "seen": "you saw", "felt": "you felt", "did": "you did"}


def tell(hit: dict, now: float | None = None) -> str:
    """One recalled memory as a line for a model: when, what, and how sure."""
    now = time.time() if now is None else now
    at = f"{when.stamp(hit['t'], now)} ({when.ago(hit['t'], now)})"
    if hit["id"][0] == "n":
        if hit["kind"] == "promise":
            state = "over" if hit["until"] else f"due {when.spoken(hit['due'], now)}{_again(hit)}" if hit["due"] else "open"
            return f"[{hit['id']}] {'reminder' if hit['due'] else 'promise'}, {state}: {hit['text']}"
        old = f", no longer true since {when.day(hit['until'], now)}" if hit["until"] else ""
        return f"[{hit['id']}] known since {at}{old}: {_line({**hit, 'kind': 'fact'}, now)}"
    text = clean(hit["text"], 400)
    if hit["kind"] in TALK:
        text = " / ".join(x for x in (hit.get("before"), f"{_WHO[hit['kind']]}: {text}", hit.get("after")) if x)
        return f"[{hit['id']}] {at} {text}"
    return f"[{hit['id']}] {at} {_VERB.get(hit['kind'], hit['kind'])}: {text}" + (f" ({hit['n']} times)" if hit["n"] > 1 else "")


def _use_wal(con: sqlite3.Connection) -> None:
    """Readers and one writer at the same time. Only one connection can switch a new file over, and here SQLite turns
    the others away instead of letting them wait."""
    end = time.monotonic() + 5
    while True:
        try:
            con.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError as e:
            if e.sqlite_errorcode & 0xFF != sqlite3.SQLITE_BUSY or time.monotonic() > end:
                raise
            time.sleep(0.005)


# ---- the one memory everybody shares --------------------------------------------------------------------------------

_shared: dict[Path, Memory] = {}


def memory() -> Memory:
    path = root() / "memory.sqlite"
    if path not in _shared:
        _shared[path] = Memory(path)
    return _shared[path]


def remember_event(kind: str, text: str, data: dict | None = None, salience: float | None = None,
                   t: float | None = None, src: str = "") -> int | None:
    """Log something that happened. Never raises: a full disk must not stop a conversation."""
    try:
        return memory().event(kind, text, data, salience, t, src)
    except (sqlite3.Error, OSError):
        import logging

        logging.getLogger(__name__).exception("not remembered: %s", kind)
        return None


def recall(query: str, k: int = 6, **kw) -> list[dict]:
    return memory().recall(query, k, **kw)


def working_memory(budget: int = 12_000, **kw) -> str:
    return memory().working(budget, **kw)
