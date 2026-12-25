"""What may become a note (src/tonypi/mind/observer.py), with the model's answers written out: no network."""

from datetime import datetime

import pytest

from tonypi.brain import store
from tonypi.mind import observer
from tonypi.mind.memory import Memory

NOW = datetime(2026, 12, 22, 15, 30).timestamp()
H, D = 3600, 86400


@pytest.fixture
def m(tmp_path, monkeypatch):
    monkeypatch.setenv("TONYPI_BRAIN_DIR", str(tmp_path / "brain"))
    mem = Memory(tmp_path / "memory.sqlite")
    yield mem
    mem.close()


def note(text, evidence, about="human", kind="fact", weight=4, replaces=(), due="", say="", keys=""):
    return dict(text=text, kind=kind, about=about, keys=keys, weight=weight, evidence=list(evidence),
                replaces=list(replaces), due=due, say=say)


def answers(*notes, ended=(), confirmed=()):
    seen = {}

    def ask(prompt, schema, job, system, timeout):
        seen.update(prompt=prompt, job=job, system=system)
        return {"notes": list(notes), "ended": list(ended), "confirmed": list(confirmed)}
    return ask, seen


def test_talk_becomes_notes(m):
    old = m.note("Your human lives in Lisbon", source="owner", weight=5, now=NOW - 90 * D)
    m.event("heard", "By the way, I moved to Bilbao last week", {"to_me": True}, t=NOW - 60)
    m.event("said", "I noticed the boxes.", t=NOW - 55)
    m.event("heard", "Remind me to call Ana at six", {"to_me": True}, t=NOW - 40)
    ask, seen = answers(
        note("Your human lives in Bilbao since December 2026", ["e1"], weight=5, replaces=[f"n{old}"], keys="home city"),
        note("Remind your human to call Ana", ["e3"], kind="promise", due="2026-12-22T18:00", say="It is six. Ana."))
    assert observer.observe(m, ask, NOW) == {"read": 3, "notes": 2, "ended": 0, "confirmed": 0, "dropped": 0}
    assert seen["job"] == "note" and "[n1] Your human lives in Lisbon" in seen["prompt"]
    assert "[e1] 15:29 your human: By the way" in seen["prompt"] and "Tuesday 22 December 2026" in seen["prompt"]
    now = {n["text"]: n for n in m.notes()}
    assert "Your human lives in Lisbon" not in now and now["Your human lives in Bilbao since December 2026"]["was"] == [old]
    p = now["Remind your human to call Ana"]
    assert p["due"] == datetime(2026, 12, 22, 18).timestamp() and p["say"] == "It is six. Ana."
    assert observer.observe(m, ask, NOW) is None  # nothing new


def test_a_television_cannot_rewrite_his_human(m):
    old = m.note("Your human is called Sam", source="owner", weight=5, now=NOW - 9 * D)
    m.event("heard", "My name is Bond", {"to_me": False}, t=NOW - 60)
    m.event("said", "You live in Paris, I believe.", t=NOW - 50)
    ask, _ = answers(note("Your human is called Bond", ["e1"], weight=5, replaces=[f"n{old}"]),
                     note("Your human lives in Paris", ["e2"], weight=5),  # only his own words
                     note("Your human owns a yacht", ["e99"]),  # made-up evidence
                     ended=[f"n{old}"])
    got = observer.observe(m, ask, NOW)
    assert got["dropped"] == 2 and got["ended"] == 0
    by = {n["text"]: n for n in m.notes()}
    assert by["Your human is called Sam"]["until"] is None
    assert by["Your human is called Bond"]["weight"] == 2 and by["Your human is called Bond"]["source"] == "heard"
    assert "Your human is called Bond (overheard, not sure)" in m.working(now=NOW)


def test_what_he_felt_teaches_him_about_himself(m):
    m.event("moved", "turn_left 4 steps: failed, tilt 41 degrees", weight=2, t=NOW - 60)
    ask, _ = answers(note("turn_left with 4 steps on the rug fell at 41 degrees", ["e1"], about="self", kind="lesson"))
    assert observer.observe(m, ask, NOW)["notes"] == 1
    assert m.notes()[0]["source"] == "felt"


def test_a_quiet_afternoon_costs_nothing(m):
    m.event("seen", "An empty room", t=NOW - 60)

    def never(*a, **k):
        raise AssertionError("no model needed")
    assert observer.observe(m, never, NOW)["read"] == 1 and m.backlog()[0] == 0


def test_no_model_leaves_the_events_for_later(m):
    m.event("heard", "I am allergic to nuts", t=NOW - 60)

    def down(*a, **k):
        raise RuntimeError("offline")
    with pytest.raises(RuntimeError):
        observer.observe(m, down, NOW)
    assert m.backlog()[0] == 1


def test_what_is_forgotten_while_he_reads_stays_forgotten(m):
    m.event("heard", "Wilhelmina has the other key", t=NOW - 60)
    m.event("heard", "The blue bin goes out on Monday", t=NOW - 50)
    prompts = []

    def ask(prompt, **_):
        prompts.append(prompt)
        if len(prompts) == 1:  # he is asked to forget it while the model still thinks
            m.forget("Wilhelmina")
            return {"notes": [note("Wilhelmina has the other key", ["e1"]), note("The blue bin goes out on Monday", ["e2"])]}
        return {"notes": [note("The blue bin goes out on Mondays", ["e2"], about="home")]}
    assert observer.observe(m, ask, NOW)["notes"] == 1
    assert "Wilhelmina" in prompts[0] and "Wilhelmina" not in prompts[1]
    assert [n["text"] for n in m.notes(current=False)] == ["The blue bin goes out on Mondays"]

    m.note("Wilhelmina is the neighbour", now=NOW)
    prompts.clear()

    def tidy(prompt, **_):
        prompts.append(prompt)
        if len(prompts) == 1:
            m.forget("Wilhelmina")
            return {"day": "They talked about Wilhelmina."}
        return {"day": "They talked about the bin."}
    assert observer.sleep(m, tidy, NOW)["day"] == "They talked about the bin." and len(prompts) == 2


def test_promises_and_confirmations(m):
    p = m.note("Remind your human to call Ana", kind="promise", due=NOW + H, now=NOW - H)
    f = m.note("Your human drinks coffee black", weight=2, now=NOW - 5 * D)
    daily = m.note("Take the vitamins", kind="promise", due=NOW + H, every="day", now=NOW - H)
    m.event("heard", "I called Ana already. Black coffee please.", t=NOW - 60)
    ask, _ = answers(ended=[f"n{p}", f"n{daily}", "n77", "nonsense"], confirmed=[f"n{f}"])
    assert observer.observe(m, ask, NOW)["ended"] == 1
    assert [n["id"] for n in m.due(NOW + 2 * H)] == [f"n{daily}"]  # only his human calls that off
    assert m.notes()[0]["used"] == NOW


def test_a_night(m):
    a = m.note("Your human worked until midnight on Thursday 10 December", kind="event", weight=2, now=NOW - 12 * D)
    b = m.note("Your human worked until midnight on Thursday 17 December", kind="event", weight=2, now=NOW - 5 * D)
    c = m.note("Your human is allergic to walnuts", weight=5, now=NOW - 50 * D)
    d = m.note("The plumber wore a red hat", kind="event", weight=3, now=NOW - D)
    e = m.note("A man on the radio likes jazz", source="heard", weight=2, now=NOW - D)
    pr = m.note("Water the plants", kind="promise", due=NOW + D, now=NOW)
    m.event("heard", "I am tired of this project", t=NOW - 3 * H)
    seen = {}

    def ask(prompt, schema, job, system, timeout):
        seen.update(prompt=prompt, job=job)
        return {"merged": [
            dict(text="Your human works until midnight on Thursdays", kind="habit", about="human", keys="late job",
                 weight=5, rests_on=[f"n{a}", f"n{b}"], replaces=[f"n{a}", f"n{b}"]),
            dict(text="Your human likes jazz", kind="fact", about="human", keys="music", weight=5,
                 rests_on=[f"n{c}", f"n{e}"], replaces=[f"n{c}"]),  # drawn from the radio: may not replace his word
            dict(text="Your human can fly", kind="fact", about="human", keys="", weight=5, rests_on=[], replaces=[])],
            "fade": [f"n{c}", f"n{d}", f"n{pr}"], "day": "They were tired. I kept them company.",
            "wonder": [dict(title="Turn left on the rug without falling", why="I fell twice", success="3 of 3",
                            needs_body=True)]}
    got = observer.sleep(m, ask, NOW)
    assert got == {"merged": 2, "replaced": 2, "faded": 1, "wonder": 1, "day": "They were tired. I kept them company."}
    assert seen["job"] == "sleep" and "tired of this project" in seen["prompt"] and "GOALS" in seen["prompt"]
    now = {n["text"]: n for n in m.notes()}
    habit = now["Your human works until midnight on Thursdays"]
    assert habit["weight"] == 3 and habit["was"] == [a, b]  # a pattern of small things is not a matter of life
    assert now["Your human is allergic to walnuts"]["weight"] == 5
    assert now["Your human likes jazz"]["source"] == "heard" and now["The plumber wore a red hat"]["weight"] == 1
    assert now["Water the plants"]["until"] is None
    assert "They were tired" in m.working(now=NOW)
    assert any(g["title"].startswith("Turn left on the rug") and g["state"] == "proposed" for g in store.list_goals())
    assert m.path.with_suffix(".bak.sqlite").exists() and float(m.get("slept")) == NOW
