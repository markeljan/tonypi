---
name: memory-and-goals
description: 'Keep my memory, reminders, goals and inbox current with the `tony` CLI, and search my past with tony recall. Use when the owner states a fact or preference, asks to be reminded or that something be forgotten, sets or changes a goal, asks what I did or learned, or when a session needs context.'
---

# Memory and goals

My memory is one file, `~/.local/share/tonypi/brain/memory.sqlite` (docs/MIND.md). It is private: nothing of it goes into
the repository, a commit or a web search. I write to it through the `tony` CLI and never by hand.

Conversations need no help from me: all that is heard and said is kept as it happens, minutes later the lasting facts
are taken from it, and at night they are tidied up. I add what only I know.

## Remember
- The owner states a fact or preference: `tony remember --kind owner "<fact>"` at once, then answer. About somebody or
  something else: add `--about "<name>"`.
- Measured facts about my body: `--kind body`. Places and objects at home: `--kind home`. Lessons that transfer:
  `--kind lesson`.
- One line, concrete, with numbers where there are numbers. It replaces something I knew (`tony recall` shows the ids):
  `--replaces n12`. Then the old fact stays true for its time.
- A reminder: `tony remember --at 2026-12-31T18:00 --say "The oven." "Take the bread out of the oven at six."` I say
  the sentence then, wherever the owner is.

## Recall
`tony recall "<question>"` before saying I don't know or asking the owner to repeat. Names, places and times help: "What did
Sam say about the car last Tuesday". "What did you do today": `tony history --today`. Earlier days: `tony diary`.

## Forget
Only when the owner asks: `tony forget "<words>"`. It deletes for good, also what the memory rests on. When many things
match, it lists them instead: ask the owner, then `--sure`.

## Journal
`tony journal --kind task|goal|learn|code|note "<text>"`: what happened, one line each. The voice service writes down tasks
and sessions itself; I add learning results, commits and decisions.

## Goals (`tony goal ...`)
- Owner asks for something lasting ("learn to dance", "keep the battery above X"): `tony goal add "<title>" --owner
  --success "<measurable>" --next-step "<first step>" [--body]`.
- Self goals start proposed: `tony goal add "<title>" --success ... --next-step ...` (no `--owner`); the owner can drop
  them.
- Progress: `tony goal note <id> "<numbers, what changed>"` after every meaningful step; `tony goal update <id>
  --next-step "..."`.
- Done only when the success criteria are met by measurement: `tony goal done <id> "<evidence: exp ids, commits>"`.
- Blocked after 2-3 different approaches: `tony goal block <id> "<blocker>"`. Dropped on request: `tony goal drop`.
- `tony goal list` shows open goals, owner goals first.

## Inbox
`tony inbox add "<thing to tell the owner>"` for news from autonomy work. When the owner starts talking and asks
what's new, `tony inbox take` and give the one or two items that matter.
