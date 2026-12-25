"""In which trials did he delete or call off something, and what had he been asked? forgets.py OUT..."""
import collections
import re
import sys

asked, answers = collections.Counter(), 0
for name in sys.argv[1:]:
    line = ""
    for row in open(name, encoding="utf-8", errors="replace"):
        if row[:1].strip() and not row.startswith("#"):
            line = row.strip()[:70]
        elif row.lstrip().startswith("sound ["):
            answers += 1
            for call, args in re.findall(r"\[(forget)\(([^\]]*)\)\]", row):
                asked[line, re.sub(r"\d+", "N", args)[:60]] += 1
print(f"{answers} answers, {sum(asked.values())} calls of forget")
for (line, args), n in sorted(asked.items()):
    print(f"{n:3} x {line}  ->  forget({args})")
