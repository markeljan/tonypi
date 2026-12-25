"""What a trial brought, in as few words as possible: brief.py OUT..."""
import re
import sys

for name in sys.argv[1:]:
    print(f"==== {name}")
    pieces = False
    for line in open(name, encoding="utf-8"):
        line = line.rstrip("\n")
        if re.match(r"\s+in pieces:", line):
            continue
        if line.lstrip().startswith("sound ["):
            line = re.sub(r"<([^<>]{0,46})[^<>]*> \(just so he knows\)", r"(\1)", line)
            line = re.sub(r"\[= (.*?)\](?=\s\s|$)", lambda m: f"[= {m[1][:170]}]" if re.match(
                "Delet|Called|Nothing|Not|You will|There was|Left out", m[1]) else "[found]", line)
            line = re.sub(r"\s\s\d+\.\d \(You are in the middle of a move[^)]*\)", "  (reminded)", line)
            line = re.sub(r"\d+\.\d \((?:[a-z ]+): done[^)]*\)\s*", "", line)
            line = re.sub(r"\[-> body: [^\]]*\]\s*", lambda m: m[0], line)
            print("  " + line.strip()[:1300])
        elif " is told  " in line or "is told   " in line:
            print(line[:150])
        elif re.search(r"^\s+\d+\.\d\d\s+(speaks|servos|gesture|sign|moves|heard|cut off|state)\b", line):
            continue
        elif line.strip():
            print(line[:260])
