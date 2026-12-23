"""Print the rows of an eval log that match full: paired sign test vs full p >= 0.05, or ahead of full.
  python protocol/sweep_match.py log ROW1 ROW2 ...  -> exit 0 if all given rows match"""
import re, sys
txt = open(sys.argv[1]).read(); ok = True
for r in sys.argv[2:]:
    m = re.search(rf"^\s*{r}\s.*vs full: (\d+):(\d+) p=([0-9.e+-]+)", txt, re.M)
    good = bool(m) and (float(m.group(3)) >= 0.05 or int(m.group(2)) > int(m.group(1)))
    print(r, "match" if good else "below", m.group(0).split("vs full:")[1].strip() if m else "missing"); ok &= good
sys.exit(0 if ok else 1)
