"""Licence report for the new-plan code (CLAUDE.md: keep a dependency licence register).

Collects the third-party imports of digitaltrack.bodyscan and the modules it uses, follows each distribution's
requirements, and prints the declared licence and the licence files found in the installed metadata.
D = imported directly, T = pulled in by a dependency. Run from backend/: .venv/Scripts/python tools/licence_report.py
Declared metadata is a starting point; the register (docs/licence_register.md) records what was read and checked.
"""
import ast, sys, re, json, importlib.metadata as md
from pathlib import Path
src = Path("src/digitaltrack")
mods = [*src.glob("bodyscan/*.py"), src/"rgbd/stray.py", src/"rgbd/track.py", src/"rgbd/views.py", src/"api/readings.py",
        src/"api/readings_import.py", src/"validation/stats.py", src/"dataset/loader.py", src/"cli.py"]
tops = set()
for m in mods:
    for n in ast.walk(ast.parse(m.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import): tops |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module: tops.add(n.module.split(".")[0])
pd = md.packages_distributions()
dists = {d for t in tops for d in pd.get(t, [])}
seen, todo = {}, list(dists)
while todo:
    d = todo.pop()
    k = d.lower().replace("_", "-")
    if k in seen: continue
    try: dist = md.distribution(d)
    except md.PackageNotFoundError: continue
    seen[k] = dist
    for r in dist.requires or []:
        if "extra ==" in r: continue
        todo.append(re.split(r"[ ;<>=!~\[(]", r, 1)[0])
direct = {d.lower().replace("_", "-") for d in dists}
for k, dist in sorted(seen.items()):
    m = dist.metadata
    lic = m.get("License-Expression") or (m.get("License") or "").split("\n")[0][:60]
    cls = [c.split("::")[-1].strip() for c in m.get_all("Classifier") or [] if c.startswith("License")]
    files = [str(f) for f in (dist.files or []) if re.search(r"(LICEN[CS]E|COPYING|NOTICE)", str(f), re.I)][:3]
    print(f"{'D' if k in direct else 'T'} {k:28s} {dist.version:12s} | {lic!s:40.40s} | {'; '.join(cls)[:60]} | {files}")
print("stdlib/other tops:", sorted(t for t in tops if t not in pd))
