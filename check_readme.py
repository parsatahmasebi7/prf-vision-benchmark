"""
Verify the README's sourcing convention mechanically.

The README claims that every substantive statement carries one of four tags:
  [M: ...]  a measurement, naming the results file it was written to
  [L: ...]  a literature or documentation source
  [C: ...]  a statement about this repository's own code
  [I]       an inference, judgement, or statement of intent

That claim is only worth something if it can be checked. This script checks it.

Hard checks (failure exits non-zero):
  1. Every results file named in an [M: ...] tag exists on disk.
  2. Every source file named in a [C: ...] tag exists on disk.
  3. Every `backticked_symbol` named alongside a source file in a [C: ...] tag
     appears in that file.
  4. Every prose paragraph outside the exempt sections carries at least one tag.
  5. The "Inferences and judgements" list is at least as long as the number of
     [I] markers in the body.
  6. Every third-party module imported anywhere in the repo is in
     requirements.txt.

Soft check (reported, does not fail):
  7. Numbers quoted in a section whose [M: ...] tag names a JSON file are looked
     up in that JSON. Anything not found is listed so it can be eyeballed —
     derived quantities (ratios, differences, counts) legitimately will not be
     found, but a stale figure will show up here too.

Usage:
    python check_readme.py [README.md]
"""
import os
import re
import json
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

TAG_RE = re.compile(r"\[([MLC]):\s*(.*?)\]|\[(I)\]", re.S)
FILE_RE = re.compile(r"[\w./-]+\.(?:json|png|py|md|txt|cff)")
SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")
NUM_RE = re.compile(r"(?<![\w.])\d+\.\d+(?![\w])")
IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)

LOCAL = {"prf_model", "prf_fast"}

# Standard-library modules must not appear in requirements.txt. Rather than
# maintaining a hand-written list -- an earlier version of this script wrongly
# flagged `statistics` as a missing dependency -- ask the interpreter.
try:                                    # Python 3.10+
    STDLIB = set(sys.stdlib_module_names) | {"__future__"}
except AttributeError:                  # older interpreters
    STDLIB = {"os", "re", "sys", "json", "glob", "time", "argparse", "platform",
              "__future__", "math", "itertools", "collections", "pathlib",
              "statistics", "typing", "dataclasses", "functools", "warnings",
              "subprocess", "shutil", "tempfile", "datetime", "csv", "random"}

EXEMPT_HEADINGS = {"Sourcing convention", "Layout", "Running it", "References",
                   "Inferences and judgements"}

# which script writes which results file, for a useful error message
PRODUCER = {
    "benchmark.json": "experiments/00_benchmark_fitter.py",
    "synthetic_recovery": "experiments/01_synthetic_recovery.py",
    "real_fit_": "experiments/03_fit_real.py",
    "runcount_": "experiments/04_runcount_experiment.py",
    "hrf_sensitivity_": "experiments/05_hrf_sensitivity.py",
    "hrf_fit_": "experiments/07_fit_hrf.py",
    "multisubject.json": "experiments/06_multisubject.py",
}


def producer_of(fname):
    for key, script in PRODUCER.items():
        if fname.startswith(key) or fname == key:
            return script
    return None


def load(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def resolve(name):
    for cand in (name, os.path.join("results", name),
                 os.path.join("experiments", name), os.path.join("src", name)):
        if os.path.exists(os.path.join(ROOT, cand)):
            return cand
    return None


def json_numbers(path):
    """All numeric values in a JSON file, as 3-dp strings."""
    out = set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            out.add(f"{float(o):.3f}")
            out.add(f"{float(o):.2f}")
            out.add(str(o))
    try:
        walk(json.load(open(os.path.join(ROOT, path), encoding="utf-8")))
    except Exception:
        pass
    return out


def check(path):
    text = load(path)
    problems, notes, soft = [], [], []

    # ---- 1, 2, 3 ----------------------------------------------------------
    for m in TAG_RE.finditer(text):
        kind = m.group(1) or m.group(3)
        body = (m.group(2) or "").strip()
        if kind in ("I", "L") or not body or body == "file":
            continue
        files = FILE_RE.findall(body)
        if kind == "M" and not files:
            continue
        for fname in files:
            got = resolve(fname)
            if got is None:
                who = producer_of(os.path.basename(fname))
                extra = f" — produced by {who}, not yet run here" if who else ""
                problems.append(f"[{kind}] missing file: {fname}{extra}")
                continue
            if kind == "C":
                content = load(os.path.join(ROOT, got))
                for sym in SYMBOL_RE.findall(body):
                    if sym not in content:
                        problems.append(f"[C] {got} does not contain `{sym}`")

    # ---- 3b: [L] keys must be declared in SOURCES.md, and all must be used --
    src_path = os.path.join(ROOT, "SOURCES.md")
    if not os.path.exists(src_path):
        problems.append("SOURCES.md is missing; [L] tags cannot be checked")
    else:
        declared = set(re.findall(r"^##\s+`([^`]+)`", load(src_path), re.M))
        used = set()
        for m in TAG_RE.finditer(text):
            if (m.group(1) or "") != "L":
                continue
            body = (m.group(2) or "").strip()
            if body == "key":                     # the convention's own example
                continue
            key = re.split(r"[ ,;]", body, 1)[0].strip()
            used.add(key)
            if key not in declared:
                problems.append(
                    f"[L] cites '{key}', which is not an entry in SOURCES.md")
        notes.append(f"source keys declared: {len(declared)}, used: {len(used)}")
        for key in sorted(declared - used):
            problems.append(
                f"SOURCES.md declares '{key}' but no [L] tag cites it")

    # ---- 4: untagged prose -------------------------------------------------
    heading, in_code = "", False
    for block in text.split("\n\n"):
        stripped = block.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            continue
        if stripped.count("```") % 2 == 1:
            in_code = not in_code
            continue
        if in_code or stripped.startswith("```") or heading in EXEMPT_HEADINGS:
            continue
        lines = [ln for ln in stripped.splitlines() if ln.strip()]
        if all(ln.lstrip().startswith("|") for ln in lines):
            continue
        if set(stripped) <= set("-"):
            continue
        # Badge rows are images linking to the thing they assert; the claim
        # itself is made in the tagged sentence beneath them.
        if all(ln.lstrip().startswith("[![") for ln in lines):
            continue
        if not TAG_RE.search(stripped):
            problems.append(
                f"untagged paragraph under '{heading}': "
                f"{' '.join(stripped.split())[:90]}...")

    # ---- 5: [I] accounting -------------------------------------------------
    after_convention = text.split("---", 1)[-1]
    body_only = after_convention.split("## Inferences and judgements", 1)[0]
    body_i = len(re.findall(r"\*\*\[I\]\*\*", body_only))
    tail = text.split("## Inferences and judgements", 1)
    listed = len(re.findall(r"^\s*\d+[a-z]?\.\s", tail[1], re.M)) if len(tail) > 1 else 0
    notes.append(f"[I] markers in body: {body_i}; entries in the list: {listed}")
    if listed < body_i:
        problems.append(f"inference list has {listed} entries for {body_i} markers")

    # ---- 6: requirements cover the imports ---------------------------------
    reqs = ""
    if os.path.exists(os.path.join(ROOT, "requirements.txt")):
        reqs = load(os.path.join(ROOT, "requirements.txt")).lower()
    imported = set()
    for dirpath, _, files in os.walk(ROOT):
        if "__pycache__" in dirpath or ".venv" in dirpath:
            continue
        for f in files:
            if f.endswith(".py"):
                for mod in IMPORT_RE.findall(load(os.path.join(dirpath, f))):
                    imported.add(mod)
    third_party = sorted(imported - STDLIB - LOCAL)
    notes.append(f"third-party imports found: {', '.join(third_party) or 'none'}")
    for mod in third_party:
        if mod.lower() not in reqs:
            problems.append(f"{mod} is imported but not in requirements.txt")

    # ---- 7: table numbers vs the JSON they are attributed to ---------------
    # Restricted to markdown table cells: those are the reported measurements.
    # Prose contains DOIs, version numbers and derived ratios, which would
    # produce noise rather than signal.
    for sec in re.split(r"\n## ", text):
        jsons = {f for f in FILE_RE.findall(sec) if f.endswith(".json")}
        present = [p for p in (resolve(j) for j in jsons) if p]
        if not present:
            continue
        known = set()
        for p in present:
            known |= json_numbers(p)
        if not known:
            continue                      # placeholder or unreadable json
        title = sec.split("\n", 1)[0][:48]
        # Skip the first column: it holds row labels (run counts, HRF settings),
        # which are parameters of the experiment rather than results.
        table_cells = []
        for line in sec.splitlines():
            if line.lstrip().startswith("|") and not set(line) <= set("|- :"):
                cells = [c for c in line.split("|") if c.strip()]
                for cell in cells[1:]:
                    table_cells += NUM_RE.findall(cell)
        for num in sorted(set(table_cells)):
            if num not in known and f"{float(num):.3f}" not in known:
                soft.append(f"{title!r}: table value {num} not found in "
                            f"{', '.join(os.path.basename(p) for p in present)}")

    return problems, notes, soft


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "README.md")
    problems, notes, soft = check(target)

    for n in notes:
        print(f"note   : {n}")
    if soft:
        print(f"\n{len(soft)} number(s) not found in the JSON they sit beside "
              f"(derived values are expected here):")
        for s in sorted(soft)[:40]:
            print(f"  check: {s}")
    if problems:
        print()
        for p in problems:
            print(f"PROBLEM: {p}")
        print(f"\n{len(problems)} problem(s) found.")
        sys.exit(1)
    print("\nAll hard checks passed.")
