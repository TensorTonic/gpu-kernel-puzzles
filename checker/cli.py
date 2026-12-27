import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KINDS = {"cuda": "kernel.cu", "triton": "kernel.py"}
TIMEOUT = 120


def color(text, code):
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    return f"\033[{code}m{text}\033[0m"


def puzzles(kind):
    base = os.path.join(ROOT, kind)
    return sorted(d for d in os.listdir(base) if os.path.isfile(os.path.join(base, d, "tests.py")))


def metadata(kind, name):
    spec = importlib.util.spec_from_file_location("meta", os.path.join(ROOT, kind, name, "tests.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve(kind, token):
    names = puzzles(kind)
    token = token.strip("/").split("/")[-1]
    for name in names:
        if name == token or name.split("_")[0] == token.zfill(2) or name.split("_", 1)[1] == token:
            return name
    raise SystemExit(f"no {kind} puzzle matches '{token}'. Run python check.py list to see them all.")


def source_for(kind, name, solutions):
    if solutions:
        path = os.path.join(solutions, kind, name, KINDS[kind])
        return path if os.path.exists(path) else None
    return os.path.join(ROOT, kind, name, KINDS[kind])


def run(kind, name, solutions=None):
    source = source_for(kind, name, solutions)
    if source is None:
        return {"status": "skipped"}
    command = [sys.executable, "-m", "checker.run_one", kind, os.path.join(ROOT, kind, name), source, os.path.join(ROOT, ".build")]
    try:
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": f"timed out after {TIMEOUT} seconds. A thread may be waiting forever at __syncthreads, or a loop never ends."}
    marker = done.stdout.rfind("@@RESULT@@")
    if marker < 0 and done.returncode < 0:
        return {"status": "error", "message": "the kernel crashed (signal %d). It most likely read or wrote far outside an array. Check every index against the array size." % -done.returncode}
    if marker < 0:
        tail = (done.stderr or done.stdout).strip().splitlines()[-6:]
        return {"status": "error", "message": "the kernel crashed before the checker could finish:\n" + "\n".join(tail)}
    result = json.loads(done.stdout[marker + len("@@RESULT@@"):])
    result["printed"] = done.stdout[:marker].strip()
    return result


def passed(result):
    return result["status"] == "ok" and all(c["passed"] for c in result["cases"])


def untouched(kind, name):
    with open(os.path.join(ROOT, kind, name, KINDS[kind])) as handle:
        return "TODO" in handle.read()


def report(kind, name, result):
    meta = metadata(kind, name)
    print(color(f"{kind}/{name}", "1") + f"  {meta.TITLE}")
    if result.get("printed"):
        print(result["printed"])
    if result["status"] == "error":
        print("  " + color("ERROR", "31") + "  " + result["message"].replace("\n", "\n         "))
        return
    for case in result["cases"]:
        tag = color("PASS", "32") if case["passed"] else color("FAIL", "31")
        print(f"  {tag}  {case['name']}" + (color(f"   [{case['info']}]", "2") if case["passed"] else ""))
        if not case["passed"]:
            print("        " + str(case["message"]).replace("\n", "\n        "))
    good = sum(c["passed"] for c in result["cases"])
    print(f"  {good} of {len(result['cases'])} cases passed")
    if passed(result):
        print(f"  Now time it on a real GPU: {meta.SITE}?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles")


def overview(kinds, solutions):
    total = solved = 0
    for kind in kinds:
        print(color(kind.upper() if kind == "cuda" else "Triton", "1"))
        names = puzzles(kind)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda n: run(kind, n, solutions), names))
        for name, result in zip(names, results):
            if result["status"] == "skipped":
                continue
            total += 1
            if passed(result):
                solved += 1
                tag = color("PASS", "32")
            elif not solutions and untouched(kind, name):
                tag = color("TODO", "33")
            else:
                tag = color("FAIL", "31")
            print(f"  {tag}  {name:<28} {metadata(kind, name).TITLE}")
        print()
    print(f"{solved} of {total} puzzles solved")
    return solved == total


def main():
    parser = argparse.ArgumentParser(prog="check.py", description="Check your GPU kernels on the CPU. No GPU needed.")
    parser.add_argument("kind", nargs="?", help="cuda, triton, list, or a path such as triton/01_vector_add")
    parser.add_argument("puzzle", nargs="?", help="puzzle number or name, for example 01")
    parser.add_argument("--solutions", action="store_true", help="check the reference solutions instead of your files")
    options = parser.parse_args()
    solutions = None
    if options.solutions:
        solutions = os.environ.get("PUZZLE_SOLUTIONS", os.path.join(ROOT, "solutions"))
    kind, puzzle = options.kind, options.puzzle
    if kind and "/" in kind.strip("/"):
        kind, puzzle = kind.strip("/").split("/")[:2]
    if kind == "list":
        for k in KINDS:
            for name in puzzles(k):
                print(f"{k}/{name:<28} {metadata(k, name).TITLE}")
        return
    if kind is not None and kind not in KINDS:
        raise SystemExit("the first argument must be cuda, triton or list")
    if kind and puzzle:
        name = resolve(kind, puzzle)
        result = run(kind, name, solutions)
        if result["status"] == "skipped":
            raise SystemExit("this puzzle has no reference solution in the repo")
        report(kind, name, result)
        sys.exit(0 if passed(result) else 1)
    sys.exit(0 if overview([kind] if kind else list(KINDS), solutions) else 1)
