"""Verification helper for PyGEECSPlotter changes (quiet by design).

Usage
-----
Static checks on changed files (byte-compile, import, conventions):

    python verify.py check path/to/a.py path/to/b.py

Run a test script headless, guarding sfiles. Full output goes to a log file;
only a short summary is printed:

    python verify.py run --sfile S.txt [--sfile S2.txt] [--png-dir DIR ...]
                         [--tail 15] [--previews 1] [--preview-px 800]
                         [--out-dir DIR] -- python test.py

Printed: exit code, last --tail log lines (progress bars stripped), sfile
status (only if modified), PNG count, and --previews downscaled preview
copies (never the full-size originals). The full log and the complete PNG
list are written to --out-dir (default: <tempdir>/verify_run).

Exit code is non-zero if any check fails.
"""

import argparse
import ast
import importlib
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PACKAGE = "PyGEECSPlotter"
PROGRESS_RE = re.compile(r"(it/s\]|s/it\]|\d+%\|)")


# ---------------------------------------------------------------- check ---

def find_package_root(path):
    """Return (repo_root, dotted_module) for a file inside the package, else (None, None).

    Uses the innermost directory named PACKAGE that contains __init__.py, so
    worktrees nested inside the primary checkout resolve correctly.
    """
    path = path.resolve()
    for parent in path.parents:  # innermost first
        if parent.name == PACKAGE and (parent / "__init__.py").exists():
            rel = path.relative_to(parent.parent).with_suffix("")
            parts = list(rel.parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            return parent.parent, ".".join(parts)
    return None, None


def check_conventions(path, tree):
    problems = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = node.args
        if args.kwonlyargs and args.vararg is None:
            problems.append(
                "%s:%d: keyword-only '*' marker in def %s()" % (path, node.lineno, node.name)
            )
        if node.name == "analyze_data":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Tuple):
                    n = len(sub.value.elts)
                    if n != 3:
                        problems.append(
                            "%s:%d: analyze_data returns a %d-tuple (must be (data, results, aux))"
                            % (path, sub.lineno, n)
                        )
    return problems


def cmd_check(files):
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("TQDM_DISABLE", "1")
    failures = []
    modules = []

    for f in files:
        p = Path(f)
        if p.suffix != ".py":
            continue
        if not p.exists():
            failures.append("%s: file not found" % p)
            continue
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as e:
            failures.append("%s: compile error: %s" % (p, e.msg))
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        failures.extend(check_conventions(p, tree))
        root, module = find_package_root(p)
        if module:
            modules.append((root, module))

    for root, module in modules:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    for root, module in modules:
        try:
            importlib.import_module(module)
        except Exception as e:  # report any import-time failure
            failures.append("%s: import failed: %s: %s" % (module, type(e).__name__, e))

    n_files = len([f for f in files if f.endswith(".py")])
    if failures:
        print("FAILED (%d problem(s) in %d file(s)):" % (len(failures), n_files))
        for msg in failures:
            print("  " + msg[:300])
        return 1
    print("OK: %d file(s) compiled, %d module(s) imported, conventions clean."
          % (n_files, len(modules)))
    return 0


# ------------------------------------------------------------------ run ---

def new_pngs(dirs, since):
    found = []
    for d in dirs:
        for png in Path(d).rglob("*.png"):
            try:
                if png.stat().st_mtime >= since:
                    found.append(png)
            except OSError:
                pass
    return sorted(found)


def tail_lines(log_path, n):
    """Last n meaningful log lines, with tqdm progress output removed."""
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    lines = []
    for line in text.replace("\r", "\n").split("\n"):
        line = line.rstrip()
        if not line or PROGRESS_RE.search(line):
            continue
        lines.append(line[:300])
    return lines[-n:]


def make_preview(png, out_dir, index, max_px):
    """Write a downscaled 8-bit copy of png into out_dir. Return its path, or None."""
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        return None
    try:
        im = Image.open(str(png))
        arr = np.asarray(im)
        if arr.dtype != np.uint8:  # 12/16-bit PNGs: stretch to 8-bit
            arr = arr.astype(float)
            lo, hi = float(arr.min()), float(arr.max())
            arr = ((arr - lo) / (hi - lo if hi > lo else 1.0) * 255).astype(np.uint8)
        im = Image.fromarray(arr)
        im.thumbnail((max_px, max_px))
        out = Path(out_dir) / ("preview_%02d_%s" % (index, Path(png).name))
        im.save(str(out))
        return out
    except Exception:
        return None


def cmd_run(sfiles, png_dirs, command, tail, previews, preview_px, out_dir):
    if not command:
        print("No command given. Put it after '--'.")
        return 2

    before = {}
    for s in sfiles:
        if not os.path.exists(s):
            print("sfile not found: %s" % s)
            return 2
        before[s] = os.path.getmtime(s)

    out_dir = Path(out_dir) if out_dir else Path(tempfile.gettempdir()) / "verify_run"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"

    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["TQDM_DISABLE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    start = time.time() - 1  # tolerate coarse filesystem timestamps
    with open(str(log_path), "w", encoding="utf-8", errors="replace") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)

    status = 0
    print("--- verify.py summary ---")
    print("Command exit code: %d   (full log: %s)" % (result.returncode, log_path))
    if result.returncode != 0:
        status = 1

    for line in tail_lines(log_path, tail):
        print("  | " + line)

    modified = [s for s, t in before.items() if os.path.getmtime(s) != t]
    for s in modified:
        print("SFILE MODIFIED: %s  <-- the test wrote to a real sfile" % s)
        status = 1
    if before and not modified:
        print("sfiles unchanged (%d guarded)" % len(before))

    if png_dirs:
        pngs = new_pngs(png_dirs, start)
        list_path = out_dir / "pngs.txt"
        list_path.write_text("\n".join(str(p) for p in pngs), encoding="utf-8")
        print("PNGs written during run: %d (full list: %s)" % (len(pngs), list_path))
        if pngs and previews > 0:
            # first and last (if more than one preview is requested), de-duplicated
            picks = [pngs[0]]
            if previews > 1 and len(pngs) > 1:
                picks.append(pngs[-1])
            for i, png in enumerate(picks[:previews]):
                prev = make_preview(png, out_dir, i, preview_px)
                if prev:
                    print("Preview (downscaled, view this one only): %s" % prev)
                else:
                    print("Preview unavailable (Pillow/numpy missing or unreadable); original: %s" % png)
    return status


# ----------------------------------------------------------------- main ---

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command = []
    if "--" in argv:
        i = argv.index("--")
        argv, command = argv[:i], argv[i + 1:]

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_check = sub.add_parser("check", help="compile, import and convention-check files")
    p_check.add_argument("files", nargs="+")

    p_run = sub.add_parser("run", help="run a test command headless with sfile guards")
    p_run.add_argument("--sfile", action="append", default=[],
                       help="sfile that must not be modified (repeatable)")
    p_run.add_argument("--png-dir", action="append", default=[],
                       help="directory to scan for PNGs written during the run (repeatable)")
    p_run.add_argument("--tail", type=int, default=15,
                       help="log lines to print (default 15)")
    p_run.add_argument("--previews", type=int, default=1,
                       help="downscaled preview images to produce (default 1; 0 = none)")
    p_run.add_argument("--preview-px", type=int, default=800,
                       help="max preview edge in pixels (default 800)")
    p_run.add_argument("--out-dir", default=None,
                       help="where to put the log, PNG list and previews (default: tempdir)")

    args = parser.parse_args(argv)
    if args.mode == "check":
        return cmd_check(args.files)
    return cmd_run(args.sfile, args.png_dir, command, args.tail,
                   args.previews, args.preview_px, args.out_dir)


if __name__ == "__main__":
    sys.exit(main())