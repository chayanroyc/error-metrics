#!/usr/bin/env python3
"""Report which hand-written docs may need updates after code changes.

    python scripts/docs_sync.py status [--since COMMIT] [--check]
    python scripts/docs_sync.py mark [--force]

`status --check` exits with 1 when a public name changed after the commit. The script never
edits a doc. `mark` only writes docs/.last-checked.
"""

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
MARKER = "docs/.last-checked"
CODE_DIR = "error_metrics"
GENERATED_DOCS = {"metric-audit.md", "metric-audit-findings.md", "metric-taxonomy.md"}
WATCHED = [CODE_DIR, "README.md", "CONTRIBUTING.md", "CHANGELOG.md", "docs"]


class UsageError(Exception):
    pass


def git(root: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise UsageError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout if result.returncode == 0 else ""


def resolve_commit(root: Path, ref: str) -> str:
    out = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                         cwd=root, capture_output=True, text=True)
    if out.returncode != 0:
        raise UsageError(f"not a commit: {ref}")
    return out.stdout.strip()


# ---------------------------------------------------------------- AST diff

OWNER_CLASS = "ErrorMetrics"
MODULE_LEVEL = "module level"


def _is_public(name: str) -> bool:
    return not name.startswith("_")


def _split_docstring(body: list) -> Tuple[list, bool]:
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        return body[1:], True
    return body, False


def _dump(nodes) -> str:
    return "|".join(ast.dump(n) for n in nodes)


def _fingerprints(node, ignore_bases: bool = False) -> Tuple[str, str]:
    """Return (dump without docstring, docstring text) of a def, class, or assignment."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        body, _ = _split_docstring(node.body)
        ret = ast.dump(node.returns) if node.returns else ""
        doc = ast.get_docstring(node, clean=False) or ""
        return (f"{node.name}|{ast.dump(node.args)}|{_dump(node.decorator_list)}|{ret}|"
                f"{_dump(body)}"), doc
    if isinstance(node, ast.ClassDef):
        body, _ = _split_docstring(node.body)
        rest = [n for n in body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        bases = "" if ignore_bases else _dump(node.bases) + _dump(node.keywords)
        doc = ast.get_docstring(node, clean=False) or ""
        return f"{node.name}|{bases}|{_dump(node.decorator_list)}|{_dump(rest)}", doc
    return ast.dump(node), ""


def _assigned_names(node) -> List[str]:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return [t.id for t in targets if isinstance(t, ast.Name)]


def _parse_all(sources: Dict[str, str]) -> Dict[str, ast.Module]:
    trees = {}
    for path, text in sources.items():
        try:
            trees[path] = ast.parse(text)
        except SyntaxError:
            print(f"warning: skipped {path}: syntax error", file=sys.stderr)
            continue
    return trees


def mixin_names(trees: Dict[str, ast.Module]) -> set:
    """Names of the classes in the bases of ErrorMetrics."""
    names = set()
    for tree in trees.values():
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == OWNER_CLASS:
                for base in node.bases:
                    if isinstance(base, ast.Name):
                        names.add(base.id)
                    elif isinstance(base, ast.Attribute):
                        names.add(base.attr)
    return names


PUBLIC_MODULES = {"__init__.py", "core.py", "ranking.py", "diagnose.py", "plotting.py"}


def is_private_module(path: str) -> bool:
    """True for a file or directory name that starts with "_" (except __init__.py)."""
    parts = Path(path).parts
    return any(part.startswith("_") and part != "__init__.py" for part in parts)


def exported_names(trees: Dict[str, ast.Module]) -> set:
    """Names that the public modules export.

    A module with `__all__` exports the names in it. A module without `__all__`
    exports every name it imports or assigns at top level.
    """
    names = set()
    for path, tree in trees.items():
        if is_private_module(path) or Path(path).name not in PUBLIC_MODULES:
            continue
        declared, found = None, set()
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                found.update((a.asname or a.name).split(".")[0] for a in node.names)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                assigned = _assigned_names(node)
                if "__all__" in assigned and isinstance(node.value, (ast.List, ast.Tuple)):
                    declared = {e.value for e in node.value.elts if isinstance(e, ast.Constant)}
                found.update(assigned)
        names |= declared if declared is not None else found
    return names


Entry = Tuple[str, str, str]  # (fingerprint, docstring, module path)


def collect_package(trees: Dict[str, ast.Module], mixins: set, exported: set = frozenset()):
    """Return (public, private): key -> sorted list of (fingerprint, docstring, path).

    Keys ignore the module. Methods of ErrorMetrics and of its mixin classes are keyed
    "ErrorMetrics.<name>". Other keys are "func", "Class", "Class.method", "CONSTANT".
    A name defined in a private module counts as private unless `exported` holds it.
    """
    public: Dict[str, List[Entry]] = {}
    private: Dict[str, List[Entry]] = {}

    def add(key: str, node, path: str, is_private: bool, ignore_bases: bool = False) -> None:
        fp, doc = _fingerprints(node, ignore_bases)
        (private if is_private else public).setdefault(key, []).append((fp, doc, path))

    for path, tree in trees.items():
        private_module = is_private_module(path)

        def hidden_name(name: str) -> bool:
            return not _is_public(name) or (private_module and name not in exported)

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(node.name, node, path, hidden_name(node.name))
            elif isinstance(node, ast.ClassDef):
                is_mixin = node.name in mixins
                owner = OWNER_CLASS if is_mixin else node.name
                if not is_mixin:
                    add(node.name, node, path, hidden_name(node.name),
                        ignore_bases=node.name == OWNER_CLASS)
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        hidden = (not _is_public(sub.name)
                                  or (not is_mixin and hidden_name(node.name)))
                        add(f"{owner}.{sub.name}", sub, path, hidden)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for name in _assigned_names(node):
                    add(name, node, path, hidden_name(name))
    for table in (public, private):
        for key in table:
            table[key].sort()
    return public, private


def _compare(old: Dict[str, List[Entry]], new: Dict[str, List[Entry]]):
    """Return (changes, moved_count). Changes are (key, kind) pairs."""
    changes, moved = [], 0
    for key in sorted(set(old) | set(new)):
        if key not in old:
            changes.append((key, "new"))
        elif key not in new:
            changes.append((key, "removed"))
        else:
            old_fp = sorted(e[0] for e in old[key])
            new_fp = sorted(e[0] for e in new[key])
            if old_fp != new_fp:
                changes.append((key, "changed"))
            elif sorted(e[1] for e in old[key]) != sorted(e[1] for e in new[key]):
                changes.append((key, "docstring changed"))
            elif sorted(e[2] for e in old[key]) != sorted(e[2] for e in new[key]):
                moved += 1
    return changes, moved


def diff_packages(old_sources: Dict[str, str], new_sources: Dict[str, str]):
    """Compare two snapshots of a package, given as {path: source}.

    Return (changes, private_change_count, moved_count). Each change is (key, kind),
    where kind is new, changed, docstring changed, or removed. A definition that moved
    between modules without any change is not a change.
    """
    old_trees, new_trees = _parse_all(old_sources), _parse_all(new_sources)
    mixins = mixin_names(old_trees) | mixin_names(new_trees)
    exported = exported_names(old_trees) | exported_names(new_trees)
    old_pub, old_priv = collect_package(old_trees, mixins, exported)
    new_pub, new_priv = collect_package(new_trees, mixins, exported)
    changes, moved = _compare(old_pub, new_pub)
    private_changes, _ = _compare(old_priv, new_priv)
    return changes, len(private_changes), moved


def diff_entities(old_src: Optional[str], new_src: Optional[str]):
    """Single-file form of diff_packages. Return (changes, private_change_count)."""
    old = {"m.py": old_src} if old_src is not None else {}
    new = {"m.py": new_src} if new_src is not None else {}
    changes, private, _ = diff_packages(old, new)
    return changes, private


# ---------------------------------------------------------------- doc search

def doc_files(root: Path) -> List[Path]:
    files = [root / n for n in ("README.md", "CONTRIBUTING.md", "CHANGELOG.md")]
    files += sorted(p for p in (root / "docs").glob("*.md") if p.name not in GENERATED_DOCS)
    return [p for p in files if p.is_file()]


def find_mentions(terms: List[str], files: List[Path], root: Path) -> List[str]:
    """Return "relative/path:line" for each line that holds any term as a whole word."""
    pattern = re.compile("|".join(rf"(?<!\w){re.escape(t)}(?!\w)" for t in terms))
    hits = []
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for number, line in enumerate(lines, 1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(root).as_posix()}:{number}")
    return hits


# ---------------------------------------------------------------- registry

def registry_abbreviations(root: Path) -> Dict[str, str]:
    """Map metric method name to abbreviation. Empty if the package cannot be imported."""
    try:
        sys.path.insert(0, str(root))
        from error_metrics import MetricRegistry  # type: ignore
        return {info.function.__name__: info.abbreviation
                for info in MetricRegistry.get_all_metrics().values()}
    except Exception:
        return {}
    finally:
        if sys.path and sys.path[0] == str(root):
            sys.path.pop(0)


# ---------------------------------------------------------------- commands

def _package_sources(root: Path, ref: str) -> Dict[str, str]:
    names = git(root, "ls-tree", "-r", "--name-only", ref, "--", f"{CODE_DIR}/").splitlines()
    sources = {}
    for name in names:
        if name.endswith(".py"):
            out = subprocess.run(["git", "show", f"{ref}:{name}"], cwd=root,
                                 capture_output=True, text=True)
            if out.returncode == 0:
                sources[name] = out.stdout
    return sources


def _display(key: str, abbreviations: Dict[str, str]) -> Tuple[str, str, List[str]]:
    """Return (owner group, label stem, doc search terms) for a key."""
    if key.startswith(OWNER_CLASS + "."):
        bare = key.split(".", 1)[1]
        abbr = abbreviations.get(bare)
        return OWNER_CLASS, bare, [bare] + ([abbr] if abbr else [])
    if "." in key:
        owner, bare = key.split(".", 1)
        return owner, bare, [bare]
    return MODULE_LEVEL, key, [key]


def build_report(root: Path, base: str, abbreviations: Optional[Dict[str, str]] = None) -> Tuple[str, bool]:
    """Return (report, True when a public name changed after the commit ``base``)."""
    full = resolve_commit(root, base)
    short = full[:7]
    commits = git(root, "log", "--oneline", f"{full}..HEAD").splitlines()
    dirty = git(root, "status", "--porcelain", "--", f"{CODE_DIR}/").strip()
    note = ("\nNote: uncommitted changes under error_metrics/ are not in this report."
            if dirty else "")
    changes, private, moved = diff_packages(_package_sources(root, full),
                                            _package_sources(root, "HEAD"))
    if not changes and not private and not moved:
        return f"Docs checked at {short}; no code changes since.{note}", False

    if abbreviations is None:
        abbreviations = registry_abbreviations(root)
    lines = [f"Code changed since {short} ({len(commits)} commits):"]
    groups: Dict[str, List[str]] = {}
    searches: Dict[str, List[str]] = {}
    for key, kind in changes:
        owner, stem, terms = _display(key, abbreviations)
        abbr = terms[1] if len(terms) > 1 else None
        label = f"{stem} ({kind}, {abbr})" if abbr else f"{stem} ({kind})"
        groups.setdefault(owner, []).append(label)
        searches[key if owner == MODULE_LEVEL else f"{owner}.{stem}"] = terms
    for owner in sorted(groups, key=lambda o: (o == MODULE_LEVEL, o != OWNER_CLASS, o)):
        lines.append(f"  {owner}: " + ", ".join(groups[owner]))
    lines.append(f"  {moved} definitions moved without change; +{private} private changes")

    files = doc_files(root)
    mentioned, missing = [], []
    for name, terms in searches.items():
        hits = find_mentions(terms, files, root)
        (mentioned if hits else missing).append((name, terms, hits))
    if mentioned:
        lines.append("Docs that mention these names:")
        for name, terms, hits in mentioned:
            label = terms[-1] if len(terms) > 1 else name
            lines.append(f"  {label}: " + ", ".join(hits))
    if missing:
        lines.append("Not mentioned in any doc: " + ", ".join(n for n, _, _ in missing))
    return "\n".join(lines) + note, bool(changes)


def cmd_status(root: Path, since: Optional[str], check: bool = False) -> int:
    if since is None:
        marker = root / MARKER
        if not marker.is_file():
            raise UsageError(f"{MARKER} is missing; pass --since COMMIT")
        since = marker.read_text(encoding="utf-8").strip()
    report, changed = build_report(root, since)
    print(report)
    return 1 if check and changed else 0


def cmd_mark(root: Path, force: bool) -> int:
    dirty = [line for line in git(root, "status", "--porcelain", "--", *WATCHED).splitlines()
             if not line.endswith(MARKER)]
    if dirty:
        print("Warning: uncommitted changes under code or docs:", file=sys.stderr)
        for line in dirty:
            print(f"  {line}", file=sys.stderr)
        if not force:
            print("Commit them first, or pass --force to write the marker anyway.",
                  file=sys.stderr)
            return 1
    head = git(root, "rev-parse", "HEAD").strip()
    (root / MARKER).write_text(head + "\n", encoding="utf-8")
    print(f"{MARKER} now holds {head[:7]}")
    return 0


def main(argv=None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    status = sub.add_parser("status", help="report code changes and the docs that mention them")
    status.add_argument("--since", help="base commit (default: the hash in docs/.last-checked)")
    status.add_argument("--check", action="store_true",
                        help="exit with 1 when a public name changed after the base commit")
    mark = sub.add_parser("mark", help="record HEAD as the last commit the docs were checked against")
    mark.add_argument("--force", action="store_true",
                      help="write even if the working tree has uncommitted changes")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "status":
            return cmd_status(root, args.since, args.check)
        return cmd_mark(root, args.force)
    except UsageError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
