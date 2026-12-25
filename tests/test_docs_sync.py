import shutil
import subprocess

import pytest

from tests._scripts import docs_sync_script

ds = docs_sync_script()

OLD = '''
LIMIT = 1

def keep(x):
    """Doc."""
    return x

def gone(x):
    return x

def tweak(x):
    return x + 1

def only_doc(x):
    """Old doc."""
    return x

def _hidden(x):
    return x

class Box:
    def run(self):
        return 1
'''

NEW = '''
LIMIT = 2

def keep(x):
    """Doc."""
    return x

def fresh(x):
    return x

def tweak(x):
    return x + 2

def only_doc(x):
    """New doc."""
    return x

def _hidden(x):
    return x * 2

def _extra():
    pass

class Box:
    def run(self):
        return 1

    def walk(self):
        return 2
'''


def test_diff_entities_detects_each_kind():
    changes, private = ds.diff_entities(OLD, NEW)
    assert dict(changes) == {
        "LIMIT": "changed",
        "gone": "removed",
        "fresh": "new",
        "tweak": "changed",
        "only_doc": "docstring changed",
        "Box.walk": "new",
    }
    assert private == 2


def test_unchanged_source_has_no_changes():
    assert ds.diff_entities(OLD, OLD) == ([], 0)


def test_missing_old_file_means_all_new():
    changes, _ = ds.diff_entities(None, "def a():\n    pass\n\nX = 1\n")
    assert dict(changes) == {"a": "new", "X": "new"}


def test_removed_file_means_all_removed():
    changes, _ = ds.diff_entities("def a():\n    pass\n", None)
    assert changes == [("a", "removed")]


def test_class_change_ignores_method_bodies():
    old = "class A:\n    def m(self):\n        return 1\n"
    new = "class A:\n    def m(self):\n        return 2\n"
    changes, _ = ds.diff_entities(old, new)
    assert changes == [("A.m", "changed")]


def test_private_names_are_counted_not_listed():
    changes, private = ds.diff_entities("", "def _a():\n    pass\n_B = 1\n")
    assert changes == []
    assert private == 2


def test_find_mentions_matches_whole_words_only(tmp_path):
    doc = tmp_path / "README.md"
    doc.write_text("Use MAE here.\nMAEdecomposition is another.\nxMAE no.\nmae lower.\nMAE, again\n")
    hits = ds.find_mentions(["MAE"], [doc], tmp_path)
    assert hits == ["README.md:1", "README.md:5"]


def test_doc_files_skip_generated_and_research(tmp_path):
    (tmp_path / "docs" / "research").mkdir(parents=True)
    for name in ("README.md", "CHANGELOG.md", "docs/a.md", "docs/metric-audit.md",
                 "docs/metric-taxonomy.md", "docs/metric-audit-findings.md",
                 "docs/research/r.md"):
        (tmp_path / name).write_text("x")
    names = sorted(p.relative_to(tmp_path).as_posix() for p in ds.doc_files(tmp_path))
    assert names == ["CHANGELOG.md", "README.md", "docs/a.md"]


def _git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   cwd=root, check=True, capture_output=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_end_to_end_in_temporary_repo(tmp_path, capsys):
    (tmp_path / "error_metrics").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "error_metrics" / "m.py").write_text("def old():\n    return 1\n")
    (tmp_path / "README.md").write_text("Call old() first.\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "one")
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True,
                          text=True, check=True).stdout.strip()
    (tmp_path / "docs" / ".last-checked").write_text(base + "\n")

    assert ds.main(["status"], root=tmp_path) == 0
    assert "no code changes since" in capsys.readouterr().out
    assert ds.main(["status", "--check"], root=tmp_path) == 0

    (tmp_path / "error_metrics" / "m.py").write_text(
        "def old():\n    return 2\n\ndef brand_new():\n    return 3\n")
    _git(tmp_path, "commit", "-qam", "two")

    assert ds.main(["status"], root=tmp_path) == 0
    out = capsys.readouterr().out
    assert "(1 commits)" in out
    assert "old (changed)" in out and "brand_new (new)" in out
    assert "old: README.md:1" in out
    assert "Not mentioned in any doc: brand_new" in out
    assert ds.main(["status", "--check"], root=tmp_path) == 1
    assert ds.main(["status", "--check", "--since", "HEAD"], root=tmp_path) == 0

    assert ds.main(["status", "--since", "nope"], root=tmp_path) == 2

    (tmp_path / "README.md").write_text("dirty\n")
    assert ds.main(["mark"], root=tmp_path) == 1
    assert (tmp_path / "docs" / ".last-checked").read_text().strip() == base
    assert ds.main(["mark", "--force"], root=tmp_path) == 0
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True,
                          text=True, check=True).stdout.strip()
    assert (tmp_path / "docs" / ".last-checked").read_text().strip() == head


CORE_BEFORE = '''
LIMIT = 1

class ErrorMetrics:
    x = 1

    def mae(self):
        return 1

    def rmse(self):
        return 2
'''

MIXIN_AFTER = '''
class _Mixin:
    def mae(self):
        return 1

    def rmse(self):
        return 3
'''

CORE_AFTER = '''
from ._metrics import _Mixin

class ErrorMetrics(_Mixin):
    x = 1
'''


def test_method_moved_into_mixin_unchanged_is_not_reported_and_changed_one_is():
    changes, _, moved = ds.diff_packages(
        {"core.py": CORE_BEFORE},
        {"core.py": CORE_AFTER, "_metrics/a.py": MIXIN_AFTER + "\nLIMIT = 1\n"})
    assert changes == [("ErrorMetrics.rmse", "changed")]
    assert moved == 2  # mae and LIMIT


def test_constant_moved_between_modules_is_not_reported():
    changes, private, moved = ds.diff_packages(
        {"a.py": "LIMIT = 1\n"}, {"b.py": "LIMIT = 1\n"})
    assert (changes, private, moved) == ([], 0, 1)


def test_moved_with_docstring_change_is_reported():
    old = {"a.py": 'def f():\n    """One."""\n    return 1\n'}
    new = {"b.py": 'def f():\n    """Two."""\n    return 1\n'}
    changes, _, _ = ds.diff_packages(old, new)
    assert changes == [("f", "docstring changed")]


def test_base_list_change_of_error_metrics_is_not_a_change():
    changes, _, _ = ds.diff_packages(
        {"core.py": "class ErrorMetrics:\n    x = 1\n"},
        {"core.py": "class _M:\n    pass\n\nclass ErrorMetrics(_M):\n    x = 1\n"})
    assert changes == []


def test_private_module_name_is_public_only_if_a_public_module_exports_it():
    old = {"core.py": "from ._h import shown\n"}
    new = {"core.py": "from ._h import shown\n",
           "_h.py": "def shown():\n    pass\n\ndef hidden():\n    pass\n\nHIDDEN_K = 1\n"}
    changes, private, _ = ds.diff_packages(old, new)
    assert changes == [("shown", "new")]
    assert private == 2


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_status_check_ignores_changes_to_private_names(tmp_path):
    (tmp_path / "error_metrics").mkdir()
    (tmp_path / "error_metrics" / "m.py").write_text("def _hidden():\n    return 1\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "one")
    (tmp_path / "error_metrics" / "m.py").write_text("def _hidden():\n    return 2\n")
    _git(tmp_path, "commit", "-qam", "two")
    assert ds.main(["status", "--check", "--since", "HEAD~1"], root=tmp_path) == 0
