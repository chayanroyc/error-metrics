"""The python examples of the README and the docs run, and print what the page shows."""
import contextlib
import io
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
PAGES = ["README.md", "docs/usage.md", "docs/groups.md", "docs/weights.md", "docs/intervals.md", "docs/ranking.md", "docs/error-sources.md"]
OUTLINES = ("rank(candidates, observations, metrics, method=", "grouped_metrics(predictions, observations, metrics, groups, summary=",
            "get_metrics(metric_names, round_factor=None")   # the first line of a block that only lists the arguments of a function


def _blocks(text):
    """(line, language, body) of every fenced block, and (line, "heading", "") where a section starts."""
    found = re.finditer(r"^```(?P<language>\w*)\n(?P<body>.*?)^```|^#+ ", text, re.S | re.M)
    return [(text[:m.start()].count("\n") + 1, "heading" if m["language"] is None else m["language"], m["body"] or "") for m in found]


LONG = r"-?\d+\.\d{12,}(?:e-?\d+)?"   # a float with all its digits: the last ones depend on the NumPy version
NOISE = r"\d(?:\.\d+)?e-1[3-9]"   # rounding noise in place of 0: its digits depend on the machine


def _lines(text):
    return [re.sub(NOISE, "<noise>", re.sub(LONG, "<float>", line.rstrip())) for line in text.strip("\n").split("\n")]


def _long_numbers(text):
    return [float(number) for number in re.findall(LONG, text)]


def _your_data():
    """Data under the names that the short snippets of the README and one of docs/error-sources.md leave to the reader."""
    rng = np.random.default_rng(0)
    obs = 10 + 5 * np.sin(2 * np.pi * np.arange(240) / 24) + rng.normal(0, 1, 240)
    a, b = 0.9 * obs + 1 + rng.normal(0, 1, 240), obs + 2 + rng.normal(0, 1, 240)
    return {"np": np, "observations": obs, "predictions": a, "model_a": a, "model_b": b, "biased": b, "too_smooth": 0.5 * obs + 5, "shifted": np.roll(obs, 2),
            "noisy": a, "observed_map": obs.reshape(12, 20), "predicted_map": a.reshape(12, 20), "latitude": np.linspace(-60, 60, 240),
            "station": np.repeat(["A", "B", "C", "D"], 60), "obs": obs, "pred": a}


def test_every_page_with_python_examples_is_in_the_list():
    found = [p for p in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))] if "```python" in p.read_text(encoding="utf-8")]
    assert {p.relative_to(ROOT).as_posix() for p in found} == set(PAGES)


@pytest.mark.parametrize("page", PAGES)
def test_examples_run_and_print_what_the_page_shows(page, tmp_path, monkeypatch):
    text = (ROOT / page).read_text(encoding="utf-8")
    blocks = _blocks(text)
    code = "".join(body for _, language, body in blocks if language == "python")
    for module in ("matplotlib", "pandas", "xarray"):
        if re.search(rf"^\s*(import|from) {module}\b", code, re.M) or (module == "matplotlib" and "plot_" in code):
            pytest.importorskip(module)
            if module == "matplotlib":
                import matplotlib
                matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)   # some examples save a file
    tasks = text[:text.index("## Common tasks")].count("\n") if page == "README.md" else None
    names, printed = {"__name__": "docs"}, None
    if page == "docs/error-sources.md":
        names.update(_your_data())
    for line, language, body in blocks:
        if language == "heading":
            printed = None   # a text block in a later section is not the output of this example
        elif language == "python":
            if body.startswith(OUTLINES):
                continue
            if tasks is not None and line > tasks:
                names.update(_your_data())
                tasks = None
            out = io.StringIO()
            with warnings.catch_warnings(), contextlib.redirect_stdout(out):
                warnings.simplefilter("ignore")
                exec(compile(body, f"{page}, line {line}", "exec"), names)   # noqa: S102 (our own docs)
            printed = out.getvalue()
        elif language == "text" and printed and printed.strip():
            assert _lines(printed) == _lines(body), f"{page}, line {line}: the example prints something else"
            assert _long_numbers(printed) == pytest.approx(_long_numbers(body), rel=1e-12), f"{page}, line {line}"
