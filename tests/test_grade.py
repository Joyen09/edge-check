"""Rubric unit tests: each rule exercised by editing one field of a real Analysis."""

from __future__ import annotations

from typing import Any

import pytest
from scipy.stats import norm

from edge_check.grade import grade
from edge_check.metrics import Analysis, Config, analyze
from edge_check.synthetic import bernoulli_log

FAST = Config(n_boot=100, n_changepoint=100, n_mc=500)


@pytest.fixture(scope="module")
def base() -> Analysis:
    return analyze(bernoulli_log(300, edge=0.0, seed=7), FAST)


def variant(
    a: Analysis,
    *,
    z: float,
    n: int = 300,
    decayed: bool = False,
    minor: bool = False,
    second_half: float | None = None,
    level: str | None = None,
) -> Analysis:
    edge = a.edge.model_copy(
        update={
            "z": z,
            "edge": z * 0.025,
            "n": n,
            "p_greater_normal": float(norm.sf(z)),
            "p_less_normal": float(norm.cdf(z)),
            "p_greater_mc": None,
            "p_less_mc": None,
        }
    )
    assert a.decay is not None
    dec_upd: dict[str, Any] = {"decayed": decayed, "minor_decay": minor}
    if second_half is not None:
        dec_upd["second_half_edge"] = second_half
    sample = a.sample.model_copy(update={"n": n, "level": level})
    return a.model_copy(
        update={"edge": edge, "decay": a.decay.model_copy(update=dec_upd), "sample": sample}
    )


@pytest.mark.parametrize(
    ("kw", "letter"),
    [
        ({"z": 3.0}, "A"),
        ({"z": 3.0, "n": 60, "level": "small"}, "B"),
        ({"z": 3.0, "minor": True}, "B"),
        ({"z": 3.0, "n": 20, "level": "insufficient"}, "C"),
        ({"z": 3.0, "decayed": True, "second_half": 0.02}, "C"),
        ({"z": 3.0, "decayed": True, "second_half": -0.02}, "F"),
        ({"z": 1.3}, "C"),
        ({"z": 0.5}, "D"),
        ({"z": -0.9}, "D"),
        ({"z": -1.4}, "D"),
        ({"z": -2.0}, "F"),
        ({"z": -0.5, "decayed": True, "second_half": -0.05}, "F"),  # decayed, recent edge < 0
        ({"z": 1.3, "decayed": True, "second_half": -0.05}, "F"),  # positive overall, now < 0
        ({"z": 0.5, "decayed": True, "second_half": 0.01}, "D"),  # decayed, recent still >= 0
        ({"z": 1.3, "decayed": True, "second_half": 0.01}, "C"),
    ],
)
def test_rubric(base: Analysis, kw: dict[str, Any], letter: str) -> None:
    g = grade(variant(base, **kw))
    assert g.letter == letter
    assert 1 <= len(g.reasons) <= 3
    assert g.verdict


def test_every_grade_has_two_reasons_when_possible(base: Analysis) -> None:
    for kw in ({"z": 3.0}, {"z": 0.5}, {"z": -0.5, "decayed": True, "second_half": -0.05}):
        assert len(grade(variant(base, **kw)).reasons) >= 2  # type: ignore[arg-type]
