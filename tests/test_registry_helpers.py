from _registry_helpers import (
    EXEMPT, EXPECTED_EXEMPT, EXPECTED_NEEDS_ARGUMENT, NEEDS_ARGUMENT,
)


def test_metrics_without_a_fixed_ideal_are_the_pinned_ones():
    assert EXEMPT == EXPECTED_EXEMPT


def test_metrics_that_need_an_argument_are_the_pinned_ones():
    assert NEEDS_ARGUMENT == EXPECTED_NEEDS_ARGUMENT
