from pathlib import Path

import pytest

from tests.regression import discover_cases, run_case, was_skipped
from tests.run_tests import markdown


SHORT_CASES = discover_cases(("short",))
LONG_CASES = discover_cases(("long",))
GPU_CASES = discover_cases(("gpu",))


def test_regression_cases_are_complete():
    cases = SHORT_CASES + LONG_CASES + GPU_CASES
    assert cases, "no regression test directories were discovered"
    for case in cases:
        assert case.input_path.is_file()
        assert case.reference_path.is_file()
        assert case.test_path.is_file()


def test_list_of_tests_is_current():
    """tests/TESTS.md must list exactly the cases that exist."""
    listed = (Path(__file__).resolve().parent / "TESTS.md").read_text(encoding="utf-8")
    assert listed == markdown(SHORT_CASES + LONG_CASES + GPU_CASES), (
        "tests/TESTS.md is out of date: python3 tests/test all --markdown > tests/TESTS.md"
    )


def _run_and_check(case, tmp_path, pytestconfig):
    report = run_case(
        case,
        ncores_override=pytestconfig.getoption("--regression-ncores"),
        output_path=tmp_path / "output.test.txt",
        report_path=tmp_path / "test.report.txt",
    )
    if was_skipped(report):
        pytest.skip(report.read_text(encoding="utf-8").strip().splitlines()[-1])


@pytest.mark.regression
@pytest.mark.directory
@pytest.mark.parametrize("case", SHORT_CASES, ids=lambda case: case.directory.name)
def test_short_regression(case, tmp_path, pytestconfig):
    _run_and_check(case, tmp_path, pytestconfig)


@pytest.mark.regression
@pytest.mark.directory
@pytest.mark.long
@pytest.mark.parametrize("case", LONG_CASES, ids=lambda case: case.directory.name)
def test_long_regression(case, tmp_path, pytestconfig):
    _run_and_check(case, tmp_path, pytestconfig)


@pytest.mark.regression
@pytest.mark.directory
@pytest.mark.gpu
@pytest.mark.parametrize("case", GPU_CASES, ids=lambda case: case.directory.name)
def test_gpu_regression(case, tmp_path, pytestconfig):
    _run_and_check(case, tmp_path, pytestconfig)
