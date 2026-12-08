#!/usr/bin/env python3
"""Run the local test script in selected PyFock case directories."""

import argparse
import re
import sys

from tests.regression import (
    SUITES,
    discover_cases,
    format_case_summary,
    matches,
    run_case,
    was_skipped,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="*", default=["short"])
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="glob matched against suite/directory or descriptive test name",
    )
    parser.add_argument("--update-references", action="store_true")
    parser.add_argument("--ncores", type=int)
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="print the list of cases as Markdown with links to GitHub (tests/TESTS.md)",
    )
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


GITHUB = "https://github.com/manassharma07/PyFock"
BRANCH = "main"
SUITE_TITLES = {
    "short": "Short tests (`tests/short`)",
    "long": "Long tests (`tests/long`)",
    "gpu": "GPU tests (`tests/gpu`)",
}


def markdown(cases):
    """The list of cases as Markdown: one table per suite, with links to GitHub."""
    tree = "{}/tree/{}/tests/".format(GITHUB, BRANCH)
    blob = "{}/blob/{}/tests/".format(GITHUB, BRANCH)
    lines = [
        "# List of tests",
        "",
        "Every directory test of PyFock, with links to its directory on GitHub. Each directory holds",
        "the calculation (`input.py`), the test definition (`test`) and the reference output",
        "(`output.ref.txt`); see [README.md](README.md). The last column links the PySCF script whose",
        "numbers the test checks against, where there is one.",
        "",
        "*Production settings* are the defaults: native level-3 grid, SANO initial guess, `XC_algo` 3",
        "(4 on a GPU) and `DF_algo` 12 (11 with exact exchange).",
        "",
        "Generated with `python3 tests/test all --markdown > tests/TESTS.md`; regenerate it after adding",
        "or renaming a case.",
        "",
    ]
    by_suite = {}
    for case in cases:
        by_suite.setdefault(case.suite, []).append(case)
    lines.append(
        " | ".join(
            "[{}](#{}) ({})".format(
                suite, SUITE_TITLES[suite].lower().replace(" ", "-").replace("(", "").replace(")", "")
                .replace("`", "").replace("/", ""), len(found)
            )
            for suite, found in by_suite.items()
        )
    )
    for suite, found in by_suite.items():
        lines += ["", "## " + SUITE_TITLES[suite], ""]
        if suite == "gpu":
            lines += [
                "Each GPU case runs its input with `use_gpu=True` and compares with the CPU run of",
                "the same input. Without CuPy these cases are reported as SKIPPED.",
                "",
            ]
        lines += ["| Case | Test | Description | PySCF reference |", "|---|---|---|---|"]
        for case in found:
            text = case.test_path.read_text(encoding="utf-8")
            scripts = sorted(set(re.findall(r"tests/pyscf_references/([\w.-]+\.py)", text)))
            pyscf = ", ".join(
                "[{}]({}pyscf_references/{})".format(name[:-3], blob, name) for name in scripts
            )
            requires = [name for name in case.metadata.get("requires", []) if name != "cupy"]
            description = str(case.metadata["description"])
            if requires:
                description += " Needs " + ", ".join("`{}`".format(name) for name in requires) + "."
            lines.append(
                "| [{name}]({tree}{suite}/{name}) | {title} | {description} | {pyscf} |".format(
                    name=case.directory.name,
                    tree=tree,
                    suite=suite,
                    title=case.name.replace("|", "\\|"),
                    description=description.replace("|", "\\|"),
                    pyscf=pyscf,
                )
            )
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    suites = list(SUITES) if "all" in args.suites else args.suites
    unknown = sorted(set(suites) - set(SUITES))
    if unknown:
        print("Unknown suites: {}".format(", ".join(unknown)), file=sys.stderr)
        return 2

    cases = [case for case in discover_cases(suites) if matches(case, args.case)]
    if not cases:
        print("No matching tests.", file=sys.stderr)
        return 2
    if args.list:
        for case in cases:
            print(format_case_summary(case))
        return 0
    if args.markdown:
        print(markdown(cases), end="")
        return 0

    failed = []
    skipped = 0
    for index, case in enumerate(cases, start=1):
        print("[{}/{}] {}".format(index, len(cases), format_case_summary(case)), flush=True)
        try:
            report_path = run_case(
                case,
                ncores_override=args.ncores,
                update_reference=args.update_references,
            )
            if was_skipped(report_path):
                skipped += 1
                status = "SKIP"
            else:
                status = "UPDATED" if args.update_references else "PASS"
            print("  {}  {}".format(status, report_path), flush=True)
        except Exception as exc:
            failed.append(case.identifier)
            print("  FAIL")
            print("  " + str(exc).replace("\n", "\n  "), flush=True)
            if args.fail_fast:
                break

    print(
        "\n{} passed/updated; {} skipped; {} failed".format(
            len(cases) - len(failed) - skipped, skipped, len(failed)
        )
    )
    for identifier in failed:
        print("  FAILED: " + identifier)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
