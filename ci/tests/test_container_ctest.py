# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the CTest driver on disposable metadata fixtures, not radar operators.

Run with `python -m unittest discover -s ci/tests -v`. Requires cmake, ctest,
and Ninja on PATH; no GPU suite is replaced or skipped by these checks.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

DRIVER = Path(__file__).resolve().parents[1] / "container.ctest"
CTEST = os.environ.get("RADAR_CTEST_BIN", "ctest")


class ContainerCTestContract(unittest.TestCase):
    def run_dashboard(
        self,
        extra_args=(),
        *,
        empty=False,
        fail_configure=False,
        fail_test=False,
        expect_python=None,
    ):
        with tempfile.TemporaryDirectory(prefix="radar-ctest-contract-") as directory:
            root = Path(directory)
            (root / "ci").mkdir()
            shutil.copy2(DRIVER, root / "ci/container.ctest")
            cmake = [
                "cmake_minimum_required(VERSION 3.24)",
                "project(RadarCIFixture LANGUAGES NONE)",
                "enable_testing()",
                'option(HOLOSCAN_RADAR_TEST_PACKAGING "Artifact coverage fixture" OFF)',
                'option(HOLOSCAN_RADAR_TEST_APP_BUILDS "Application coverage fixture" OFF)',
            ]
            if expect_python is not None:
                python_mismatch = ("NOT " if expect_python else "") + "HOLOSCAN_RADAR_BUILD_PYTHON"
                cmake.extend(
                    [
                        f'if(NOT CMAKE_PREFIX_PATH STREQUAL "/usr" OR {python_mismatch})',
                        '  message(FATAL_ERROR "Python CI configure options were not forwarded")',
                        "endif()",
                    ]
                )
            if fail_configure:
                cmake.append('message(FATAL_ERROR "fixture configure failure")')
            elif not empty:
                for name in ("unit", "statistical", "integration", "arbitrary"):
                    command = "false" if fail_test else "true"
                    cmake.extend(
                        [
                            f'add_test(NAME {name} COMMAND "${{CMAKE_COMMAND}}" -E {command})',
                            f"set_tests_properties({name} PROPERTIES LABELS {name})",
                        ]
                    )
                cmake.extend(
                    [
                        "if(HOLOSCAN_RADAR_TEST_PACKAGING)",
                        'add_test(NAME packaging COMMAND "${CMAKE_COMMAND}" -E true)',
                        "set_tests_properties(packaging PROPERTIES LABELS packaging)",
                        "endif()",
                        "if(HOLOSCAN_RADAR_TEST_APP_BUILDS AND HOLOSCAN_RADAR_BUILD_PYTHON)",
                        'add_test(NAME app_build COMMAND "${CMAKE_COMMAND}" -E true)',
                        'set_tests_properties(app_build PROPERTIES LABELS "app-build")',
                        "endif()",
                    ]
                )
            (root / "CMakeLists.txt").write_text("\n".join(cmake) + "\n")
            result = subprocess.run(
                [CTEST, "-S", "ci/container.ctest", "-VV", "-DCTEST_SITE=CI-Fixture", *extra_args],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            reports = {
                path.name: path.read_text()
                for path in (root / "build-test/Testing").glob("*/*.xml")
            }
            junit = root / "build-test/test-results.xml"
            names = []
            if junit.exists():
                names = [test.attrib["name"] for test in ET.parse(junit).iter("testcase")]
            return result, reports, names

    def test_explicit_dashboard_name_and_complete_default_selection(self):
        result, reports, names = self.run_dashboard(
            ("-DRADAR_CDASH_BUILD_NAME:STRING=radar-linux-main-5x", "-DCTEST_BUILD_FLAGS=-j2")
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            set(names),
            {"unit", "statistical", "integration", "arbitrary", "packaging", "app_build"},
        )
        for report in reports.values():
            self.assertEqual(ET.fromstring(report).attrib["BuildName"], "radar-linux-main-5x")
        self.assertIn("CTest coverage: 6 tests", result.stdout)
        self.assertIn("-j2", result.stdout)

    def test_python_provider_configure_options(self):
        for value, expected in (("ON", True), ("OFF", False)):
            with self.subTest(python=value):
                result, _, names = self.run_dashboard(
                    (
                        "-DCONFIGURE_OPTIONS=-DCMAKE_PREFIX_PATH=/usr;"
                        f"-DHOLOSCAN_RADAR_BUILD_PYTHON={value}",
                    ),
                    expect_python=expected,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                labels = {"unit", "statistical", "integration", "arbitrary", "packaging"}
                if expected:
                    labels.add("app_build")
                self.assertEqual(set(names), labels)

    def test_packaging_coverage_can_be_disabled_explicitly(self):
        result, _, names = self.run_dashboard(
            ("-DCONFIGURE_OPTIONS=-DHOLOSCAN_RADAR_TEST_PACKAGING:BOOL=OFF",)
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            set(names), {"unit", "statistical", "integration", "arbitrary", "app_build"}
        )

    def test_cpp_only_dashboard_omits_application_build_checks(self):
        result, _, names = self.run_dashboard(
            ("-DCONFIGURE_OPTIONS=-DHOLOSCAN_RADAR_BUILD_PYTHON:BOOL=OFF",)
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            set(names), {"unit", "statistical", "integration", "arbitrary", "packaging"}
        )

    def test_local_default_name(self):
        result, reports, _ = self.run_dashboard()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(reports)
        for report in reports.values():
            self.assertEqual(
                ET.fromstring(report).attrib["BuildName"], "holoscan-radar-linux--latest"
            )

    def test_explicit_label_filters(self):
        for args, expected in (
            (("-DINCLUDE_LABELS=statistical",), {"statistical"}),
            (("-DINCLUDE_LABELS=app-build",), {"app_build"}),
            (
                ("-DEXCLUDE_LABELS=arbitrary",),
                {"unit", "statistical", "integration", "packaging", "app_build"},
            ),
            (("-DINCLUDE_LABELS=unit|arbitrary", "-DEXCLUDE_LABELS=arbitrary"), {"unit"}),
        ):
            with self.subTest(args=args):
                result, _, names = self.run_dashboard(args)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(set(names), expected)

    def test_empty_suite_fails(self):
        result, _, names = self.run_dashboard(empty=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(names, [])
        self.assertIn("zero tests", result.stdout + result.stderr)

    def test_configure_failure_is_preserved(self):
        result, _, names = self.run_dashboard(fail_configure=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(names, [])
        self.assertIn("Configure failed with return value", result.stdout + result.stderr)
        self.assertNotIn("CTest selected zero tests", result.stdout + result.stderr)

    def test_test_failure_fails_dashboard(self):
        result, _, names = self.run_dashboard(fail_test=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(
            set(names),
            {"unit", "statistical", "integration", "arbitrary", "packaging", "app_build"},
        )
        self.assertIn("Tests failed with return value", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
