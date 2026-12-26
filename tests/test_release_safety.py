#!/usr/bin/env python3
"""Release-safety regression tests: no assumptions about user's OBS install."""
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CMAKE = ROOT / "cmake" / "validated_effects.cmake"
PRIVACY = ROOT / "tests" / "verify-privacy-v2.sh"
# Nested configure tests must use the same SDK API series as their caller.
SDK_ARGS = [f"-DSIGHT_EXPECTED_LIBOBS_{key}={os.environ[f'SIGHT_TEST_OBS_{key}']}"
            for key in ("MAJOR", "MINOR") if f"SIGHT_TEST_OBS_{key}" in os.environ]
if os.environ.get("SIGHT_TEST_NATIVE_SD_ROOT"):
    SDK_ARGS.append("-DSIGHT_NATIVE_SD_ROOT=" + os.environ["SIGHT_TEST_NATIVE_SD_ROOT"])



class ReleaseSafetyTests(unittest.TestCase):
    def test_privacy_runner_uses_supplied_image_module_and_build_runtime(self):
        source = PRIVACY.read_text()
        self.assertNotIn('image_plugin=/usr/local/lib/obs-plugins/image-source.so', source)
        self.assertIn('SIGHT_SMOKE_IMAGE_PLUGIN', source)
        self.assertNotIn('$HOME/.config/obs-studio/plugins/live-latent-lab-sight', source)
        self.assertIn('$(dirname "$module")', source)

    def test_privacy_ctest_passes_discovered_module(self):
        source = CMAKE.read_text()
        privacy = source.index("add_test(NAME sight_privacy_v2_obs_integration")
        self.assertLess(source.index("find_file(SIGHT_IMAGE_SOURCE_MODULE"), privacy)
        match = re.search(
            r"set_tests_properties\(sight_privacy_v2_obs_integration\s+"
            r"PROPERTIES(?:(?!\)\s*\n).)*"
            r"SIGHT_SMOKE_IMAGE_PLUGIN=\$\{SIGHT_IMAGE_SOURCE_MODULE\}",
            source[privacy:],
            re.DOTALL,
        )
        self.assertIsNotNone(match)

    def test_explicit_system_subdirectory_is_also_blocked(self):
        # A public user might explicitly choose /usr/local/obs; it must not
        # bypass the safety guard simply because it differs from /usr/local.
        with tempfile.TemporaryDirectory(prefix="sight-system-prefix-") as tmp:
            build = pathlib.Path(tmp) / "build"
            configured = subprocess.run(
                ["cmake", "-S", str(ROOT), "-B", str(build), *SDK_ARGS,
                 "-DCMAKE_INSTALL_PREFIX=/usr/local/sight"],
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(configured.returncode, 0, configured.stderr[-2000:])
            self.assertIn("SIGHT_STAGE_LOCAL_MEDIAPIPE:BOOL=OFF",
                          (build / "CMakeCache.txt").read_text())
            install = (build / "cmake_install.cmake").read_text()
            self.assertNotRegex(install, r'TYPE DIRECTORY FILES "[^"\n]*/data/"')
            self.assertIn('sight-subject-matte.effect', install)
            attempted = subprocess.run(
                ["cmake", "--install", str(build)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(attempted.returncode, 0)
            self.assertIn(
                "Sight refuses system-wide installation",
                attempted.stdout + attempted.stderr,
            )

            legacy = pathlib.Path(tmp) / "plugins" / "sight-ivme-denoise" / "bin"
            legacy.mkdir(parents=True)
            marker = legacy / "keep"
            marker.write_text("unchanged")
            destination = legacy.parent.parent / "live-latent-lab-sight"
            conflict = subprocess.run(
                ["cmake", "--install", str(build), "--prefix", str(destination)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(conflict.returncode, 0)
            self.assertIn("Standalone Ivme uses the same filter ID", conflict.stdout + conflict.stderr)
            self.assertFalse(destination.exists())
            self.assertEqual(marker.read_text(), "unchanged")

    def test_split_runtime_can_build_but_cannot_stage_mismatched_notices(self):
        with tempfile.TemporaryDirectory(prefix="sight-split-ort-") as tmp:
            root = pathlib.Path(tmp)
            build = root / "build"
            alternate = root / "libonnxruntime.so.1.17.1"
            shutil.copyfile(ROOT / "external/onnxruntime/lib/libonnxruntime.so.1.17.1", alternate)
            configured = subprocess.run(
                ["cmake", "-S", str(ROOT), "-B", str(build), *SDK_ARGS,
                 f"-DSIGHT_ORT_LIBRARY={alternate}"],
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(configured.returncode, 0, configured.stderr[-2000:])
            prefix = root / "stage"
            attempted = subprocess.run(
                ["cmake", "--install", str(build), "--prefix", str(prefix)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(attempted.returncode, 0)
            self.assertIn("Sight refuses staging a split ONNX Runtime SDK", attempted.stdout + attempted.stderr)
            self.assertFalse(prefix.exists())

    def test_default_prefix_is_guarded_at_install_time(self):
        # Build not required: refusal must happen before any install writes.
        with tempfile.TemporaryDirectory(prefix="sight-install-guard-") as tmp:
            build = pathlib.Path(tmp) / "build"
            configured = subprocess.run(
                ["cmake", "-S", str(ROOT), "-B", str(build), *SDK_ARGS],
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(configured.returncode, 0, configured.stderr[-2000:])
            attempted = subprocess.run(
                ["cmake", "--install", str(build)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(attempted.returncode, 0)
            self.assertIn(
                "Sight refuses system-wide installation",
                attempted.stdout + attempted.stderr,
            )


if __name__ == "__main__":
    unittest.main()
