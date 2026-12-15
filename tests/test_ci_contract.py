"""Exercise the actual report/pin validation entry points, even under python -O."""
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as E
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "tools/verify-model-free-report.py"
PIN = ROOT / "tools/ci-engine-pin.py"

def obs_api_parse_script(helper, header):
    return ('include("'+helper.as_posix()+'")\n'
            'sight_read_obs_api_version("'+header.as_posix()+'" major minor)\n'
            'message(STATUS "API=${major}.${minor}")\n')

class Contract(unittest.TestCase):
    def test_report_rejects_incomplete_duplicate_and_failed_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.xml"
            required = (ROOT / "tests/model-free-required.txt").read_text().splitlines()
            def run(names, status=None):
                suite = E.Element("testsuite")
                for name in names:
                    case = E.SubElement(suite, "testcase", name=name, status="run")
                    if status and name == required[0]:
                        if status == "notrun":
                            case.set("status", status)
                        else:
                            E.SubElement(case, status)
                E.ElementTree(suite).write(report)
                return subprocess.run([sys.executable, "-O", str(VALIDATOR), str(report), "44"],
                                      capture_output=True, text=True)
            self.assertEqual(run(required).returncode, 0)
            self.assertNotEqual(run(required[:-1]+["irrelevant"]).returncode, 0)
            self.assertNotEqual(run(required+[required[0]]).returncode, 0)
            for outcome in ("failure", "error", "skipped", "notrun"):
                self.assertNotEqual(run(required, outcome).returncode, 0)
    def test_modern_layout_preserves_runtime_and_rejects_collision(self):
        script = ROOT / "tools/stage-ci-layout.py"
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "module"
            bin_dir = package / "bin/64bit"
            bin_dir.mkdir(parents=True)
            for name in ("live-latent-lab-sight.so", "libonnxruntime.so.1.17.1"):
                (bin_dir / name).write_bytes(name.encode())
            data = package / "data"
            data.mkdir()
            (data / "locale.ini").write_bytes(b"data")
            cmd = [sys.executable, str(script), str(package), "modern"]
            (package / "live-latent-lab-sight.so").write_bytes(b"collision")
            result = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue((bin_dir / "live-latent-lab-sight.so").exists())
            (package / "live-latent-lab-sight.so").unlink()
            result = subprocess.run(cmd, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((package / "bin").exists())
            self.assertEqual((package / "live-latent-lab-sight.so").read_bytes(), b"live-latent-lab-sight.so")
            self.assertEqual((package / "libonnxruntime.so.1.17.1").read_bytes(), b"libonnxruntime.so.1.17.1")
            self.assertEqual((data / "locale.ini").read_bytes(), b"data")
    def test_native_stage_requires_gpu_detail_asset_and_exact_payload(self):
        # Fixture isolates the caller's real staging/inventory logic from the
        # external platform SDK and native test runner.
        import hashlib
        import importlib.util
        import shutil
        from types import SimpleNamespace
        from unittest.mock import patch

        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        def layout(stage, module, target, version):
            return stage / "bin" / (module + ".dll"), stage / "data", None

        spec = importlib.util.spec_from_file_location(
            "sight_native_caller", ROOT / ".github/scripts/ci-native.py")
        hook = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {
                "native_ctest": SimpleNamespace(run=lambda *args, **kw: {"passed": list(kw["required"])}),
                "native_caller": SimpleNamespace(layout=layout),
                "native_sdk": SimpleNamespace(digest=digest)}):
            spec.loader.exec_module(hook)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            installed = work / "installed"
            ort = work / "onnxruntime"
            files = {
                "licenses/sight/LICENSE": ROOT / "LICENSE",
                "licenses/sight/LICENSING.md": ROOT / "LICENSING.md",
                "licenses/onnxruntime/LICENSE": ort / "LICENSE",
                "licenses/onnxruntime/ThirdPartyNotices.txt": ort / "ThirdPartyNotices.txt",
                "licenses/libfacedetection/LICENSE": ROOT / "src/3rdparty/libfacedetection/LICENSE",
                "licenses/tinygltf/LICENSE": ROOT / "src/vrm/vendor/tinygltf-LICENSE",
                "licenses/stb/LICENSE": ROOT / "src/vrm/vendor/stb-LICENSE",
                "licenses/nlohmann-json/LICENSE": work / "json/LICENSE.MIT",
            }
            for path in (ort / "LICENSE", ort / "ThirdPartyNotices.txt", work / "json/LICENSE.MIT"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(path.name.encode())
            for name in ("locale/en-US.ini", "presets/anime.json", "sight-gpu-detail.effect",
                         "sight-depth-camera.effect", "sight-privacy-conceal.effect",
                         "sight-spatial-motion.effect", "sight-subject-matte.effect",
                         "sight-text-obfuscation.effect", "sight-tracking-overlay.effect"):
                files[name] = ROOT / "data" / name
            for name, source in files.items():
                dest = installed / "data" / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
            (ort / "lib").mkdir()
            (installed / "bin").mkdir()
            for name in ("onnxruntime.dll", "onnxruntime_providers_shared.dll"):
                (ort / "lib" / name).write_bytes(name.encode())
                shutil.copyfile(ort / "lib" / name, installed / "bin" / name)
            (installed / "bin/live-latent-lab-sight.dll").write_bytes(b"fixture module")
            stage = work / "stage"
            hook.stage(ROOT, installed, stage, "windows-x64", "32.2.0")
            asset = installed / "data/sight-gpu-detail.effect"
            self.assertEqual(digest(stage / "data/sight-gpu-detail.effect"), digest(files["sight-gpu-detail.effect"]))
            asset.unlink()
            with self.assertRaisesRegex(ValueError, "inventory"):
                hook.stage(ROOT, installed, work / "missing", "windows-x64", "32.2.0")
            asset.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "asset changed"):
                hook.stage(ROOT, installed, work / "modified", "windows-x64", "32.2.0")
            shutil.copyfile(files["sight-gpu-detail.effect"], asset)
            (installed / "data/unreviewed.effect").write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "inventory"):
                hook.stage(ROOT, installed, work / "unexpected", "windows-x64", "32.2.0")

    def test_generated_cmake_script_uses_portable_paths(self):
        helper = PureWindowsPath(r"D:\a\sight project\cmake\obs-api-version.cmake")
        header = PureWindowsPath(r"C:\Users\Runner\Temp\obs-config.h")
        script = obs_api_parse_script(helper, header)
        self.assertIn('include("D:/a/sight project/cmake/obs-api-version.cmake")', script)
        self.assertIn('sight_read_obs_api_version("C:/Users/Runner/Temp/obs-config.h" major minor)', script)

    def test_obs_api_header_parsing_accepts_zero_and_rejects_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = root / "obs-config.h"
            script = root / "parse.cmake"
            script.write_text(obs_api_parse_script(ROOT / "cmake/obs-api-version.cmake", header))
            for major, minor in [(32, 2), (33, 0)]:
                header.write_text(f"#define LIBOBS_API_MAJOR_VER {major}\n#define LIBOBS_API_MINOR_VER {minor}\n")
                result = subprocess.run(["cmake", "-P", str(script)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"API={major}.{minor}", result.stdout)
            header.write_text("#define LIBOBS_API_MAJOR_VER 33\n")
            result = subprocess.run(["cmake", "-P", str(script)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Could not read LIBOBS_API version", result.stderr)

    def test_engine_pin_from_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            workflow = Path(tmp) / "workflow.yml"
            revision = "a"*40
            line = "    uses: myrqyry/obs-plugin-ci/.github/workflows/build.yml@" + revision
            def run(content):
                workflow.write_text(content)
                return subprocess.run([sys.executable, "-O", str(PIN), str(workflow)],
                                      capture_output=True, text=True)
            result = run(line+"\n")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), revision)
            for bad in (line+"\n"+line+"\n", line.replace(revision,"main"), "# "+line, line+"suffix"):
                self.assertNotEqual(run(bad).returncode, 0)
if __name__ == "__main__":
    unittest.main()
