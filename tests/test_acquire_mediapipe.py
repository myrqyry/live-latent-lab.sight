#!/usr/bin/env python3
import hashlib
import importlib.util
import pathlib
import tempfile
import unittest
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("acquire", ROOT / "tools/acquire_mediapipe.py")
acquire = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acquire)

class AcquisitionTest(unittest.TestCase):
    def test_verified_extraction_and_existing_file_protection(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            wheel = root / "fixture.whl"
            data = b"test ELF payload"
            with zipfile.ZipFile(wheel, "w") as z:
                z.writestr(acquire.MEMBER, data)
                z.writestr("../../not-extracted", b"no")
            digest = lambda b: hashlib.sha256(b).hexdigest()
            out = root / "output.so"
            acquire.extract_verified(wheel, out, digest(wheel.read_bytes()), digest(data), len(data))
            self.assertEqual(out.read_bytes(), data)
            self.assertFalse((root / "not-extracted").exists())
            with self.assertRaises(FileExistsError):
                acquire.extract_verified(wheel, out, digest(wheel.read_bytes()), digest(data), len(data))
            self.assertEqual(out.read_bytes(), data)

    def test_bad_package_or_member_cannot_publish_output(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            wheel = root / "fixture.whl"
            with zipfile.ZipFile(wheel, "w") as z:
                z.writestr(acquire.MEMBER, b"wrong")
            out = root / "output.so"
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            for w, m, n in [("0"*64, "0"*64, 5), (digest, "0"*64, 5), (digest, "0"*64, 4)]:
                with self.assertRaises(ValueError):
                    acquire.extract_verified(wheel, out, w, m, n)
                self.assertFalse(out.exists())

    def test_complete_runtime_pack_is_verified_reusable_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            wheel = root / "fixture.whl"
            members = {acquire.MEMBER: b"ELF fixture",
                       acquire.LICENSE_MEMBER: b"LICENSE fixture",
                       acquire.NOTICE_MEMBER: b"NOTICE fixture"}
            digest = lambda b: hashlib.sha256(b).hexdigest()
            with zipfile.ZipFile(wheel, "w") as z:
                for name, content in members.items():
                    z.writestr(name, content)
                z.writestr("../../not-extracted", b"no")
            manifest = {name: (len(content), digest(content)) for name, content in members.items()}
            pack = root / "pack"
            args = (wheel, pack, digest(wheel.read_bytes()), manifest)
            acquire.prepare_pack(*args)
            self.assertEqual({p.name for p in pack.iterdir()},
                             {"libmediapipe-1.2.3.so", "LICENSE", "NOTICE"})
            self.assertEqual((pack / "NOTICE").read_bytes(), members[acquire.NOTICE_MEMBER])
            acquire.prepare_pack(*args)
            (pack / "NOTICE").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                acquire.prepare_pack(*args)
            self.assertEqual((pack / "NOTICE").read_bytes(), b"tampered")
            self.assertFalse((root / "not-extracted").exists())
            with self.assertRaises(ValueError):
                acquire.prepare_pack(wheel, root / "bad", "0"*64, manifest)
            self.assertFalse((root / "bad").exists())

if __name__ == "__main__":
    unittest.main()
