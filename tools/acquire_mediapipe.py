#!/usr/bin/env python3
"""Extract the pinned publisher MediaPipe wheel locally; never install into OBS."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

MEMBER = "mediapipe/tasks/c/libmediapipe.so"
WHEEL_SHA256 = "1fcda646cc7b96f73453acc416ce31d0fba287d0f1fc095865272a7ea6986497"
ELF_SHA256 = "7ce8b23159d3fd4e8b727e35afbfb35f3d45d6bde1ec11cc01c316b3bf469f63"
ELF_SIZE = 127908512
LICENSE_MEMBER = "mediapipe-1.2.3.dist-info/licenses/LICENSE"
NOTICE_MEMBER = "mediapipe-1.2.3.dist-info/licenses/NOTICE"
PACK_NAMES = {MEMBER: "libmediapipe-1.2.3.so", LICENSE_MEMBER: "LICENSE", NOTICE_MEMBER: "NOTICE"}
PACK_MANIFEST = {
    MEMBER: (ELF_SIZE, ELF_SHA256),
    LICENSE_MEMBER: (12331, "8707eef0533987efc5b155d64761eeb6e20793f50b9bd1a68dad1cf4719d0ed8"),
    NOTICE_MEMBER: (2497525, "876344a1cd797b05b0bccf8dd2ebb54a0a1dbf83fc2b379d1f3725c8a02d9186"),
}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract_verified(wheel, output, wheel_digest=WHEEL_SHA256,
                     elf_digest=ELF_SHA256, elf_size=ELF_SIZE):
    wheel, output = Path(wheel), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if sha256(wheel) != wheel_digest:
        raise ValueError("wheel SHA-256 mismatch")
    # Only the single expected member is ever read; no zip.extractall.
    with zipfile.ZipFile(wheel) as archive:
        members = [m for m in archive.infolist() if m.filename == MEMBER]
        if len(members) != 1 or members[0].file_size != elf_size:
            raise ValueError("unexpected runtime member or size")
        with tempfile.TemporaryDirectory(prefix="sight-mediapipe-", dir=output.parent) as temp:
            candidate = Path(temp) / "runtime"
            with archive.open(members[0]) as source, candidate.open("xb") as target:
                shutil.copyfileobj(source, target)
            if candidate.stat().st_size != elf_size or sha256(candidate) != elf_digest:
                raise ValueError("runtime SHA-256 or size mismatch")
            # Publish without overwriting even if another process wins the race.
            os.link(candidate, output)


def prepare_pack(wheel, output, wheel_digest=WHEEL_SHA256, manifest=PACK_MANIFEST):
    """Provision the versioned C runtime and the exact publisher notices."""
    wheel, output = Path(wheel), Path(output)
    if sha256(wheel) != wheel_digest or set(manifest) != set(PACK_NAMES):
        raise ValueError("wheel SHA-256 or manifest mismatch")
    def verify_pack(directory):
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("invalid runtime pack directory")
        if {p.name for p in directory.iterdir()} != set(PACK_NAMES.values()):
            raise ValueError("unexpected runtime pack inventory")
        for member, name in PACK_NAMES.items():
            path = directory / name
            size, digest = manifest[member]
            if path.is_symlink() or not path.is_file() or path.stat().st_size != size or sha256(path) != digest:
                raise ValueError("runtime pack member mismatch: " + name)
    if output.exists() or output.is_symlink():
        verify_pack(output)
        return
    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory(prefix="sight-pack-", dir=output.parent) as temp:
        candidate = Path(temp) / "pack"
        candidate.mkdir()
        for member, name in PACK_NAMES.items():
            matches = [m for m in archive.infolist() if m.filename == member]
            if len(matches) != 1 or matches[0].file_size != manifest[member][0]:
                raise ValueError("unexpected wheel member: " + member)
            with archive.open(matches[0]) as source, (candidate / name).open("xb") as target:
                shutil.copyfileobj(source, target)
        verify_pack(candidate)
        # The pack directory is a build-owned path, never an OBS install.
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        candidate.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, help="locally downloaded official 1.2.3 Linux x86_64 wheel")
    parser.add_argument("output", type=Path, help="new file in an existing user-owned directory outside OBS")
    parser.add_argument("--pack", action="store_true", help="prepare versioned C runtime with publisher LICENSE and NOTICE")
    args = parser.parse_args()
    try:
        if args.pack:
            prepare_pack(args.wheel, args.output)
        else:
            extract_verified(args.wheel, args.output)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"MediaPipe extraction failed: {exc}\n")
    print(f"Verified runtime package: {args.output}" if args.pack else f"Verified local runtime: {args.output}\nKeep the publisher wheel and notices.")

if __name__ == "__main__":
    main()
