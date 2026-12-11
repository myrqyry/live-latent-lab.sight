"""Generate original GLBs with base-color PNGs at and above the 4K pixel budget."""
import base64
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib


def chunk(tag, payload):
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))


def fixture(path, width, height):
    # One-bit indexed, solid nonwhite RGBA after decoding. No external assets.
    scanline = b"\0" * (1 + (width + 7) // 8)
    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 1, 3, 0, 0, 0)) +
           chunk(b"PLTE", bytes([37, 111, 203, 255, 255, 255])) +
           chunk(b"IDAT", zlib.compress(scanline * height)) + chunk(b"IEND", b""))
    data = path.read_bytes()
    length, kind = struct.unpack_from("<II", data, 12)
    assert kind == 0x4e4f534a
    doc = json.loads(data[20:20+length])
    doc["images"][0]["uri"] = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    encoded = json.dumps(doc, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    rest = data[20+length:]
    path.write_bytes(struct.pack("<IIIII", 0x46546c67, 2, 20+len(encoded)+len(rest), len(encoded), kind) + encoded + rest)


with tempfile.TemporaryDirectory(prefix="sight-vrm-texture-") as temp:
    path = Path(temp) / "texture.vrm"
    for width, height, expected in [(4096,4096,"retained"), (4097,4096,"limited")]:
        subprocess.run([sys.argv[1], "--make-fixture", str(path)], check=True)
        fixture(path, width, height)
        subprocess.run([sys.argv[1], "--check-texture-budget", str(path), expected], check=True)
