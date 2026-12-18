"""Generate small original P2LRT v2 rigs, no vendor assets, for blend acceptance."""
import os
import subprocess
import tempfile
import struct
import sys
import zlib
from pathlib import Path

def pack(fmt, *v):
    return struct.pack("<" + fmt, *v)

def array(buf, codec, fmt, values):
    buf.extend(b"\0" * (-len(buf) % 4))
    buf.extend(pack("B3xI", codec, len(values)))
    buf.extend(pack(fmt * len(values), *values))

def png(rgba):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\0" + bytes(rgba)*2)*2)) + chunk(b"IEND", b""))

def generate(path, mode, alpha, mask=None, cull=False):
    # Base, overlay, then normal foreground. Overlay extends beyond the base.
    # Two color modes in one fixture are tested separately so failures localize.
    names = [b"base", b"overlay", b"foreground"] + ([b"mask"] if mask is not None else [])
    offsets = [0]
    for name in names:
        offsets.append(offsets[-1]+len(name))
    strs = pack("I", len(names)) + pack("I"*len(offsets), *offsets) + b"".join(names)
    mesh = bytearray(pack("I", len(names)))
    specs = [(0,0, (64,64,400,704), 1.0), (mode,alpha,(128,128,448,576), .75), (0,0,(240,320,352,480), .5)]
    if mask is not None:
        # Mask is in the draw list with zero opacity; the mask pass ignores opacity.
        specs.append((0,0,(128,128,240,576),0.0))
    for i,(blend, a, rect, opacity) in enumerate(specs):
        masked = i==1 and mask is not None
        mesh.extend(pack("IIiBBI", i,i,-1,blend,a,int(masked)))
        if masked:
            mesh.extend(pack("I",3))
        # Mixed winding on the overlay and mask: one accepted triangle,
        # one rejected. Shared corners prevent collapsing a vertex for culling.
        culled = cull and i in (1,3)
        mesh.extend(pack("Bi",12+int(masked and mask=="inverted")+2*int(culled),i))
        x,y,r,b = rect
        array(mesh,0,"f",[x,y,r,y,r,b,x,b])
        array(mesh,0,"f",[0,0,1,0,1,1,0,1])
        array(mesh,17,"I",[0,2,1,0,2,3] if culled else [0,1,2,0,2,3])
        mesh.extend(pack("HB8fH", 65535,0,float(i),opacity,1,1,1,0,0,0,0))
    colors = [(100,120,160,128),(180,80,40,128),(30,180,70,160)]
    if mask is not None:
        colors.append((255,255,255,128))
    textures = bytearray(pack("I",len(colors)))
    for color in colors:
        textures.extend(pack("BII",0,2,2))
        array(textures,32,"B",list(png(color)))
    draw = pack("iiBBI",-1,0,0,0,len(names)) + b"".join(pack("BI",1,i) for i in range(len(names)))
    chunks = [(b"STRS",strs),(b"CANV",pack("5f",512,768,0,0,1)),(b"PARM",pack("I",0)),
              (b"DEFM",pack("I",0)),(b"PART",pack("I",0)),(b"MESH",mesh),(b"DRAW",draw),(b"TEXR",textures)]
    header = b"P2LRT\0\0\0" + pack("HHIIIQ",2,0,0,len(chunks),32,0)
    table = bytearray()
    payload = bytearray()
    start = 32+40*len(chunks)
    for tag,data in chunks:
        payload.extend(b"\0" * (-(start+len(payload)) % 16))
        table.extend(pack("4sHHQQQII",tag,1,3,start+len(payload),len(data),len(data),zlib.crc32(data),0))
        payload.extend(data)
    path.write_bytes(header+table+payload)

CASES = [
    ("normal",0,0,None,"gpu"), ("add",1,0,None,"gpu"),
    ("multiply",2,0,None,"gpu"), ("add-atop",1,1,None,"gpu"),
    ("multiply-out",2,2,None,"gpu"), ("add-mask",1,0,"mask","gpu"),
    ("multiply-invert",2,0,"inverted","gpu"),
    ("extended",3,0,None,"fallback"), ("normal-atop",0,1,None,"fallback"),
]

if __name__ == "__main__":
    # Arguments: Xvfb launcher, OBS test binary, plugin module, data directory.
    with tempfile.TemporaryDirectory(prefix="sight-p2l-blend-") as tmp:
        failed = []
        cases = [(*case, False) for case in CASES] + [
            ("mixed-winding",0,0,None,"gpu",True),
            ("culled-mask",1,0,"mask","gpu",True),
            ("culled-inverted-mask",2,0,"inverted","gpu",True),
        ]
        for name, mode, alpha, mask, expected, cull in cases:
            path = Path(tmp)/(name+".p2lrt")
            generate(path,mode,alpha,mask,cull)
            env = dict(os.environ, SIGHT_P2L_BLEND_FIXTURE=expected)
            result = subprocess.run([sys.argv[1],"-a",sys.argv[2],sys.argv[3],str(path),sys.argv[4]],
                                    env=env, capture_output=True, text=True, timeout=30)
            print(name, "exit", result.returncode, flush=True)
            for line in result.stdout.splitlines():
                if "BLEND_PIXEL" in line or "P2L_BLEND_FIXTURE" in line or "SIGHT_P2L_INDEXED" in line:
                    print(line, flush=True)
            vertices = 16 if mask is not None else 12
            indices = 24 if mask is not None else 18
            indexed = f"SIGHT_P2L_INDEXED vertices={vertices} indices={indices}" in result.stdout
            if result.returncode or (expected == "gpu" and not indexed):
                if expected == "gpu" and not indexed:
                    print("Missing verified indexed geometry submission", flush=True)
                failed.append(name)
                print(result.stdout[-6000:], result.stderr[-3000:], flush=True)
        sys.exit(bool(failed))
