#!/usr/bin/env python3
"""Resident sketch/edge-to-image TorchScript CUDA worker, separate from OBS."""
import argparse
import os
import socket
import struct
import sys
from pathlib import Path

from PIL import Image
from sketch_gan_eval import load_generator, prepare_sketch, reconstruct_rgb, run_generator

MAGIC = 0x53454447
HELLO, REQUEST, RESULT = 1, 2, 3
HEADER = struct.Struct("<IIII")
PARAMS = struct.Struct("<IIII")
DIMS = struct.Struct("<II")


def recv_exact(sock:socket.socket,count:int)->bytes:
    output=bytearray()
    while len(output)<count:
        fragment=sock.recv(count-len(output))
        if not fragment:raise EOFError("Local worker socket closed")
        output.extend(fragment)
    return bytes(output)


def run(sock:socket.socket,checkpoint:Path):
    if os.environ.get("SIGHT_SKETCH_WORKER_SIMULATE_CRASH"):
        os._exit(47)
    model=load_generator(checkpoint,"cuda")
    sock.sendall(HEADER.pack(MAGIC,HELLO,0,0))
    while True:
        try:
            hdr=recv_exact(sock,HEADER.size)
        except (EOFError,ConnectionError,TimeoutError):
            return
        magic,kind,seq,length=HEADER.unpack(hdr)
        if magic!=MAGIC or kind!=REQUEST or length<PARAMS.size:return
        width,height,mode,threshold=PARAMS.unpack(recv_exact(sock,PARAMS.size))
        # Guard allocations/IPC; no arbitrary 512px input-resolution ceiling.
        if not (32<=width<=4096 and 32<=height<=4096
                and width*height<=3840*2160 and mode in (0,1)
                and threshold<=255):
            return
        size=width*height*4
        if length!=PARAMS.size+size:return
        rgba=Image.frombytes("RGBA",(width,height),recv_exact(sock,size))
        normalized,box=prepare_sketch(rgba,mode="edges" if mode==0 else "sketch",
                                       threshold1=threshold//2,threshold2=threshold)
        generated=run_generator(model,normalized,"cuda")
        output=reconstruct_rgb(rgba,generated,box).tobytes()
        sock.sendall(HEADER.pack(MAGIC,RESULT,seq,DIMS.size+len(output)))
        sock.sendall(DIMS.pack(width,height))
        sock.sendall(output)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--fd",required=True,type=int)
    args=parser.parse_args()
    sock=socket.socket(fileno=args.fd)
    sock.settimeout(15)
    try:
        run(sock,args.model)
        return 0
    except Exception as exc:
        print(f"[Sight/EdgeDream] Worker failure {type(exc).__name__}: {exc}",
              file=sys.stderr,flush=True)
        return 1
    finally:sock.close()


if __name__=="__main__":
    raise SystemExit(main())
