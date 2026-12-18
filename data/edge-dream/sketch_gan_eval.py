#!/usr/bin/env python3
"""Offline sketch/edge-to-image experiment with pinned TorchScript generator.

Source: amit-saw/gan-sketch-to-image @ dac51ca11258d379cdfb0d2d7e33aa4645076b54.
No network fallback. Not a generic drawing model; trained for edge-to-image pairs.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

RES = 256
MODEL_SHA256 = "5ff4b4c1b4275141a59b5a4f85e1886eb468dc303add6f6a82f7b3abb70e4fc6"


def calculate_content_box(size: tuple[int, int]) -> tuple[int, int, int, int]:
    w,h=size
    if w<2 or h<2:
        raise ValueError("Source image too small")
    ratio=min(RES/w,RES/h)
    sw=max(1,min(RES,int(round(w*ratio))))
    sh=max(1,min(RES,int(round(h*ratio))))
    x=(RES-sw)//2
    y=(RES-sh)//2
    return x,y,x+sw,y+sh


def letterbox_image(image: Image.Image) -> tuple[Image.Image,tuple[int,int,int,int]]:
    box=calculate_content_box(image.size)
    canvas=Image.new("RGB",(RES,RES),"white")
    small=image.convert("RGB").resize((box[2]-box[0],box[3]-box[1]),Image.Resampling.LANCZOS)
    canvas.paste(small,box[:2])
    return canvas,box


def prepare_sketch(source: Image.Image,*,mode:str="edges",
                   threshold1:int=70,threshold2:int=150,
                   invert:bool=False) -> tuple[np.ndarray,tuple[int,int,int,int]]:
    if mode=="edges":
        # Find boundaries BEFORE scaling down. This preserves evidence from
        # 720p/1080p sources even though the fixed GAN input is 256x256.
        full_gray=cv2.cvtColor(np.asarray(source.convert("RGB")),cv2.COLOR_RGB2GRAY)
        lines=cv2.Canny(full_gray,threshold1,threshold2)
        edge_image=Image.fromarray(np.uint8(255-lines)).convert("RGB")
        canvas,box=letterbox_image(edge_image)
        rgb=np.asarray(canvas).copy()
    elif mode=="sketch":
        canvas,box=letterbox_image(source)
        rgb=np.asarray(canvas).copy()
    else:raise ValueError("mode must be 'edges' or 'sketch'")
    if invert:rgb=255-rgb
    normalized=(rgb.astype(np.float32)/127.5-1).transpose(2,0,1)[None]
    return np.ascontiguousarray(normalized),box


def reconstruct_rgb(source:Image.Image,prediction:np.ndarray,
                    box:tuple[int,int,int,int]) -> Image.Image:
    data=np.asarray(prediction)
    if data.shape!=(1,3,RES,RES):
        raise ValueError(f"Expected model output shape (1,3,256,256), got {data.shape}")
    if not np.isfinite(data).all():raise ValueError("Nonfinite model output")
    x0,y0,x1,y1=box
    if not (0<=x0<x1<=RES and 0<=y0<y1<=RES):
        raise ValueError("Invalid content box")
    rgb=np.rint((np.clip(data[0].transpose(1,2,0),-1,1)+1)*127.5).astype(np.uint8)
    patch=Image.fromarray(rgb[y0:y1,x0:x1]).resize(source.size,Image.Resampling.BICUBIC)
    if "A" in source.getbands():
        patch.putalpha(source.getchannel("A"))
    return patch


def load_generator(path:Path,device:str="cuda"):
    import torch
    if not path.is_file():raise FileNotFoundError(path)
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=MODEL_SHA256:
        raise ValueError("Unexpected TorchScript model bytes; refusing to load")
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    return torch.jit.load(str(path),map_location=device).eval()


def run_generator(model,normalized:np.ndarray,device:str="cuda")->np.ndarray:
    import torch
    with torch.inference_mode():
        image=torch.from_numpy(normalized).to(device)
        result=model(image)
        if device=="cuda":torch.cuda.synchronize()
        return result.detach().cpu().numpy()


def make_examples():
    from skimage import data
    photo_names=("astronaut","coffee","chelsea","rocket")
    for name in photo_names:
        yield name,Image.fromarray(getattr(data,name)()).convert("RGB")
    sketch=Image.new("RGB",(512,512),"white")
    pen=ImageDraw.Draw(sketch)
    pen.ellipse((120,50,390,330),outline="black",width=8)
    pen.ellipse((190,155,210,173),fill="black")
    pen.ellipse((300,155,320,173),fill="black")
    pen.arc((187,185,340,275),5,170,fill="black",width=8)
    pen.line((230,330,190,450,310,450,278,330),fill="black",width=8)
    yield "hand-drawn-face",sketch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--image",type=Path)
    parser.add_argument("--mode",choices=("edges","sketch"),default="edges")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--invert",action="store_true")
    parser.add_argument("--threshold1",type=int,default=70)
    parser.add_argument("--threshold2",type=int,default=150)
    args=parser.parse_args()
    model=load_generator(args.checkpoint,args.device)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.image:
        with Image.open(args.image) as im:
            examples=[(args.image.stem,im.copy())]
    else:
        examples=list(make_examples())
    sheet=Image.new("RGB",(1200,270*len(examples)),(35,35,35))
    for i,(name,source) in enumerate(examples):
        mode="sketch" if name=="hand-drawn-face" else args.mode
        normalized,box=prepare_sketch(source,mode=mode,invert=args.invert,
                                      threshold1=args.threshold1,threshold2=args.threshold2)
        start=time.perf_counter()
        result=run_generator(model,normalized,args.device)
        elapsed=(time.perf_counter()-start)*1000
        rendered=reconstruct_rgb(source,result,box)
        edges=np.rint((normalized[0].transpose(1,2,0)+1)*127.5).clip(0,255).astype(np.uint8)
        edge_img=Image.fromarray(edges).crop(box).resize(source.size,Image.Resampling.NEAREST)
        rendered.save(args.output_dir/f"{name}-{mode}-result.png")
        edge_img.save(args.output_dir/f"{name}-{mode}-input.png")
        for col,im in enumerate((source,edge_img,rendered)):
            copy=im.convert("RGB")
            copy.thumbnail((395,265),Image.Resampling.LANCZOS)
            sheet.paste(copy,(col*400+(400-copy.width)//2,i*270+(270-copy.height)//2))
        print("REAL_GAN_SKETCH",name,mode,"source",source.size,"output",rendered.size,
              "inference_ms",round(elapsed,1),
              "pixel_std",round(float(np.asarray(rendered.convert("RGB")).std()),2),flush=True)
    sheet.save(args.output_dir/"before-edges-generated.jpg",quality=92)
    print("CONTACT_SHEET",args.output_dir/"before-edges-generated.jpg")


if __name__=="__main__":
    main()
