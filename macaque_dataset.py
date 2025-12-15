# Split the original data for training and validation
# Check data quality
# Get standard YOLO detection label

# Author: Dr. Hao Guo (DPZ)

import json
import cv2
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

@dataclass(frozen=True)
class LabelWithID:
    cls:int
    track_id:int
    xc:float
    yc:float
    w:float
    h:float

def folder_name(i: int) -> str:
    return f"{i}_100"
# split the original data into training and validation
# set val_index in config.py
def get_split_folders(pairs_root:Path, val_index:int) -> Tuple[List[Path], Path]:
    all_folders= [pairs_root/folder_name(i) for i in range(10)]
    missing=[p for p in all_folders if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing folders:{missing}")
    val_folder= pairs_root/folder_name(val_index)
    train_folders=[p for p in all_folders if p != val_folder]
    return train_folders, val_folder

# make sure all images in training/val data have matching .txt label file
def iter_image_label_pairs(
    folders:List[Path],
    label_dirname:str="labels_with_ids",
    image_dirname:str="images",
    image_exts:Tuple[str, ...]=(".jpg",".jpeg",".png"),
) -> Iterable[Tuple[Path, Path]]:
    for f in folders:
        img_dir=f/image_dirname
        lbl_dir=f/label_dirname
        if not img_dir.exists() or not lbl_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in image_exts:
                continue
            label_path=lbl_dir/(img_path.stem + ".txt")
            if label_path.exists():
                yield img_path, label_path

#parse the .txt file in labels_with_ids folder
# 6-column label: cls track_id xc yc w h
def read_labels_with_ids(label_path:Path) -> List[LabelWithID]:
    labels:List[LabelWithID]=[]
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line=line.strip()
        if not line:
            continue
        parts=line.split()
        if len(parts) != 6:
            continue
        cls, tid, xc, yc, w, h = parts
        labels.append(
            LabelWithID(
                cls=int(float(cls)),
                track_id=int(float(tid)),
                xc=float(xc),
                yc=float(yc),
                w=float(w),
                h=float(h),
            )
        )
    return labels

# double-check if all coords are normalized, within [0,1]
def coords_look_normalized(labels:List[LabelWithID]) -> bool:
    if not labels:
        return True
    eps= 1e-6
    vals=[]
    for lb in labels:
        vals.extend([lb.xc, lb.yc, lb.w, lb.h])
    return all((-eps<=v<=1.0+eps) for v in vals)
def label_stats(folders:List[Path], max_files:int=300) -> Dict[str, float]:
    mins={"xc": 1e6, "yc":1e6, "w":1e6, "h": 1e6}
    maxs={"xc": -1e6, "yc":-1e6, "w":-1e6, "h": -1e6}
    n=0
    for _, lbl_path in iter_image_label_pairs(folders):
        labels=read_labels_with_ids(lbl_path)
        for lb in labels:
            mins["xc"]=min(mins["xc"], lb.xc)
            mins["yc"]=min(mins["yc"], lb.yc)
            mins["w"]=min(mins["w"], lb.w)
            mins["h"]=min(mins["h"], lb.h)
            maxs["xc"]=max(maxs["xc"], lb.xc)
            maxs["yc"]=max(maxs["yc"], lb.yc)
            maxs["w"]=max(maxs["w"], lb.w)
            maxs["h"]=max(maxs["h"], lb.h)
        n += 1
        if n>= max_files:
            break
    return {
        "files_scanned":float(n),
        "xc_min":float(mins["xc"]),
        "xc_max":float(maxs["xc"]),
        "yc_min":float(mins["yc"]),
        "yc_max":float(maxs["yc"]),
        "w_min":float(mins["w"]),
        "w_max":float(maxs["w"]),
        "h_min":float(mins["h"]),
        "h_max":float(maxs["h"]),
    }

# original data has 6-column label: cls track_id xc yc w h
# convert to standard YOLO detection label line: cls xc yc w h
# I drop track_id for detector training; but track_id is kept in labels_with_ids for future tracking/ReID task
def to_yolo_5col_line(lb:LabelWithID) -> str:
    return f"{lb.cls} {lb.xc:.6f} {lb.yc:.6f} {lb.w:.6f} {lb.h:.6f}\n"

# create sibling folder 'labels/' next to each 'images/' folder, writing 5-column YOLO labels
# DO NOT modify the original labels_with_ids!
def ensure_ultralytics_labels_folder(folders:List[Path]) -> None:
    for folder in folders:
        src= folder/"labels_with_ids"
        dst= folder/"labels"
        img_dir=folder/"images"
        if not src.exists() or not img_dir.exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for img_path in sorted(img_dir.glob("*.jpg")):
            src_lbl=src/(img_path.stem +".txt")
            if not src_lbl.exists():
                continue
            labels=read_labels_with_ids(src_lbl)
            out="".join(to_yolo_5col_line(lb) for lb in labels)
            (dst/src_lbl.name).write_text(out, encoding="utf-8")

# write train/val as list in yaml
def write_dataset_yaml(
    yaml_path:Path, train_folders:List[Path], val_folder:Path, pairs_root:Path
) -> None:
    def rel_images_dir(folder:Path) -> str:
        return (pairs_root.name + "/" + folder.name + "/images").replace("\\", "/")

    train_images=[rel_images_dir(f) for f in train_folders]
    val_images=[rel_images_dir(val_folder)]
    text=(
        "# macaques.yaml\n"
        "train:\n" + "".join([f"  - {p}\n" for p in train_images]) +
        "val:\n" + "".join([f"  - {p}\n" for p in val_images]) +
        "names:\n"
        "  0: 0\n"#useful only when you enable Ultralytics plots, show class label "0" for macaque
    )
    yaml_path.write_text(text,encoding="utf-8")

def load_image_wh(image_path:Path) -> Tuple[int, int]:
    img=cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    h, w =img.shape[:2]
    return w, h

# convert YOLO (xc,yc,w,h) to pixel xyxy
def yolo_to_xyxy(lb:LabelWithID, img_w:int, img_h:int, normalized:bool) -> Tuple[int, int, int, int]:
    if normalized:
        xc=lb.xc*img_w
        yc=lb.yc*img_h
        ww=lb.w*img_w
        hh=lb.h*img_h
    else:
        xc, yc, ww, hh = lb.xc, lb.yc, lb.w, lb.h
    x1=int(round(xc - ww/2))
    y1=int(round(yc - hh/2))
    x2=int(round(xc + ww/2))
    y2=int(round(yc + hh/2))
    x1= max(0, min(img_w-1, x1))
    y1= max(0, min(img_h-1, y1))
    x2= max(0, min(img_w-1, x2))
    y2= max(0, min(img_h-1, y2))
    return x1, y1, x2, y2

def save_training_info_json(path:Path, info:Dict) -> None:
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")

def read_training_info_json(path:Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))
