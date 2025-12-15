# Loads the trained model and runs detection on:
# New/images (preferred)
# or the validation data if no new data is present in 'New' folder

# 1. If new images exist AND missing matching .txt -> predict, save txt, save image with bounding box; ouptput in FindMacaque_new/
# 2. If new images exist AND matching .txt exist -> predict, visualize, compare; ouptput in FindMacaque_new/
# 3. If no new images -> run on validation set and print "Please add new data"; ouptput in FindMacaque_val/

# Green box: prediction
# Red box: ground truth (if available)

# Author: Dr. Hao Guo (DPZ)

import os
import cv2
from pathlib import Path
from typing import List
from ultralytics import YOLO
from macaque_dataset import(
    read_training_info_json,
    read_labels_with_ids,
    coords_look_normalized,
    load_image_wh,
    yolo_to_xyxy,
)

class FindTheMacaque:

    def __init__(self, root:str=".", device:str="cpu"):
        self.root=Path(root).resolve()
        self.pairs_root=self.root/ "MacaqueImagePairs"
        self.new_root=self.root/ "New"

        # make sure that training_info.json exists
        self.training_info_path=self.pairs_root/ "training_info.json"
        if not self.training_info_path.exists():
            raise FileNotFoundError(f"Missing training_info.json at {self.training_info_path}.")

        # make sure that trained_weights exists in training_info.json
        self.info=read_training_info_json(self.training_info_path)
        best_rel= self.info.get("trained_weights", {}).get("best",None)
        if not best_rel:
            raise ValueError("training_info.json missing trained_weights.best")

        self.weights_path=(self.root/Path(best_rel)).resolve()
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Trained weights not found at: {self.weights_path}")

        self.device=device
        if device.lower()=="cpu":
            os.environ["CUDA_VISIBLE_DEVICES"]=""

        self.model=YOLO(str(self.weights_path))

        # output folders
        self.out_new=self.root/"FindMacaque_new"
        self.out_val=self.root/"FindMacaque_val"

        self.out_new_labels= self.out_new/"labels_with_ids_new"
        self.out_new_compare = self.out_new/"compare_label_pred_new"
        self.out_val_compare = self.out_val/"compare_label_pred_val"

        self.out_new_labels.mkdir(parents=True, exist_ok=True)
        self.out_new_compare.mkdir(parents=True, exist_ok=True)
        self.out_val_compare.mkdir(parents=True, exist_ok=True)


    def _list_images(self, folder:Path) -> List[Path]:
        exts=("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
        out=[]
        for pat in exts:
            out.extend(folder.glob(pat))
        return sorted(out)

    def _predict_boxes_xyxy(self, image_path:Path) -> List[List[float]]:
        r= self.model.predict(str(image_path), device=self.device, conf=0.25, verbose=False)[0]
        boxes=[]
        if r.boxes is not None and len(r.boxes)>0:
            boxes= r.boxes.xyxy.cpu().numpy().tolist()
            boxes= [[float(x) for x in b] for b in boxes]
        return boxes

    def _write_pred_txt_with_ids(self, txt_path:Path, boxes_xyxy:List[List[float]], img_w:int, img_h:int):
        #save predictions in the same 6-column format as in original data
        # track_id here is a placeholder, replace this with stable track IDs for tracking/ReID if available
        lines=[]
        for tid, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
            bw= max(1, x2-x1)
            bh= max(1, y2-y1)
            xc= x1+bw/2
            yc= y1+bh/2
            xc_n=min(1, max(0, xc/img_w))
            yc_n=min(1, max(0, yc/img_h))
            bw_n=min(1, max(0, bw/img_w))
            bh_n=min(1, max(0, bh/img_h))
            lines.append(f"0 {tid} {xc_n:.6f} {yc_n:.6f} {bw_n:.6f} {bh_n:.6f}\n")
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        txt_path.write_text("".join(lines), encoding="utf-8")

    def _write_jpg(self, out_path:Path, img_bgr):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


    #draw predictions only
    def _draw_pred_only_from_txt(self, img_path:Path, pred_txt:Path, out_path:Path):
        img=cv2.imread(str(img_path))
        if img is None:
            return
        h, w=  img.shape[:2]

        preds=read_labels_with_ids(pred_txt)
        norm=coords_look_normalized(preds)
        pred_xyxy=[list(yolo_to_xyxy(lb, w, h, normalized=norm)) for lb in preds]

        #draw predictions only
        for (x1, y1, x2, y2) in pred_xyxy:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 5)

        self._write_jpg(out_path, img)


    # draw predictions and ground truth
    def _draw_compare(self, img_path:Path, pred_xyxy:List[List[float]], gt_txt:Path, out_path:Path):
        img=cv2.imread(str(img_path))
        if img is None:
            return
        h, w=  img.shape[:2]

        # draw predictions and ground truth
        for (x1, y1, x2, y2) in pred_xyxy:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 5)

        if gt_txt is not None and gt_txt.exists():

            gt=read_labels_with_ids(gt_txt)
            norm=coords_look_normalized(gt)
            gt_xyxy=[list(yolo_to_xyxy(lb, w, h, normalized=norm)) for lb in gt]
            
            for (x1, y1, x2, y2) in gt_xyxy:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0,0,255), 5)

        self._write_jpg(out_path, img)



    # 3 options, depends on what you place in the 'New' folder
    def run(self) -> None:
        if (self.new_root/ "images").exists():
            images_dir=self.new_root/"images"
        else:
            images_dir=self.new_root

        new_images = self._list_images(images_dir) if images_dir.exists() else []

        #if user also provides ground truth for new images, place them in New/labels_with_ids/*.txt
        new_gt_dir = self.new_root/"labels_with_ids"

        if new_images:
            print("running model on new images")
            has_any_gt=new_gt_dir.exists() and any(new_gt_dir.glob("*.txt"))

            if has_any_gt:
                for img_path in new_images:
                    gt_txt=new_gt_dir/(img_path.stem + ".txt")
                    if not gt_txt.exists():
                        continue
                    pred=self._predict_boxes_xyxy(img_path)
                    out_img= self.out_new_compare/ f"{img_path.stem}_compare.jpg"
                    self._draw_compare(img_path, pred, gt_txt, out_img)
                return

            for img_path in new_images:
                pred=self._predict_boxes_xyxy(img_path)
                img_w, img_h =load_image_wh(img_path)
                out_txt=self.out_new_labels/(img_path.stem + ".txt")
                self._write_pred_txt_with_ids(out_txt, pred, img_w, img_h)
                out_img= self.out_new_compare/ f"{img_path.stem}_pred.jpg"
                self._draw_pred_only_from_txt(img_path, out_txt, out_img)

            print(f"Saved predicted txt files to: {self.out_new_labels}")
            print(f"Saved prediction overlays to: {self.out_new_compare}")
            return

        # no new images: run on validation dataset and ask user for new data
        val_folder_name=self.info["val_folder"]
        val_folder=self.pairs_root/val_folder_name
        val_images_dir=val_folder/"images"
        val_labels_dir=val_folder/"labels_with_ids"
        print("Running model on validation dataset, please add new data")

        val_images= self._list_images(val_images_dir)
        for img_path in val_images[:50]: # select 50 images from validation dataset
            gt_txt=val_labels_dir/(img_path.stem + ".txt")
            pred=self._predict_boxes_xyxy(img_path)
            out_img=self.out_val_compare/f"{img_path.stem}_compare.jpg"
            self._draw_compare(img_path, pred, gt_txt, out_img)

        print(f"Saved validation comparison figures to: {self.out_val_compare}")
        