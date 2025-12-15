# Computer Vision Model for Macaque Detection

This project trains a lightweight Ultralytics **YOLO11 nano** detector to draw **bounding boxes** around macaques in images. It also includes a simple pipeline to apply the trained model to users' own images.

Author: Hao Guo (DPZ)
---

## 1. Choice of model architecture

**YOLO (You Only Look Once)** is an object detection architecture. It is fast, flexible, and easy to adapt for other tasks beyond object detection (see Section 8 for examples).

This repo uses a **Ultralytics YOLO11 nano** model for macaque detection.

---

## 2. Data for training

Annotated macaque image pairs (download here):

- https://data.goettingen-research-online.de/file.xhtml?persistentId=doi:10.25625/CMQY0Q/ZH2YKH&version=1.0

Dataset layout:

- `root/MacaqueImagePairs/0_100 ... 9_100/`
  - `images/*.jpg`
  - `labels_with_ids/*.txt` (one `.txt` per image)

Label format (`labels_with_ids/*.txt`):

- Each line corresponds to one macaque bounding box:
  - `<class_id> <running_counter_of_objects> <x_center> <y_center> <width> <height>`
- `class_id = 0` means **macaque**.

Train/val split used in this demo:

- `9_100` = validation  
- `0_100 ... 8_100` = training

Label conversion used for training:

- Keep the original `labels_with_ids/`.
- Create derived `labels/` next to each `images/` folder by **dropping the 2nd column** (the running counter), this is YOLO-format.
- The 2nd column in `labels_with_ids/` can be used later for potential tracking / re-ID tasks.

---

## 3. Structure and function

Project structure (key files/folders):

- `root/MacaqueImagePairs/`  
  Contains the data for training.  
  `training_info.json` stores:
  - which datasets are used for training and validation  
  - training settings  
  - data quality check results

- `root/Training_Results/`  
  Stores results from each training run (including model weights).

- `root/New/`  
  Put your own new images here for macaques detection

Scripts/modules:

- `config.py`  
  Basic parameters for training (model name, epochs, batch size, etc.).

- `macaque_dataset.py`  
  - split original data into train/val  
  - check data quality  
  - convert original labels into standard YOLO detection labels

- `train_detector.py`  
  Train the YOLO detector.

- `find_the_macaque.py`  
  `FindTheMacaque` class:
  - loads the trained model  
  - runs detection on `root/New/images` (preferred)
  - if no new images exist, it can run on the validation folder from `training_info.json`

---

## 4. How to use the trained model on your own images

A trained model is already saved in:

- `root/Training_Results/val_9_yyyymmdd/weights/`

The provided example model was trained **on Windows with a GPU** for **5 epochs**.

### Steps

1) Put your images here (supports `.jpg`, `.jpeg`, `.png`):

- `root/New/images/`

2) Run:

```bash
python run_script.py
```

`FindTheMacaque` loads the model path from `training_info.json` and detects macaques on your images.

3) Check outputs here:

- `root/FindMacaque_new/`

### Output behavior (3 modes)

- **Images ONLY**  
  You get:
  - prediction bounding boxes on images
  - `.txt` files with predicted bounding boxes  
  - Output goes to `root/FindMacaque_new/`

- **Images + matching ground-truth `.txt`**  
  You get both:
  - **Green** boxes = model predictions  
  - **Red** boxes = ground truth
  - See Demo results

- **No new images added**  
  Running `run_script.py` will:
  - run on the validation folder from `training_info.json`
  - Output goes to `root/FindMacaque_val/`.
  - remind you to “please add new data”

---

## 5. Demo results

The test examples in `root/New/` come from the **validation** data (not used for training).
![Test img 1](FindMacaque_new/compare_label_pred_new/test_img_1_compare.jpg "Test img 1")

![Test img 2](FindMacaque_new/compare_label_pred_new/test_img_2_compare.jpg "Test img 2")

![Test img 3](FindMacaque_new/compare_label_pred_new/test_img_3_compare.jpg "Test img 3")

---

## 6. Setting up the environment

### Windows (GPU)

```bash
conda create -n yolo-monkey-gpu python=3.10 -y
conda activate yolo-monkey-gpu
python -m pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
pip install -U ultralytics opencv-python matplotlib numpy
```

### Windows (CPU)

```bash
conda create -n yolo-monkey-cpu python=3.10 -y
conda activate yolo-monkey-cpu
python -m pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -U ultralytics opencv-python matplotlib numpy
```

### macOS

```bash
conda create -n yolo-monkey python=3.10 -y
conda activate yolo-monkey
python -m pip install --upgrade pip
pip install -r requirements_mac.txt
```

---

## 7. Train the model yourself

### Windows (GPU)

```bash
python train_detector.py --val_index 9 --device 0
```

### Windows (CPU)

```bash
python train_detector.py --val_index 9 --device cpu
```

### macOS (CPU)

```bash
python train_detector.py --val_index 9 --device cpu
```

Outputs:

- `root/Training_Results/<run_name>/weights/best.pt`
- `root/Training_Results/<run_name>/weights/last.pt`

---

## 8. Other model choices and extensions

- **Tracking**  
  Since YOLO is already in production and tracking is an add-on:
  - YOLO + a separate tracker (e.g., Deep SORT, OC-SORT)
  - or a YOLO-JDE variant (detection + embedding)

- **Pose estimation**  
  Try: `yolo11n-pose.pt`

- **Instance segmentation**  
  Try: `yolo11n-seg.pt`

- **Crowded / occluded scenes**  
  Typical improvements:
  - use a larger model (`yolo11`)
  - increase image size (`imgsz`)
  - train longer (more epochs)
  - augmentations# yolo-detector
