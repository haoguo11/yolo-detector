# Prepare train/val datasets
# Train yolo detector

# Author: Dr. Hao Guo (DPZ)

import argparse
import os
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
from ultralytics import YOLO
from config import(
    ROOT,
    PAIRS_ROOT,
    MODEL_NAME,
    EPOCHS,
    IMG_SIZE,
    BATCH,
    WORKERS,
    TRAINING_RESULTS_DIR,
    DATASET_YAML,
    VAL_FOLDER_INDEX_DEFAULT,
)
from macaque_dataset import(
    get_split_folders,
    label_stats,
    ensure_ultralytics_labels_folder,
    write_dataset_yaml,
    save_training_info_json,
)

#model weights after training
def find_weights(run_dir:Path) -> tuple[Path, Path|None]:
    best= run_dir/"weights"/"best.pt"
    last= run_dir/"weights"/"last.pt"
    if not best.exists() and not last.exists():
        raise FileNotFoundError(f"Could not find weights in: {run_dir/'weights'}")
    if not best.exists():
        best=last
    return best,last

#train yolo model
def main(val_index:int, device:str):
    if device.lower()=="cpu":
        os.environ["CUDA_VISIBLE_DEVICES"]= ""

    #change VAL_FOLDER_INDEX_DEFAULT in config.py if you want a different validation dataset
    train_folders, val_folder=get_split_folders(PAIRS_ROOT, val_index)

    #double check if labels are normalized, [0 1]
    stats_train=label_stats(train_folders)
    stats_val=label_stats([val_folder])
    print("Train label stats:", stats_train)
    print("Val label stats:", stats_val)

    # create sibling folder 'labels/' next to each 'images/' folder, writing 5-column YOLO labels
    # DO NOT modify the original 6-column labels_with_ids!
    ensure_ultralytics_labels_folder(train_folders + [val_folder])

    write_dataset_yaml(DATASET_YAML, train_folders, val_folder, PAIRS_ROOT)

    try:
        model=YOLO(MODEL_NAME)
        model_used=MODEL_NAME
    except Exception as e:
        print(f"Could not load {MODEL_NAME}: {e}")
        model=YOLO("yolov8n.pt") #put your preferred model here or edit in config.py
        model_used="yolov8n.pt"
        
    # this ensures that model paras are always saved in a separate folder after the training run
    #avoid overwriting trained models
    run_name = f"val_{val_index}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    TRAINING_RESULTS_DIR.mkdir(parents=True,exist_ok=True)

    # TRAIN THE MODEL
    model.train(
        data=str(DATASET_YAML),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=device,
        workers=WORKERS,
        project= str(TRAINING_RESULTS_DIR),
        name=run_name,
        plots= False, # stops Ultralytics from saving the train/val_batch images, but better enable if multi-classes
        save= True,
    )

    run_dir=TRAINING_RESULTS_DIR/run_name
    best_path, last_path=find_weights(run_dir)
    
    #### to estimate the model training ####
    # plot_learning_curve_from_csv(run_dir) #function does not exist yet
    # could also add a IoUEvaluator here

    best_rel=Path(best_path).resolve().relative_to(ROOT).as_posix()
    last_rel=Path(last_path).resolve().relative_to(ROOT).as_posix() if last_path else None

    # save training_info.json inside MacaqueImagePairs
    info={
        "timestamp":datetime.now().isoformat(),
        "val_folder_index":val_index,
        "train_folders": [p.name for p in train_folders],
        "val_folder":val_folder.name,
        "model_used":model_used,
        "device":device,
        "epochs":EPOCHS,
        "imgsz":IMG_SIZE,
        "batch":BATCH,
        "label_stats_train": stats_train,
        "label_stats_val": stats_val,
        "run_name":run_name,
        "trained_weights":{
            "best":best_rel,
            "last":last_rel,
        },
    }
    out_path= PAIRS_ROOT/"training_info.json"
    save_training_info_json(out_path, info)
    
    print("\nTraining Done.")
    print("\nTrained model saved at:", best_rel)
    print("\nTraining info saved at:", out_path.name)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--val_index",type=int, default=VAL_FOLDER_INDEX_DEFAULT)
    parser.add_argument("--device",type=str, default="cpu")
    args=parser.parse_args()
    main(args.val_index, args.device)