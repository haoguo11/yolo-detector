# Author: Dr. Hao Guo (DPZ)

from pathlib import Path

ROOT=Path(__file__).resolve().parent
PAIRS_ROOT= ROOT/"MacaqueImagePairs" #data for training the model
NEW_ROOT= ROOT/"New" #new user uploads

VAL_FOLDER_INDEX_DEFAULT =9 #use 9_100 as validation, rest for training

MODEL_NAME = "yolo11n.pt" #Ultralytics YOLO11 nano
EPOCHS=5
IMG_SIZE=320 # or 640
BATCH=8
WORKERS=0

TRAINING_RESULTS_DIR= ROOT/"Training_Results"
DATASET_YAML= ROOT/"macaques.yaml"
