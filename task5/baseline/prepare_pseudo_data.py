
import os
import shutil
import cv2
import numpy as np
from tqdm import tqdm

def prepare_pseudo_data():
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    # CURRENT_DIR is .../task5/baseline
    # We want .../Task5 (which contains segmentation and task5 folders)
    # So we need to go up two levels to get to 'task5' folder? No.
    # Structure:
    # Task5/
    #   segmentation/
    #   task5/
    #     baseline/
    
    # os.path.dirname(CURRENT_DIR) -> .../task5
    # os.path.dirname(...) -> .../Task5
    
    PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
    SEGMENTATION_DIR = os.path.join(PROJECT_ROOT, 'segmentation')
    
    TRAIN_IMG_DIR = os.path.join(SEGMENTATION_DIR, 'train/image')
    TRAIN_LABEL_DIR = os.path.join(SEGMENTATION_DIR, 'train/label')
    
    TEST_IMG_DIR = os.path.join(SEGMENTATION_DIR, 'test/image')
    # This is where our current best predictions are
    TEST_PRED_DIR = os.path.join(SEGMENTATION_DIR, 'image') 
    
    PSEUDO_IMG_DIR = os.path.join(SEGMENTATION_DIR, 'train_pseudo/image')
    PSEUDO_LABEL_DIR = os.path.join(SEGMENTATION_DIR, 'train_pseudo/label')
    
    # Clean up existing pseudo dir
    if os.path.exists(PSEUDO_IMG_DIR):
        shutil.rmtree(PSEUDO_IMG_DIR)
    if os.path.exists(PSEUDO_LABEL_DIR):
        shutil.rmtree(PSEUDO_LABEL_DIR)
        
    os.makedirs(PSEUDO_IMG_DIR, exist_ok=True)
    os.makedirs(PSEUDO_LABEL_DIR, exist_ok=True)
    
    print("Copying original training data...")
    # Copy original train data
    for filename in os.listdir(TRAIN_IMG_DIR):
        shutil.copy(os.path.join(TRAIN_IMG_DIR, filename), os.path.join(PSEUDO_IMG_DIR, filename))
        
    for filename in os.listdir(TRAIN_LABEL_DIR):
        shutil.copy(os.path.join(TRAIN_LABEL_DIR, filename), os.path.join(PSEUDO_LABEL_DIR, filename))
        
    print("Copying pseudo-labeled test data...")
    # Copy test data with predictions as labels
    # We rename them to avoid conflicts, e.g., test_1.jpg
    
    test_images = sorted(os.listdir(TEST_IMG_DIR))
    
    for filename in tqdm(test_images):
        base_name = os.path.splitext(filename)[0]
        
        # Image
        src_img = os.path.join(TEST_IMG_DIR, filename)
        dst_img = os.path.join(PSEUDO_IMG_DIR, f"pseudo_{filename}")
        shutil.copy(src_img, dst_img)
        
        # Label (Prediction)
        # Prediction might be .png even if image is .jpg
        pred_filename = base_name + ".png"
        src_label = os.path.join(TEST_PRED_DIR, pred_filename)
        
        if not os.path.exists(src_label):
            print(f"Warning: Prediction not found for {filename}, skipping...")
            continue
            
        dst_label_name = f"pseudo_{base_name}.png"
        dst_label = os.path.join(PSEUDO_LABEL_DIR, dst_label_name)
        
        # Resize label to match image size if needed
        # The predictions are 512x512, but original images might be different (e.g. 565x584)
        # We should resize the label back to the original image size to be consistent with dataset.py expectations
        
        img_cv = cv2.imread(src_img)
        h, w = img_cv.shape[:2]
        
        label_cv = cv2.imread(src_label, cv2.IMREAD_GRAYSCALE)
        if label_cv.shape[:2] != (h, w):
            label_cv = cv2.resize(label_cv, (w, h), interpolation=cv2.INTER_NEAREST)
            
        cv2.imwrite(dst_label, label_cv)
        
    print(f"Pseudo data preparation complete.")
    print(f"Total images in {PSEUDO_IMG_DIR}: {len(os.listdir(PSEUDO_IMG_DIR))}")

if __name__ == "__main__":
    prepare_pseudo_data()
