
import os
import numpy as np
from PIL import Image

label_dir = 'segmentation/train/label'
files = os.listdir(label_dir)
if files:
    img_path = os.path.join(label_dir, files[0])
    img = Image.open(img_path).convert('L')
    arr = np.array(img)
    print(f"Unique values in label {files[0]}: {np.unique(arr)}")
else:
    print("No label files found.")
