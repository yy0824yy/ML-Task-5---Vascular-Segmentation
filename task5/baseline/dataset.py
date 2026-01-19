
import os
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class VesselDataset(Dataset):
    def __init__(self, image_dir, label_dir=None, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        # Read image with OpenCV (H, W, C)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.label_dir:
            label_path = os.path.join(self.label_dir, img_name)
            
            # Handle extension mismatch (e.g. image is .jpg but label is .png)
            if not os.path.exists(label_path):
                base_name = os.path.splitext(img_name)[0]
                for ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tif']:
                    candidate = os.path.join(self.label_dir, base_name + ext)
                    if os.path.exists(candidate):
                        label_path = candidate
                        break
            
            # Read label (H, W)
            label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
            
            # Standard label: Vessel (255) -> 1, Background (0) -> 0
            # Thresholding to be safe
            label = np.where(label > 128, 1.0, 0.0).astype(np.float32)
            
            if self.transform:
                augmented = self.transform(image=image, mask=label)
                image = augmented['image']
                label = augmented['mask']
            
            # Ensure label is tensor (C, H, W)
            if not isinstance(label, torch.Tensor):
                label = torch.from_numpy(label)
            
            # Add channel dimension if missing (H, W) -> (1, H, W)
            if label.ndim == 2:
                label = label.unsqueeze(0)
                
            return image, label
        
        else:
            # Test mode
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']
                
            return image, img_name
