import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from dataset import VesselDataset
import segmentation_models_pytorch as smp
from loss import BCEDiceLoss
from tqdm import tqdm
from sklearn.model_selection import KFold
import numpy as np

def get_model(device):
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    )
    return model.to(device)

def train_kfold():
    # Hyperparameters
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-4
    EPOCHS = 30 # Reduced epochs per fold to keep total time reasonable, but K-Fold usually converges faster per fold
    N_SPLITS = 5
    DEVICE = "cuda:5" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE = 512
    
    # Paths
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
    SEGMENTATION_DIR = os.path.join(PROJECT_ROOT, 'segmentation')
    
    TRAIN_IMG_DIR = os.path.join(SEGMENTATION_DIR, 'train/image')
    TRAIN_LABEL_DIR = os.path.join(SEGMENTATION_DIR, 'train/label')
    CHECKPOINT_DIR = os.path.join(CURRENT_DIR, 'checkpoints_kfold')
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Transforms
    train_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.CLAHE(p=0.5),
        A.GridDistortion(p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    val_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    # Full Dataset
    full_dataset = VesselDataset(
        image_dir=TRAIN_IMG_DIR, 
        label_dir=TRAIN_LABEL_DIR, 
        transform=None # Transform applied later
    )
    
    # K-Fold
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    
    indices = np.arange(len(full_dataset))
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(indices)):
        print(f"\n{'='*20} Fold {fold+1}/{N_SPLITS} {'='*20}")
        
        # Create Subsets
        # We need to wrap subsets to apply different transforms
        class SubsetWrapper(torch.utils.data.Dataset):
            def __init__(self, subset, transform):
                self.subset = subset
                self.transform = transform
                
            def __getitem__(self, index):
                image, label = self.subset[index]
                # Dataset returns tensors if transform is None? No, dataset returns numpy if transform is None?
                # Let's check dataset.py again. 
                # dataset.py: if transform is None, it returns image (H,W,C) and label (1,H,W) tensor?
                # Wait, dataset.py logic:
                # if self.transform: ...
                # if not isinstance(label, torch.Tensor): label = torch.from_numpy(label)
                # if label.ndim == 2: label = label.unsqueeze(0)
                # So if transform is None, it returns numpy image and tensor label.
                
                # We need to apply transform here.
                # Image is numpy, Label is Tensor.
                # Albumentations expects numpy.
                
                # Convert label back to numpy for albumentations if needed, or just handle image
                # But label is already thresholded and tensorized in dataset.py
                
                # Let's modify this wrapper to be safer.
                # Actually, it's better to instantiate two VesselDatasets with different transforms
                # and use Subset on them.
                pass
            
            def __len__(self):
                return len(self.subset)

        # Better approach: Instantiate two datasets
        train_ds = VesselDataset(TRAIN_IMG_DIR, TRAIN_LABEL_DIR, transform=train_transform)
        val_ds = VesselDataset(TRAIN_IMG_DIR, TRAIN_LABEL_DIR, transform=val_transform)
        
        train_subset = Subset(train_ds, train_idx)
        val_subset = Subset(val_ds, val_idx)
        
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
        
        # Model
        model = get_model(DEVICE)
        
        criterion = BCEDiceLoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
        
        best_val_loss = float('inf')
        
        for epoch in range(EPOCHS):
            model.train()
            train_loss = 0
            
            # Training
            for images, masks in tqdm(train_loader, desc=f'Fold {fold+1} Epoch {epoch+1}/{EPOCHS}', leave=False):
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            
            # Validation
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for images, masks in val_loader:
                    images = images.to(DEVICE)
                    masks = masks.to(DEVICE)
                    outputs = model(images)
                    loss = criterion(outputs, masks)
                    val_loss += loss.item()
            
            avg_val_loss = val_loss / len(val_loader)
            
            scheduler.step()
            
            print(f"Epoch {epoch+1}: Train Loss {avg_train_loss:.4f} | Val Loss {avg_val_loss:.4f}")
            
            # Save Best
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f'unetpp_effb4_fold{fold}_best.pth'))
                print(f"Saved best model for fold {fold} with val loss {best_val_loss:.4f}")
                
    print("K-Fold Training Complete.")

if __name__ == "__main__":
    train_kfold()
