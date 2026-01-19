import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from dataset import VesselDataset
import segmentation_models_pytorch as smp
from loss import BCEDiceClDiceLoss
from tqdm import tqdm
from sklearn.model_selection import KFold
import numpy as np
import cv2

def get_model(device):
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b6",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    )
    return model.to(device)

def train_pseudo():
    # Hyperparameters
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-4
    EPOCHS = 50
    N_SPLITS = 5
    os.environ['CUDA_VISIBLE_DEVICES'] = '5'
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    CROP_SIZE = 512
    
    # Paths
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
    SEGMENTATION_DIR = os.path.join(PROJECT_ROOT, 'segmentation')
    
    # Pseudo Dataset
    TRAIN_IMG_DIR = os.path.join(SEGMENTATION_DIR, 'train_pseudo/image')
    TRAIN_LABEL_DIR = os.path.join(SEGMENTATION_DIR, 'train_pseudo/label')
    
    CHECKPOINT_DIR = os.path.join(CURRENT_DIR, 'checkpoints_pseudo')
    PRETRAIN_DIR = os.path.join(CURRENT_DIR, 'checkpoints_patch') # Load weights from previous stage
    
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Augmentations
    train_transform = A.Compose([
        A.PadIfNeeded(min_height=CROP_SIZE, min_width=CROP_SIZE, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.RandomCrop(height=CROP_SIZE, width=CROP_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),
        A.OneOf([
            A.ElasticTransform(alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03, p=0.5),
            A.GridDistortion(p=0.5),
            A.OpticalDistortion(distort_limit=1, shift_limit=0.5, p=0.5),
        ], p=0.3),
        A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.HueSaturationValue(p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    val_transform = A.Compose([
        A.PadIfNeeded(min_height=None, min_width=None, pad_height_divisor=32, pad_width_divisor=32, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    train_ds_full = VesselDataset(TRAIN_IMG_DIR, TRAIN_LABEL_DIR, transform=train_transform)
    val_ds_full = VesselDataset(TRAIN_IMG_DIR, TRAIN_LABEL_DIR, transform=val_transform)
    
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    indices = np.arange(len(train_ds_full))
    
    # Loss with clDice
    criterion = BCEDiceClDiceLoss(alpha=0.4, beta=0.4, gamma=0.2)
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(indices)):
        print(f"\n{'='*20} Fold {fold+1}/{N_SPLITS} {'='*20}")
        
        train_subset = Subset(train_ds_full, train_idx)
        val_subset = Subset(val_ds_full, val_idx)
        
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_subset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
        
        model = get_model(DEVICE)
        
        # Try to load pretrained weights from previous stage (Self-Training)
        pretrain_path = os.path.join(PRETRAIN_DIR, f'unetpp_effb6_fold{fold}_best.pth')
        if os.path.exists(pretrain_path):
            print(f"Loading pretrained weights from {pretrain_path}")
            # Note: The previous model might have been trained on different data split, 
            # but for pseudo-labeling, initializing with a good model is generally helpful.
            # However, strict fold correspondence might not be ideal if the splits are different.
            # But since we use KFold with random_state=42 on a different dataset size (40 vs 20),
            # the indices will be different.
            # So we are just using the weights as a better-than-ImageNet initialization.
            try:
                model.load_state_dict(torch.load(pretrain_path, map_location=DEVICE))
            except:
                print("Failed to load weights (mismatch?). Training from ImageNet.")
        else:
            print("No pretrained weights found, training from ImageNet initialization.")
            
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
        
        best_dice = 0.0
        
        for epoch in range(EPOCHS):
            model.train()
            train_loss = 0
            
            for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            scheduler.step()
            
            # Validation
            model.eval()
            val_dice = 0
            with torch.no_grad():
                for images, masks in val_loader:
                    images = images.to(DEVICE)
                    masks = masks.to(DEVICE)
                    
                    outputs = model(images)
                    pred = (torch.sigmoid(outputs) > 0.5).float()
                    
                    intersection = (pred * masks).sum()
                    dice = (2. * intersection) / (pred.sum() + masks.sum() + 1e-8)
                    val_dice += dice.item()
            
            val_dice /= len(val_loader)
            print(f"Epoch {epoch+1} Loss: {train_loss/len(train_loader):.4f} Val Dice: {val_dice:.4f}")
            
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f'unetpp_effb6_pseudo_fold{fold}_best.pth'))
                print(f"Saved Best Model (Dice: {best_dice:.4f})")

if __name__ == "__main__":
    train_pseudo()
