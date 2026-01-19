
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from dataset import VesselDataset
from unet import get_model
from loss import BCEDiceLoss
from tqdm import tqdm

def train():
    # Hyperparameters
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-4
    EPOCHS = 100
    # Use GPU 5 as it is mostly free (only 536MiB used, 0% util)
    DEVICE = "cuda:5" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE = 512
    
    # Paths
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
    SEGMENTATION_DIR = os.path.join(PROJECT_ROOT, 'segmentation')
    
    TRAIN_IMG_DIR = os.path.join(SEGMENTATION_DIR, 'train/image')
    TRAIN_LABEL_DIR = os.path.join(SEGMENTATION_DIR, 'train/label')
    CHECKPOINT_DIR = os.path.join(CURRENT_DIR, 'checkpoints')
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Transforms (Albumentations)
    train_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.CLAHE(p=0.5),  # Contrast Limited Adaptive Histogram Equalization
        A.GridDistortion(p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), # ImageNet stats
        ToTensorV2(),
    ])

    # Dataset and DataLoader
    train_dataset = VesselDataset(
        image_dir=TRAIN_IMG_DIR, 
        label_dir=TRAIN_LABEL_DIR, 
        transform=train_transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Model
    model = get_model(DEVICE)
    
    # Loss and Optimizer
    criterion = BCEDiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)

    # Training Loop
    print(f"Starting training on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        
        with tqdm(total=len(train_loader), desc=f'Epoch {epoch+1}/{EPOCHS}', unit='batch') as pbar:
            for images, masks in train_loader:
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                # Forward
                outputs = model(images)
                loss = criterion(outputs, masks)

                # Backward
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                pbar.set_postfix(**{'loss': loss.item()})
                pbar.update(1)

        avg_loss = epoch_loss/len(train_loader)
        print(f"Epoch {epoch+1} Loss: {avg_loss:.4f}")
        
        # Step scheduler
        scheduler.step(avg_loss)
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f'unetpp_effb4_epoch_{epoch+1}.pth'))

    # Save final model
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, 'unetpp_effb4_final.pth'))
    print("Training complete.")

if __name__ == "__main__":
    train()
