
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from dataset import VesselDataset
import segmentation_models_pytorch as smp
from tqdm import tqdm
from sklearn.model_selection import KFold
import numpy as np

def get_model(device):
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    return model.to(device)

def train_finetune_lovasz_pseudo():
    # Hyperparameters
    BATCH_SIZE = 4
    LEARNING_RATE = 5e-5 # Small LR for fine-tuning
    EPOCHS = 15
    N_SPLITS = 5
    DEVICE = "cuda:5" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE = 512
    
    # Paths
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
    SEGMENTATION_DIR = os.path.join(PROJECT_ROOT, 'segmentation')
    
    # PSEUDO DATASET
    TRAIN_IMG_DIR = os.path.join(SEGMENTATION_DIR, 'train_pseudo/image')
    TRAIN_LABEL_DIR = os.path.join(SEGMENTATION_DIR, 'train_pseudo/label')
    
    # Load from Pseudo Checkpoints
    LOAD_DIR = os.path.join(CURRENT_DIR, 'checkpoints_pseudo')
    # Save to new directory
    SAVE_DIR = os.path.join(CURRENT_DIR, 'checkpoints_pseudo_lovasz')
    os.makedirs(SAVE_DIR, exist_ok=True)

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

    full_dataset = VesselDataset(
        image_dir=TRAIN_IMG_DIR, 
        label_dir=TRAIN_LABEL_DIR, 
        transform=None 
    )
    
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    indices = np.arange(len(full_dataset))
    
    # Lovasz Loss
    criterion = smp.losses.LovaszLoss(mode='binary', per_image=True)
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(indices)):
        print(f"\n{'='*20} Fine-tuning Pseudo Fold {fold+1}/{N_SPLITS} with Lovasz {'='*20}")
        
        # Load best model from previous stage (Pseudo Training)
        ckpt_path = os.path.join(LOAD_DIR, f'unetpp_effb4_pseudo_fold{fold}_best.pth')
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found: {ckpt_path}, skipping...")
            continue
            
        model = get_model(DEVICE)
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        print(f"Loaded checkpoint from {ckpt_path}")
        
        train_ds = VesselDataset(TRAIN_IMG_DIR, TRAIN_LABEL_DIR, transform=train_transform)
        val_ds = VesselDataset(TRAIN_IMG_DIR, TRAIN_LABEL_DIR, transform=val_transform)
        
        train_subset = Subset(train_ds, train_idx)
        val_subset = Subset(val_ds, val_idx)
        
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
        
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)
        
        best_val_loss = float('inf')
        
        for epoch in range(EPOCHS):
            model.train()
            train_loss = 0
            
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
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), os.path.join(SAVE_DIR, f'unetpp_effb4_pseudo_lovasz_fold{fold}_best.pth'))
                print(f"Saved best model for fold {fold} with val loss {best_val_loss:.4f}")

    print("Pseudo Lovasz Fine-tuning Complete.")

if __name__ == "__main__":
    train_finetune_lovasz_pseudo()
