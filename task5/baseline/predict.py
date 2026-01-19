
import os
import torch
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import numpy as np
from dataset import VesselDataset
import segmentation_models_pytorch as smp
from tqdm import tqdm

import cv2

def get_model_resnet34(device):
    model = smp.UnetPlusPlus(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    return model.to(device)

def get_model_effb4(device):
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    return model.to(device)

def remove_small_objects(pred_img, min_size=20):
    # pred_img is uint8 (0 or 255)
    # Find contours
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(pred_img, connectivity=8)
    
    # stats: [x, y, width, height, area]
    # label 0 is background
    
    new_img = np.zeros_like(pred_img)
    
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area >= min_size:
            new_img[labels == label] = 255
            
    return new_img

def predict():
    # Hyperparameters
    # Use GPU 5 as it is mostly free
    DEVICE = "cuda:5" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE = 512
    
    # Paths
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
    SEGMENTATION_DIR = os.path.join(PROJECT_ROOT, 'segmentation')
    
    TEST_IMG_DIR = os.path.join(SEGMENTATION_DIR, 'test/image')
    
    # Checkpoints
    CKPT_RESNET = os.path.join(CURRENT_DIR, 'checkpoints/unet_resnet34_final.pth')
    CKPT_EFFB4 = os.path.join(CURRENT_DIR, 'checkpoints/unetpp_effb4_final.pth')
    
    # Output directly to the folder required by segmentation_to_csv.py
    OUTPUT_DIR = os.path.join(SEGMENTATION_DIR, 'image')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Transforms (Albumentations)
    # Base transform for normalization
    base_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    test_dataset = VesselDataset(
        image_dir=TEST_IMG_DIR, 
        transform=base_transform
    )
    
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # Load Models
    print("Loading models...")
    
    # Model 1: ResNet34 (U-Net)
    model1 = get_model_resnet34(DEVICE)
    if os.path.exists(CKPT_RESNET):
        model1.load_state_dict(torch.load(CKPT_RESNET, map_location=DEVICE))
        print(f"Loaded ResNet34 from {CKPT_RESNET}")
    else:
        print(f"Warning: ResNet34 checkpoint not found at {CKPT_RESNET}")
        model1 = None

    # Model 2: EfficientNet-B4 (U-Net++)
    model2 = get_model_effb4(DEVICE)
    if os.path.exists(CKPT_EFFB4):
        model2.load_state_dict(torch.load(CKPT_EFFB4, map_location=DEVICE))
        print(f"Loaded EfficientNet-B4 from {CKPT_EFFB4}")
    else:
        print(f"Warning: EfficientNet-B4 checkpoint not found at {CKPT_EFFB4}")
        model2 = None
        
    if model1: model1.eval()
    if model2: model2.eval()
    
    print(f"Starting ensemble prediction on {DEVICE} with TTA...")
    with torch.no_grad():
        for image, img_name in tqdm(test_loader):
            image = image.to(DEVICE) # (1, 3, 512, 512)
            
            # Helper for TTA inference
            def tta_predict(model, img):
                # Original
                out1 = torch.sigmoid(model(img))
                # H-Flip
                img_h = torch.flip(img, [3])
                out2 = torch.flip(torch.sigmoid(model(img_h)), [3])
                # V-Flip
                img_v = torch.flip(img, [2])
                out3 = torch.flip(torch.sigmoid(model(img_v)), [2])
                return (out1 + out2 + out3) / 3.0

            probs_list = []
            
            # Predict with Model 1
            if model1:
                probs_list.append(tta_predict(model1, image))
                
            # Predict with Model 2 (Give it more weight as it is better)
            if model2:
                p2 = tta_predict(model2, image)
                probs_list.append(p2)
                probs_list.append(p2) # Double weight for EffNet
            
            if not probs_list:
                print("Error: No models loaded!")
                return

            # Average all predictions
            probs = torch.stack(probs_list).mean(dim=0)
            
            # Thresholding
            preds = (probs > 0.5).float()
            
            # Convert to numpy
            pred_np = preds.squeeze().cpu().numpy()
            
            # Prepare for saving
            # Vessel=255, Background=0
            pred_img = (pred_np * 255).astype(np.uint8)
            
            # Post-processing: Morphological Closing to connect gaps
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            pred_img = cv2.morphologyEx(pred_img, cv2.MORPH_CLOSE, kernel)
            
            # Post-processing: Remove small noise
            pred_img = remove_small_objects(pred_img, min_size=30)
            
            # Save image
            # Use PNG for lossless saving to avoid artifacts
            file_name = os.path.splitext(img_name[0])[0] + ".png"
            save_path = os.path.join(OUTPUT_DIR, file_name)
            Image.fromarray(pred_img).save(save_path)

    print(f"Predictions saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    predict()
