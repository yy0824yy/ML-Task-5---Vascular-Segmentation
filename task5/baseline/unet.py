
import segmentation_models_pytorch as smp

def get_model(device):
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4", # Stronger encoder
        encoder_weights="imagenet",     
        in_channels=3,                  
        classes=1,                      
    )
    return model.to(device)
