
import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        # inputs: (B, 1, H, W) logits
        # targets: (B, 1, H, W) binary 0 or 1
        
        inputs = torch.sigmoid(inputs)
        
        # Flatten
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        intersection = (inputs * targets).sum()                            
        dice = (2.*intersection + self.smooth)/(inputs.sum() + targets.sum() + self.smooth)  
        
        return 1 - dice

def soft_erode(img):
    if len(img.shape)==4:
        p1 = -1
        p2 = 1
        return F.max_pool2d(img, kernel_size=(3,3), stride=(1,1), padding=(1,1)) * p1 * p2
    elif len(img.shape)==5:
        p1 = -1
        p2 = 1
        return F.max_pool3d(img, kernel_size=(3,3,3), stride=(1,1,1), padding=(1,1,1)) * p1 * p2

def soft_dilate(img):
    if len(img.shape)==4:
        return F.max_pool2d(img, kernel_size=(3,3), stride=(1,1), padding=(1,1))
    elif len(img.shape)==5:
        return F.max_pool3d(img, kernel_size=(3,3,3), stride=(1,1,1), padding=(1,1,1))

def soft_open(img):
    return soft_dilate(soft_erode(img))

def soft_skel(img, iter_):
    img1 = soft_open(img)
    skel = F.relu(img-img1)
    for i in range(iter_):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img-img1)
        skel = skel + F.relu(delta-skel*delta)
    return skel

class soft_cldice(nn.Module):
    def __init__(self, iter_=3, smooth=1.):
        super(soft_cldice, self).__init__()
        self.iter = iter_
        self.smooth = smooth

    def forward(self, y_pred, y_true):
        skel_pred = soft_skel(y_pred, self.iter)
        skel_true = soft_skel(y_true, self.iter)
        
        tprec = (torch.sum(torch.multiply(skel_pred, y_true)[:,0,:,:])+self.smooth)/(torch.sum(skel_pred[:,0,:,:])+self.smooth)    
        tsens = (torch.sum(torch.multiply(skel_true, y_pred)[:,0,:,:])+self.smooth)/(torch.sum(skel_true[:,0,:,:])+self.smooth)    
        
        cl_dice = 1.- 2.0*(tprec*tsens)/(tprec+tsens)
        return cl_dice

class BCEDiceLoss(nn.Module):
    def __init__(self, weight=None, reduction='mean'):
        super(BCEDiceLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss(weight=weight, reduction=reduction)
        self.dice = DiceLoss()

    def forward(self, inputs, targets):
        return 0.5 * self.bce(inputs, targets) + 0.5 * self.dice(inputs, targets)

class BCEDiceClDiceLoss(nn.Module):
    def __init__(self, alpha=0.4, beta=0.4, gamma=0.2):
        super(BCEDiceClDiceLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.cldice = soft_cldice()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, inputs, targets):
        # inputs: logits
        probs = torch.sigmoid(inputs)
        
        loss_bce = self.bce(inputs, targets)
        loss_dice = self.dice(inputs, targets)
        loss_cldice = self.cldice(probs, targets)
        
        return self.alpha * loss_bce + self.beta * loss_dice + self.gamma * loss_cldice

