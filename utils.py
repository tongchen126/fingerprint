import itertools
import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
import datetime
from diffusers.utils import load_image
from peft import get_peft_model, LoraConfig
from transformers import CLIPTokenizer, CLIPTextModel
from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np
import os
from PIL import Image
from pathlib import Path
import random
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import ToPILImage
from torchvision.transforms.functional import to_pil_image
import cv2
from tqdm import tqdm
from pytorch_msssim import ssim
from torchvision import transforms
from peft import PeftModel
from datasets import load_dataset

def log_git_changes(path):
    os.system(f"git log -1 > {path}")
    os.system(f"git diff >> {path}")
    
def generate_fingerprint_prompts(
    acquisition_types=["rolled", "slap", "swipe", "contactless", "latent"],
    classes=["whorl", "plain arch", "tented arch", "left loop", "right loop"],
    qualities=["high","low", "average"],
    sensing_types=["FTIR optical", "direct-view optical", "multispectral optical", "capacitive", "thermal"]):
    """
    Generates all combinations of fingerprint prompt strings from the provided keyword lists.
    
    Returns:
        List of strings, each formatted as:
        "a {acquisition} fingerprint image, {class} pattern, {quality} quality, {sensor}, {sensing}"
    """
    prompts = []
    for acquisition, cls, quality, sensing in itertools.product(
        acquisition_types, classes, qualities, sensing_types
    ):
        prompt = f"This is a fingerprint image. The detailed description of the fingerprint is: A {acquisition} fingerprint image, {cls} pattern, {quality} quality, {sensing}"
        prompts.append(prompt)
    return prompts


# --------- Shallow VGG ---------
class ShallowVGG(nn.Module):
    def __init__(self):
        super().__init__()
        # Keep only the first 11 layers (up to relu3_1)
        self.vgg = nn.Sequential(*list(models.vgg19(pretrained=True).features.children())[:11])
        for param in self.vgg.parameters():
            param.requires_grad = False

    def forward(self, x):
        features = []
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in {1, 6, 11}:  # relu1_1, relu2_1, relu3_1
                features.append(x)
        return features

# --------- Gram Matrix Function ---------
def gram_matrix(feat):
    B, C, H, W = feat.shape
    feat = feat.view(B, C, H * W)
    gram = torch.bmm(feat, feat.transpose(1, 2))  # B x C x C
    return gram / (C * H * W)

# --------- Style Loss Function ---------
class StyleLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor = ShallowVGG()

    def forward(self, decoded, style):
        # Normalize to match VGG expectations
        mean = torch.tensor([0.485, 0.456, 0.406], device=decoded.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=decoded.device).view(1, 3, 1, 1)
        decoded = (decoded - mean) / std
        style = (style - mean) / std

        # Extract features
        decoded_feats = self.feature_extractor(decoded)
        style_feats = self.feature_extractor(style)

        # Compute style loss from Gram matrices
        loss = 0.0
        for df, sf in zip(decoded_feats, style_feats):
            G_dec = gram_matrix(df)
            G_style = gram_matrix(sf)
            loss += nn.functional.mse_loss(G_dec, G_style)

        return loss

def collate_fn(batch):
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    prompts = [item["prompt"] for item in batch]
    conditioning_image = torch.stack([item["conditioning_image"] for item in batch])
    style_image = torch.stack([item["style_image"] for item in batch])
    return {"pixel_values": pixel_values, "prompt": prompts,"conditioning_image":conditioning_image,"style_image":style_image}

def process_condition_image(image: Image.Image) -> torch.Tensor:
    image = np.array(image.convert("RGB"))  # Convert to RGB
    image = cv2.Canny(image, 100, 200)  # Apply Canny edge detection
    image = np.expand_dims(image, axis=2)  # [H, W] → [H, W, 1]
    image = np.repeat(image, 3, axis=2)    # [H, W, 1] → [H, W, 3]
    image = image.astype(np.float32) / 255.0  # Scale to [0, 1]
    image = torch.from_numpy(image).permute(2, 0, 1)  # [H, W, 3] → [3, H, W]
    return image

def append_prompt_to_file(file,prompts):
    with open(file,"a") as f:
        for prompt in prompts:
            f.write(prompt + "\n")
        
class FingerprintDataset(Dataset):
    def __init__(self, data_dir, size=512):
        """
        Args:
            data_dir (str): Root directory containing .tif images (possibly in subfolders)
            size (int): Target image size (square)
        """
        self.size = size
        self.image_paths = list(Path(data_dir).rglob("*.tif"))
        if not self.image_paths:
            raise ValueError(f"No .tif images found in {data_dir}")

        self.style_dataset = load_dataset("dream-textures/textures-color-1k", split="train")
        self.transform = transforms.Compose([
            #transforms.RandomRotation(degrees=10),  # Small rotations
            transforms.ColorJitter(brightness=0.1, contrast=0.1),  # Subtle lighting variation
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),  # Random blur
            transforms.ToTensor(),  # Converts to [0,1] float tensor and permutes automatically
        ])

    def __len__(self):
        return len(self.image_paths)

    def generate_prompt(self):
        """
        Randomly generate a descriptive prompt for a fingerprint image.
        """
        return "This is a fingerprint image."

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        #prompt = self.generate_prompt()

        image = Image.open(image_path).convert("RGB").resize((self.size, self.size))
        cond_image = process_condition_image(image)
        image = self.transform(image)
        tex = None
        while tex is None:
            try:
                tex = random.choice(self.style_dataset)
            except Exception:
                continue
        style_image = transforms.ToTensor()(tex["image"].convert("RGB"))  # PIL image
        style_text = tex["text"]    # style description
        prompt = f"{style_text} fingerprint, high detail"
        
        return {
            "pixel_values": image,
            "prompt": prompt,
            "conditioning_image": cond_image,
            "style_image": style_image
        }

def to_canny(batch_img):
    canny_list = []
    for im in batch_img:
        im_np = to_pil_image(im.cpu()).convert("L")
        im_np = np.array(im_np)
        edges = cv2.Canny(im_np, 100, 200) / 255.0
        canny_list.append(edges)
    edges_batch = torch.tensor(np.stack(canny_list),dtype=batch_img.dtype)
    return edges_batch.unsqueeze(1).to(batch_img.device)
def canny_structure_loss(img1, img2):
    # Shape: (B, 1, H, W)
    edge1 = to_canny(img1)
    edge2 = to_canny(img2)
    return F.mse_loss(edge1, edge2)

def cal_ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Computes SSIM-based structure loss.
    Args:
        pred: Tensor of shape (B, C, H, W), values in [0, 1]
        target: Tensor of shape (B, C, H, W), values in [0, 1]
    Returns:
        Scalar tensor with SSIM-based loss.
    """
    return 1.0 - ssim(pred, target, data_range=1.0, size_average=True)

def cal_sobel_edge_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Computes MSE loss between Sobel edge maps of predicted and target images.
    Args:
        pred: Tensor of shape (B, C, H, W)
        target: Tensor of shape (B, C, H, W)
    Returns:
        Scalar tensor with MSE loss between edge maps.
    """
    def sobel_edges(img):
        if img.shape[1] > 1:
            img = img.mean(1, keepdim=True)  # Convert to grayscale

        sobel_x = torch.tensor(
            [[-1., 0., 1.],
             [-2., 0., 2.],
             [-1., 0., 1.]], device=img.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1., -2., -1.],
             [ 0.,  0.,  0.],
             [ 1.,  2.,  1.]], device=img.device).view(1, 1, 3, 3)

        grad_x = F.conv2d(img, sobel_x, padding=1)
        grad_y = F.conv2d(img, sobel_y, padding=1)
        grad = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)
        return grad

    pred_edges = sobel_edges(pred)
    target_edges = sobel_edges(target)

    return F.mse_loss(pred_edges, target_edges)