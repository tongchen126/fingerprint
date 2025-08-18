# fine_tune_controlnet_lora.py
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    DDPMScheduler,
    UNet2DConditionModel,
    StableDiffusionPipeline,
    ControlNetModel,
    UNet2DConditionModel,
    DDPMScheduler
)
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
from utils import generate_fingerprint_prompts,StyleLoss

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

def inference(model_id,lora_path,input_image,save_path,prompts):
    if input_image is not None:
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-canny",
            torch_dtype=torch.float16
        )

        # Load your local Stable Diffusion model
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            model_id,
            controlnet=controlnet,
            torch_dtype=torch.float16
        )

        # Load your LoRA weights
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path, is_trainable=False)

        # Move pipeline to GPU
        pipe.to("cuda")

        # Load your control (Canny) image
        control_image = process_condition_image(Image.open(input_image).convert("RGB").resize((512, 512)))
        control_image = to_pil_image(control_image)

        # Generate image
        for i,prompt in enumerate(tqdm(prompts)):
            output = pipe(
                prompt=prompt,
                image=control_image,  # This is the ControlNet input
                num_inference_steps=40
            )
            # Save result
            output.images[0].save(save_path + f"{i}.png")
    else:
        pipe = StableDiffusionPipeline.from_pretrained(model_id,torch_dtype=torch.float16)

        # Load your LoRA weights
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path, is_trainable=False)

        # Move pipeline to GPU
        pipe.to("cuda")
        for i,prompt in enumerate(tqdm(prompts)):
            output = pipe(
                prompt=prompt,
                num_inference_steps=40
            )
            # Save result
            output.images[0].save(save_path + f"{i}.png")

def train(model_id,data_dir,epochs,batch_size=10,device=0,desired_dtype=torch.float16,model_save_path='',img_save_path='',use_control_net_for_training=True):
    controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny", torch_dtype=desired_dtype)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=desired_dtype)

    unet = get_peft_model(unet, LoraConfig(
        r=16, lora_alpha=16, target_modules=["to_q", "to_k", "to_v"], bias="none"
    ))
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=desired_dtype)
    vae = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=desired_dtype).vae
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
    cal_style_loss = StyleLoss()
    # Load your dataset class (make sure it's adapted to use generated prompts)
    dataset = FingerprintDataset(data_dir)  # <- your dataset directory
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    device = f"cuda:{device}"
    unet.to(device)
    controlnet.to(device)
    text_encoder.to(device)
    vae.to(device)
    cal_style_loss.to(device)

    optimizer = torch.optim.Adam(unet.parameters(), lr=1e-4)

    for epoch in range(epochs):
        for batch_index, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch}",)):
            pixel_values = batch["pixel_values"].to(device, dtype=desired_dtype)  # B, 3, 512, 512
            prompts = batch["prompt"]
            canny_imgs = batch["conditioning_image"].to(device, dtype=desired_dtype)
            style_image = batch['style_image'].to(device, dtype=desired_dtype)
            # Tokenize prompts
            inputs = tokenizer(prompts, padding="max_length", max_length=77, return_tensors="pt").to(device)
            text_embeds = text_encoder(**inputs).last_hidden_state

            # Encode input image to latent space
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample() * 0.18215

            # Add noise
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device).long()
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)
            
            # Predict noise with UNet
            if not use_control_net_for_training:
                noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states=text_embeds).sample
            else:
                with torch.no_grad():
                    controlnet_outputs = controlnet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=text_embeds,
                        controlnet_cond=canny_imgs,  # raw control images
                        return_dict=True
                    )
                noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states=text_embeds,
                                down_block_additional_residuals=controlnet_outputs.down_block_res_samples,
                                mid_block_additional_residual=controlnet_outputs.mid_block_res_sample,).sample

            batch_size = noisy_latents.shape[0]
            denoised_latents = torch.zeros_like(noisy_latents)
            
            for i in range(batch_size):
                # Extract single samples
                single_noise_pred = noise_pred[i:i+1]  # Keep batch dimension
                single_timestep = timesteps[i:i+1]     # Keep batch dimension  
                single_noisy_latents = noisy_latents[i:i+1]
                
                # Process single sample
                scheduler_output = scheduler.step(
                    single_noise_pred, 
                    single_timestep, 
                    single_noisy_latents, 
                    return_dict=True
                )
                denoised_latents[i:i+1] = scheduler_output.pred_original_sample

            # Decode to image space for comparison
            decoded_images = vae.decode(denoised_latents / 0.18215).sample
            decoded_images = (decoded_images + 1) / 2  # Convert from [-1,1] to [0,1]
            decoded_images = decoded_images.clamp(0, 1)
                
            # Structure loss
            style_weight = 1e3  
            style_loss = style_weight * cal_style_loss(decoded_images.float(),style_image.float())
            sobel_loss = cal_sobel_edge_mse_loss(decoded_images.float(), pixel_values.float())
            ssim_loss = cal_ssim_loss(decoded_images.float(), pixel_values.float())
            mse_loss = F.mse_loss(decoded_images.float(), pixel_values.float())
            loss = style_loss + 0.5 * sobel_loss + 0.4 * ssim_loss + 0.1 * mse_loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            if epoch % 2 == 0 and batch_index == 1:
                unet.save_pretrained(model_save_path)
                img_cur_save_path = img_save_path + f'{epoch}/'
                os.makedirs(img_cur_save_path)
                
                append_prompt_to_file(img_cur_save_path + 'prompt.txt',prompts)
                inference(model_id,model_save_path,None,img_cur_save_path + 'noise-',prompts)
                
                to_pil_image(pixel_values[0]).save(img_cur_save_path + "i.png")
                inference(model_id,model_save_path,img_cur_save_path + "i.png",img_cur_save_path + 'o-',prompts)
                print(f"style_loss{style_loss}, sobel_loss{sobel_loss}, ssim_loss{ssim_loss}, mse_loss{mse_loss}")
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

if __name__ == "__main__":
    #model_id = "runwayml/stable-diffusion-v1-5"
    model_id = "/root/workspace/PycharmProjects/hw_fingerprint/saved_path/converted-fingerprint-lora"
    cur_date = str(datetime.datetime.now())
    model_save_path = "saved_path/" + cur_date
    img_save_path = "tmp/" + cur_date + '/'
    os.makedirs(img_save_path,exist_ok=True)
    train(model_id, "./data/",epochs=50,batch_size=10,device=0,model_save_path=model_save_path,img_save_path=img_save_path,use_control_net_for_training=True)
    img_inference_save_path = img_save_path + f'inference/'
    os.makedirs(img_inference_save_path)
    all_prompts = generate_fingerprint_prompts()
    inference(model_id,model_save_path,None,img_inference_save_path,all_prompts)