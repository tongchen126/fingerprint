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
from utils import *

def inference(model_id,lora_path,input_image,save_path,prompts,device):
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
        pipe.to(device)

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
        pipe.to(device)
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
        r=16, lora_alpha=64, target_modules=["to_q", "to_k", "to_v"], bias="none"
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
            loss = style_loss + 0.6 * sobel_loss + 0.1 * ssim_loss + 0.3 * mse_loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            if epoch % 2 == 0 and batch_index == 1:
                unet.save_pretrained(model_save_path)
                img_cur_save_path = img_save_path + f'{epoch}/'
                os.makedirs(img_cur_save_path)
                
                append_prompt_to_file(img_cur_save_path + 'prompt.txt',prompts)
                inference(model_id,model_save_path,None,img_cur_save_path + 'noise-',prompts,device)
                
                to_pil_image(pixel_values[0]).save(img_cur_save_path + "i.png")
                inference(model_id,model_save_path,img_cur_save_path + "i.png",img_cur_save_path + 'o-',prompts,device)
                print(f"style_loss{style_loss}, sobel_loss{sobel_loss}, ssim_loss{ssim_loss}, mse_loss{mse_loss}")
                print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

if __name__ == "__main__":
    #model_id = "runwayml/stable-diffusion-v1-5"
    device = 0
    model_id = "/root/workspace/PycharmProjects/hw_fingerprint/saved_path/converted-fingerprint-lora"
    cur_date = str(datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
    model_save_path = "saved_path/" + cur_date
    img_save_path = "tmp/" + cur_date + '/'
    os.makedirs(model_save_path,exist_ok=True)
    os.makedirs(img_save_path,exist_ok=True)
    log_git_changes(model_save_path+'/git.log')
    train(model_id, "./data/",epochs=50,batch_size=8,device=device,model_save_path=model_save_path,img_save_path=img_save_path,use_control_net_for_training=True)
    
    img_inference_save_path = img_save_path + f'inference/'
    os.makedirs(img_inference_save_path)
    all_prompts = generate_fingerprint_prompts()
    inference(model_id,model_save_path,None,img_inference_save_path,all_prompts,device)