from train import inference
import os
from utils import generate_fingerprint_prompts

if __name__ == "__main__":
       model_id = "/root/workspace/PycharmProjects/hw_fingerprint/saved_path/converted-fingerprint-lora"
       lora_path = "/root/workspace/PycharmProjects/hw_fingerprint/saved_path/2025-08-07 13:18:42.965434"
       OUTPUT_NUM=5000
       OUTPUT_PATH=f'output/{OUTPUT_NUM}/'
       os.makedirs(OUTPUT_PATH,exist_ok=True)
       all_prompts = generate_fingerprint_prompts()
       all_prompts = ((OUTPUT_NUM // len(all_prompts)) + 1) * all_prompts
       inference(model_id,lora_path,None,OUTPUT_PATH,all_prompts)