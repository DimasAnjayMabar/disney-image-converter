import os
import torch
import requests
from diffusers.pipelines.stable_diffusion.convert_from_ckpt import download_from_original_stable_diffusion_ckpt
import peft

# --- Config ---
CKPT_PATH = r"models/base_model/base.safetensors"
CONFIG_PATH = r"models/sd_xl_base.yaml"
OUTPUT_PATH = r"models/base_model_diffusers"

# --- Device Detection ---
if torch.cuda.is_available():
    device = "cuda"
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
    print(f"✅ Using GPU: {torch.cuda.get_device_name(0)} ({vram:.1f}GB VRAM)")
else:
    device = "cpu"
    print("⚠️ Using CPU (Conversion will be slower)")

# --- Download Config ---
if not os.path.exists(CONFIG_PATH):
    config_url = "https://raw.githubusercontent.com/Stability-AI/generative-models/main/configs/inference/sd_xl_base.yaml"
    print(f"📥 Downloading SDXL config from {config_url}...")
    r = requests.get(config_url)
    r.raise_for_status()
    with open(CONFIG_PATH, "wb") as f:
        f.write(r.content)

# --- Conversion ---
print(f"\n🔄 Converting {CKPT_PATH} (Device: {device.upper()})...")
try:
    # Conversion with progress feedback
    with torch.inference_mode():
        pipe = download_from_original_stable_diffusion_ckpt(
            checkpoint_path_or_dict=CKPT_PATH,
            original_config_file=CONFIG_PATH,
            model_type="SDXL",
            from_safetensors=True,
            device=device,
            load_safety_checker=False,
        )
        
        # Post-conversion optimization
        print(f"⚡ Converting to float16 for memory efficiency...")
        pipe = pipe.to(torch.float16)
        
        print(f"💾 Saving to {OUTPUT_PATH}...")
        pipe.save_pretrained(OUTPUT_PATH, safe_serialization=True)
        
    print(f"\n✅ Conversion successful! Model saved to {OUTPUT_PATH}")
    print(f"Final device: {next(pipe.unet.parameters()).device}")

except RuntimeError as e:
    if "CUDA out of memory" in str(e):
        print("\n❌ GPU Out of Memory! Try:")
        print("1. Close other GPU applications")
        print("2. Restart your computer")
        print("3. Run with device='cpu'")
    raise