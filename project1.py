# pixar_img2img_multi_model.py
import os
import torch
from PIL import Image
from diffusers import StableDiffusionXLImg2ImgPipeline, DPMSolverMultistepScheduler
from safetensors.torch import load_file
import gradio as gr

os.environ['HF_HUB_OFFLINE'] = '1'  # Force offline mode

# ---------- Configuration ----------
MODELS_ROOT = os.environ.get("MODELS_ROOT", "./models")

# Device detection
if torch.cuda.is_available():
    device = "cuda"
    device_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    device_info = f"✅ Using GPU: {device_name} ({vram:.1f}GB VRAM)"
else:
    device = "cpu"
    device_info = "⚠️ Using CPU (Performance will be slower)"
    
torch_dtype = torch.float16 if device == "cuda" else torch.float32
print("\n" + "="*50)
print(device_info)
print("="*50 + "\n")

# Base model path (fixed)
BASE_MODEL_PATH = "models/base_model_diffusers"

# Prompt templates
FIXED_PROMPT = (
    "pixar style, cinematic lighting, big expressive eyes, soft volumetric light, "
    "clean lineart, high detail, warm color grading, adorable character design, ultra-detailed"
)
FIXED_NEGATIVE = "blurry, deformed, watermark, text, lowres, bad anatomy, ugly"

DEFAULT_STRENGTH = 0.7
DEFAULT_GUIDANCE = 7.5
DEFAULT_STEPS = 28
DEFAULT_RESIZE = 768
# ----------------------------------

def list_lora_models():
    """Scan for LoRA models in the models directory"""
    lora_models = []
    if os.path.exists(MODELS_ROOT):
        for model_dir in os.listdir(MODELS_ROOT):
            model_path = os.path.join(MODELS_ROOT, model_dir)
            if os.path.isdir(model_path):
                # Check for .safetensors files in the directory
                for file in os.listdir(model_path):
                    if file.endswith(".safetensors"):
                        lora_models.append(model_dir)
                        break
    return lora_models

AVAILABLE_LORA_MODELS = list_lora_models()
if not AVAILABLE_LORA_MODELS:
    raise RuntimeError(f"No LoRA models found in {MODELS_ROOT}")

# Pipeline cache
pipe_cache = None

def load_pipeline(lora_model_name):
    global pipe_cache
    
    if pipe_cache is not None:
        return pipe_cache

    print(f"\n🔍 Loading base model from {BASE_MODEL_PATH}")
    print(f"➕ Combining with LoRA: {lora_model_name}")
    
    # Load base pipeline
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=torch_dtype,
        safety_checker=None
    )
    
    # Load LoRA weights
    lora_path = os.path.join(MODELS_ROOT, lora_model_name)
    for file in os.listdir(lora_path):
        if file.endswith(".safetensors"):
            pipe.load_lora_weights(os.path.join(lora_path, file))
            break
    
    # Optimizations
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()
    if device == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except:
            pass
    
    pipe = pipe.to(device)
    print(f"🚀 Pipeline ready on {device.upper()}")
    
    pipe_cache = pipe
    return pipe

def prepare_image(img: Image.Image, target_size: int):
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.copy()
    img.thumbnail((target_size, target_size), Image.LANCZOS)
    bg = Image.new("RGB", (target_size, target_size), (255,255,255))
    x = (target_size - img.width)//2
    y = (target_size - img.height)//2
    bg.paste(img, (x,y))
    return bg

def autocrop_image(img: Image.Image, bg_color=(255,255,255)):
    # Konversi ke grayscale untuk deteksi border
    gray = img.convert("L")
    bbox = gray.getbbox()  # bounding box dari area non-putih
    if bbox:
        cropped = img.crop(bbox)
        return cropped
    return img

def infer(lora_model_name, image, strength, guidance, steps, seed, resize):
    print(f"\n⚡ Starting inference on {device.upper()}")
    if device == "cuda":
        print(f"💻 GPU Memory: {torch.cuda.memory_allocated()/1024**3:.1f}GB used")
    
    pipe = load_pipeline(lora_model_name)
    image = prepare_image(image, resize)
    generator = torch.Generator().manual_seed(int(seed)) if str(seed).strip() != "" else None

    with torch.inference_mode():
        out = pipe(
            prompt=FIXED_PROMPT,
            negative_prompt=FIXED_NEGATIVE,
            image=image,
            strength=strength,
            guidance_scale=guidance,
            num_inference_steps=steps,
            generator=generator
        )

    result_img = out.images[0]

    # Autocrop output image
    result_img_cropped = autocrop_image(result_img)

    # Save output
    os.makedirs("outputs", exist_ok=True)
    save_path = os.path.join("outputs", f"pixar_{lora_model_name}_{seed or 'random'}.png")
    result_img_cropped.save(save_path)
    print(f"💾 Saved to {save_path}")
    
    return result_img_cropped


# ---------- Gradio UI ----------
with gr.Blocks(title=f"Pixar-style Converter | {device_info}") as demo:
    gr.Markdown(f"""
    ## Pixar-style Image Converter
    *{device_info}*
    """)
    
    lora_dropdown = gr.Dropdown(
        choices=AVAILABLE_LORA_MODELS,
        value=AVAILABLE_LORA_MODELS[0],
        label="Select Style"
    )

    with gr.Row():
        inp = gr.Image(type="pil", label="Input Image")
        outp = gr.Image(type="pil", label="Output Image")
    with gr.Row():
        strength_s = gr.Slider(0.1, 0.95, DEFAULT_STRENGTH, 0.05, label="Strength")
        guidance_s = gr.Slider(1.0, 15.0, DEFAULT_GUIDANCE, 0.5, label="CFG Scale")
    with gr.Row():
        steps_s = gr.Slider(10, 60, DEFAULT_STEPS, 1, label="Steps")
        resize_s = gr.Slider(256, 1024, DEFAULT_RESIZE, 64, label="Resize (px)")
    seed_txt = gr.Textbox(label="Seed (empty = random)", value="")

    run_btn = gr.Button("Generate", variant="primary")
    run_btn.click(
        fn=infer,
        inputs=[lora_dropdown, inp, strength_s, guidance_s, steps_s, seed_txt, resize_s],
        outputs=[outp]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)