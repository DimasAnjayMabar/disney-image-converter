from safetensors.torch import load_file

def check_lora_file(path):
    keys = list(load_file(path).keys())
    print("Keys in checkpoint:", keys)
    
    lora_keys = [k for k in keys if "lora" in k.lower()]
    if lora_keys:
        print("Looks like a valid LoRA checkpoint.")
    else:
        print("No typical LoRA keys found. This might not be a valid LoRA checkpoint.")

check_lora_file("models/pixar-sdxl-lora/PixarXL.safetensors")

# from safetensors.torch import load_file
# keys = list(load_file("models/base_model/base.safetensors").keys())
# print(keys)

