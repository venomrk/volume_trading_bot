import os
# Set env var BEFORE importing huggingface_hub
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

from huggingface_hub import snapshot_download
import time

print("Starting high-speed download with hf_transfer...")
start_time = time.time()
try:
    snapshot_download(
        repo_id="Qwen/Qwen2.5-0.5B-Instruct",
        local_dir="models/Qwen2.5-0.5B-Instruct",
        ignore_patterns=["*.pt", "*.bin"] # Prefer safetensors
    )
    print(f"Download complete in {time.time() - start_time:.2f} seconds.")
except Exception as e:
    print(f"Download failed: {e}")
