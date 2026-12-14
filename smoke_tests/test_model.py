import time
import torch
from dggt.models.vggt import VGGT

device = "cuda"

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))

print("\n[1/4] Initializing DGGT model...")
model = VGGT()

params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {params / 1e9:.3f} B")

print("\n[2/4] Loading checkpoint...")

checkpoint = torch.load(
    "pretrained/model_latest_waymo.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint, strict=True)
del checkpoint

model = model.to(device).eval()

print("Checkpoint loaded successfully")

print("\n[3/4] Creating test images...")

torch.manual_seed(42)

images = torch.rand(
    1, 2, 3, 294, 518,
    device=device,
    dtype=torch.float32
)

print("Input shape:", images.shape)

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

start = time.perf_counter()

print("\n[4/4] Running inference...")

with torch.no_grad():
    predictions = model(images)

torch.cuda.synchronize()

elapsed = time.perf_counter() - start

print("\n========== Predictions ==========")

for key, value in predictions.items():
    if isinstance(value, torch.Tensor):
        print(
            f"{key:25s}",
            tuple(value.shape),
            value.dtype
        )
        assert torch.isfinite(value).all(), key

required = [
    "pose_enc",
    "world_points",
    "gs_map",
    "dynamic_conf",
    "depth",
]

for key in required:
    assert key in predictions, key

print("\n========== Performance ==========")
print(f"Inference time: {elapsed:.3f} s")
print(
    "Peak GPU memory: %.2f GiB" %
    (torch.cuda.max_memory_allocated() / 1024**3)
)

print("\nDGGT MODEL FORWARD PASSED")
