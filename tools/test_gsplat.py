import torch
import gsplat
from gsplat import rasterization

print("========== Environment ==========")
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("gsplat:", gsplat.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("Capability:", torch.cuda.get_device_capability(0))

device = "cuda"

means = torch.tensor(
    [[0., 0., 3.]], device=device
)

quats = torch.tensor(
    [[1., 0., 0., 0.]], device=device
)

scales = torch.tensor(
    [[0.1, 0.1, 0.1]], device=device
)

opacities = torch.tensor(
    [0.8], device=device
)

colors = torch.tensor(
    [[1., 0., 0.]], device=device
)

viewmats = torch.eye(4, device=device)[None]

Ks = torch.tensor(
    [
        [100., 0., 32.],
        [0., 100., 32.],
        [0., 0., 1.]
    ],
    device=device
)[None]

print("\n========== Rasterization ==========")

renders, alphas, meta = rasterization(
    means=means,
    quats=quats,
    scales=scales,
    opacities=opacities,
    colors=colors,
    viewmats=viewmats,
    Ks=Ks,
    width=64,
    height=64
)

torch.cuda.synchronize()

assert torch.isfinite(renders).all()
assert renders.max().item() > 0

print("Render shape:", renders.shape)
print("Alpha shape:", alphas.shape)
print("Max pixel value:", renders.max().item())

print("\nGSPLAT CUDA TEST PASSED")
