import argparse
from pathlib import Path

import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
args = parser.parse_args()

root = Path(args.root)
out = root / "comparison"
out.mkdir(parents=True, exist_ok=True)

ratios = [1, 2, 5, 10]

try:
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
except OSError:
    font = ImageFont.load_default()


def load_frame(name, idx):
    path = root / name / "001" / f"view_{idx:04d}.png"
    with Image.open(path) as img:
        return img.convert("RGB")


def make_comparison(idx):
    ref = load_frame("center", idx)
    w, h = ref.size

    gap = 8
    label_h = 32

    canvas = Image.new(
        "RGB",
        (3 * w + 4 * gap,
         4 * (h + label_h) + 5 * gap),
        (24, 29, 36)
    )

    draw = ImageDraw.Draw(canvas)

    for row, ratio in enumerate(ratios):
        configs = [
            (f"left_{ratio:02d}", f"Left -{ratio}%"),
            ("center", "Original 0%"),
            (f"right_{ratio:02d}", f"Right +{ratio}%")
        ]

        for col, (name, label) in enumerate(configs):
            img = load_frame(name, idx)

            if img.size != (w, h):
                raise ValueError(f"Image size mismatch: {name}")

            x = gap + col * (w + gap)
            y = gap + row * (h + label_h + gap)

            draw.text(
                (x + 8, y + 5),
                label,
                fill=(235, 240, 245),
                font=font
            )

            canvas.paste(img, (x, y + label_h))

    return canvas


# Save lossless comparison images.
for idx in range(64):
    canvas = make_comparison(idx)
    path = out / f"comparison_{idx:04d}.png"
    canvas.save(path)
    print("Saved:", path)


# Create synchronized comparison video.
video_path = out / "nvs_comparison.mp4"

with imageio.get_writer(
    video_path,
    fps=8,
    codec="libx264",
    macro_block_size=2
) as writer:
    for idx in range(64):
        writer.append_data(
            np.asarray(make_comparison(idx))
        )

print("Saved:", video_path)
print("NVS COMPARISON COMPLETED")
