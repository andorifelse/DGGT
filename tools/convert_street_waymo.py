import argparse
from pathlib import Path
import numpy as np
from PIL import Image


def make_link(src, dst):
    src = src.resolve()

    if not src.exists():
        raise FileNotFoundError(src)

    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.is_symlink() and dst.resolve() == src:
        return

    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)

    dst.symlink_to(src)


def convert_depth(src, dst, height, width):
    # Only load trusted, locally generated Street Gaussians data.
    data = np.load(src, allow_pickle=True).item()

    mask = np.asarray(data["mask"], dtype=bool)
    values = np.asarray(data["value"], dtype=np.float32).reshape(-1)

    assert mask.shape == (height, width), mask.shape
    assert mask.sum() == len(values)

    depth = np.zeros((height, width), dtype=np.float32)
    depth[mask] = values

    depth[~np.isfinite(depth)] = 0
    depth[depth <= 0] = 0

    # Channel 0: real LiDAR depth.
    # Channels 1-3: placeholder, NOT real scene flow.
    depth_flow = np.zeros(
        (height, width, 4),
        dtype=np.float32
    )

    depth_flow[..., 0] = depth

    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, depth_flow)

    valid = depth > 0

    print(
        f"  Depth shape: {depth_flow.shape}, "
        f"valid pixels: {valid.sum()}"
    )

    if valid.any():
        print(
            f"  Depth range: "
            f"{depth[valid].min():.3f} - "
            f"{depth[valid].max():.3f} m"
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--scene", default="002")
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--start", type=int, default=0)

    args = parser.parse_args()

    src = Path(args.src) / args.scene
    dst = Path(args.dst) / args.scene

    print("Source:", src)
    print("Target:", dst)

    assert src.is_dir()
    assert src.resolve() != dst.resolve()

    for frame in range(args.start, args.start + args.frames):
        stem = f"{frame:06d}_0"

        image_path = src / "images" / f"{stem}.png"
        sky_path = src / "sky_mask" / f"{stem}.png"
        dynamic_path = src / "dynamic_mask" / f"{stem}.png"
        depth_path = src / "lidar_depth" / f"{stem}.npy"

        for p in [
            image_path,
            sky_path,
            dynamic_path,
            depth_path
        ]:
            assert p.is_file(), f"Missing file: {p}"

        with Image.open(image_path) as im:
            width, height = im.size

        for mask_path in [sky_path, dynamic_path]:
            with Image.open(mask_path) as im:
                assert im.size == (width, height)

        print(f"\nProcessing frame: {stem}")

        make_link(
            image_path,
            dst / "images" / image_path.name
        )

        make_link(
            sky_path,
            dst / "sky_masks" / sky_path.name
        )

        make_link(
            dynamic_path,
            dst / "fine_dynamic_masks" / "all" / dynamic_path.name
        )

        convert_depth(
            depth_path,
            dst / "depth_flows_4" / f"{stem}.npy",
            height,
            width
        )

        # Link only vehicle poses, not per-camera poses.
        pose_path = src / "ego_pose" / f"{frame:06d}.txt"

        make_link(
            pose_path,
            dst / "ego_pose" / pose_path.name
        )

    for folder in ["intrinsics", "extrinsics"]:
        make_link(src / folder, dst / folder)

    print("\n" + "=" * 60)
    print("STREET WAYMO CONVERSION PASSED")
    print("Output:", dst)
    print("=" * 60)


if __name__ == "__main__":
    main()
