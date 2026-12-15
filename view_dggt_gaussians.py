"""View DGGT Gaussian PLY snapshots in an existing Viser environment.

Requires numpy and a Viser version exposing SceneApi.add_gaussian_splats.
Use --check to validate files without starting a server.
"""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
from dggt_gaussian_export import SH_C0, read_exported_ply


def quaternion_to_matrix(q):
    # Scalar-first (wxyz), consistent with gsplat and Viser.
    q = np.asarray(q, dtype=np.float32)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    r = np.empty((len(q), 3, 3), dtype=np.float32)
    r[:, 0, 0] = 1 - 2*(y*y + z*z)
    r[:, 0, 1] = 2*(x*y - w*z)
    r[:, 0, 2] = 2*(x*z + w*y)
    r[:, 1, 0] = 2*(x*y + w*z)
    r[:, 1, 1] = 1 - 2*(x*x + z*z)
    r[:, 1, 2] = 2*(y*z - w*x)
    r[:, 2, 0] = 2*(x*z - w*y)
    r[:, 2, 1] = 2*(y*z + w*x)
    r[:, 2, 2] = 1 - 2*(x*x + y*y)
    return r


def load_gaussians(path, min_opacity=0.0, max_gaussians=0):
    v = read_exported_ply(path)
    # Invert the conventional 3DGS serialization exactly once.
    alpha = 1 / (1 + np.exp(-np.clip(v["opacity"], -80, 80)))
    ids = np.flatnonzero(np.isfinite(alpha) & (alpha >= min_opacity))
    eligible = len(ids)
    if max_gaussians and eligible > max_gaussians:
        # Deterministic uniform sampling, for display only. PLY is unchanged.
        ids = np.sort(np.random.default_rng(42).choice(
            ids, size=max_gaussians, replace=False
        ))
    if len(ids) == 0:
        raise ValueError(f"{path}: no Gaussians after opacity filtering")
    v = v[ids]
    xyz = np.stack([v[k] for k in ("x", "y", "z")], axis=-1)
    rgb = np.clip(0.5 + SH_C0 * np.stack(
        [v[f"f_dc_{i}"] for i in range(3)], axis=-1), 0, 1)
    with np.errstate(over="ignore", invalid="ignore"):
        scales = np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], axis=-1))
        q = np.stack([v[f"rot_{i}"] for i in range(4)], axis=-1)
        r = quaternion_to_matrix(q)
        a = r * scales[:, None, :]
        cov = a @ a.transpose(0, 2, 1)
    # Viser packs covariance terms into float16 for WebGL.
    valid = (np.isfinite(xyz).all(1) & np.isfinite(rgb).all(1)
             & np.isfinite(cov).all((1, 2))
             & (np.abs(cov).max((1, 2)) <= np.finfo(np.float16).max))
    if not valid.all():
        print(f"[viewer] Skipping {int((~valid).sum()):,} invalid/overflow splats.",
              flush=True)
    if not valid.any():
        raise ValueError(f"{path}: no displayable Gaussians")
    data = {
        "centers": np.ascontiguousarray(xyz[valid], dtype=np.float32),
        "rgbs": np.ascontiguousarray(rgb[valid], dtype=np.float32),
        "opacities": np.ascontiguousarray(alpha[ids][valid, None], dtype=np.float32),
        "covariances": np.ascontiguousarray(cov[valid], dtype=np.float32),
    }
    print(f"[viewer] {Path(path).name}: displaying {len(data['centers']):,}"
          f" / {eligible:,} above opacity threshold", flush=True)
    return data


def read_camera(path):
    with Path(path).with_suffix(".json").open(encoding="utf-8") as f:
        m = json.load(f)
    c2w = np.asarray(m["camera_to_world"], dtype=np.float64)
    k = np.asarray(m["intrinsics"], dtype=np.float64)
    if (c2w.shape != (4, 4) or k.shape != (3, 3)
            or not np.isfinite(c2w).all() or not np.isfinite(k).all()
            or k[1, 1] <= 0 or m["height"] <= 0 or m["width"] <= 0):
        raise ValueError(f"Invalid camera metadata: {path}")
    return c2w, k, m


def camera_fov(k, m):
    return float(2 * np.arctan(m["height"] / (2 * k[1, 1])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path,
                   help="Directory of exported frame_*.ply files, or one PLY")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", default=8081, type=int)
    p.add_argument("--min-opacity", default=0.01, type=float)
    p.add_argument("--max-gaussians", default=300000, type=int,
                   help="Per-frame preview cap; 0 disables sampling")
    p.add_argument("--check", action="store_true",
                   help="Validate all snapshots and cameras, then exit")
    args = p.parse_args()
    if not 0 <= args.min_opacity <= 1 or args.max_gaussians < 0:
        p.error("Invalid opacity or maximum Gaussian count")
    paths = sorted(args.input.glob("frame_*.ply")) if args.input.is_dir() else [args.input]
    if not paths or any(not path.is_file() for path in paths):
        p.error(f"No PLY snapshots found: {args.input}")
    cameras = {path.stem: read_camera(path) for path in paths}
    if args.check:
        for path in paths:
            v = read_exported_ply(path)
            m = cameras[path.stem][2]
            if len(v) != m["exported_gaussians"]:
                raise ValueError(f"PLY/JSON count mismatch: {path}")
            if not all(np.isfinite(v[name]).all() for name in v.dtype.names):
                raise ValueError(f"Non-finite PLY data: {path}")
            print(f"OK {path.name}: {len(v):,} Gaussians")
        print(f"EXPORT CHECK PASSED: {len(paths)} snapshots")
        return

    import viser
    from viser import transforms as tf
    print("Viser version:", getattr(viser, "__version__", "unknown"))
    if not hasattr(viser.SceneApi, "add_gaussian_splats"):
        raise RuntimeError("Existing Viser lacks add_gaussian_splats; "
                           "do not change the environment before checking its version.")
    by_name = {path.stem: path for path in paths}
    names = tuple(by_name)
    first = names[0]
    initial = load_gaussians(by_name[first], args.min_opacity, args.max_gaussians)
    server = viser.ViserServer(host=args.host, port=args.port)
    lock = threading.RLock()
    first_pose = cameras[first][0]
    server.scene.set_up_direction(tuple(-first_pose[:3, 1]))

    # Draw every predicted camera in the same world coordinates as the PLY.
    first_depths = (initial["centers"] - first_pose[:3, 3]) @ first_pose[:3, 2]
    positive = first_depths[np.isfinite(first_depths) & (first_depths > 1e-5)]
    distance = float(np.median(positive)) if len(positive) else 1.0
    frustum_scale = max(0.015 * distance, 1e-4)
    frustums = []
    for name in names:
        pose, k, m = cameras[name]
        q = tf.SO3.from_matrix(pose[:3, :3]).wxyz
        frustums.append(server.scene.add_camera_frustum(
            f"/cameras/{name}", fov=camera_fov(k, m),
            aspect=m["width"] / m["height"], scale=frustum_scale,
            wxyz=q, position=pose[:3, 3], color=(255, 170, 40), visible=False,
        ))

    state = {
        "name": first,
        "handle": server.scene.add_gaussian_splats("/gaussians", **initial),
    }
    del initial, first_depths, positive
    show_cameras = server.gui.add_checkbox("Show predicted cameras", initial_value=False)
    selector = (server.gui.add_dropdown("Time frame", options=names, initial_value=first)
                if len(names) > 1 else None)
    jump = server.gui.add_button("Go to selected camera")

    def set_camera(client, name):
        pose, k, m = cameras[name]
        position = pose[:3, 3]
        forward = pose[:3, 2]
        client.camera.position = position
        client.camera.look_at = position + distance * forward
        client.camera.up_direction = -pose[:3, 1]
        client.camera.fov = camera_fov(k, m)

    @server.on_client_connect
    def on_connect(client):
        with lock:
            set_camera(client, state["name"])

    @show_cameras.on_update
    def on_show(event):
        for handle in frustums:
            handle.visible = show_cameras.value

    if selector is not None:
        @selector.on_update
        def on_frame(event):
            with lock:
                name = selector.value
                if name == state["name"]:
                    return
                data = load_gaussians(by_name[name], args.min_opacity, args.max_gaussians)
                handle = state["handle"]
                if hasattr(handle, "set_gaussians"):
                    handle.set_gaussians(**data)
                else:
                    # Compatibility path for older Viser.
                    handle.remove()
                    state["handle"] = server.scene.add_gaussian_splats("/gaussians", **data)
                state["name"] = name

    @jump.on_click
    def on_jump(event):
        with lock:
            for client in server.get_clients().values():
                set_camera(client, state["name"])

    print(f"Viewer ready: {len(paths)} snapshots, port {args.port}", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
