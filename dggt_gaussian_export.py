"""Export DGGT mode-2 render snapshots to degree-0 3DGS PLY + camera JSON.

Run this file once to create an instrumented COPY of the working inference script.
Only NumPy is required in addition to the existing inference environment.
"""
import argparse
import ast
import json
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
FIELDS = (
    "x", "y", "z", "nx", "ny", "nz",
    "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
)
DTYPE = np.dtype([(name, "<f4") for name in FIELDS])


def as_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def export_snapshot(*, output_path, scene_idx, frame_index, start_idx,
                    timestamp, means, quats, scales, opacities, colors,
                    viewmats, Ks, width, height):
    """Inputs are the activated parameters used by gsplat, not raw network logits."""
    folder = Path(output_path) / f"{int(scene_idx):03d}" / "gaussians"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"frame_{int(frame_index):04d}.ply"

    xyz = as_numpy(means)
    q = as_numpy(quats)
    s = as_numpy(scales)
    a = as_numpy(opacities).reshape(-1)
    rgb = as_numpy(colors)
    n = len(xyz)
    if (xyz.shape != (n, 3) or q.shape != (n, 4)
            or s.shape != (n, 3) or a.shape != (n,)
            or rgb.shape != (n, 3)):
        raise ValueError("Unexpected gsplat tensor shapes: "
                         f"{xyz.shape}, {q.shape}, {s.shape}, {a.shape}, {rgb.shape}")

    w2c = as_numpy(viewmats)
    k = as_numpy(Ks)
    if w2c.shape != (1, 4, 4) or k.shape != (1, 3, 3):
        raise ValueError(f"Expected one camera per snapshot: {w2c.shape}, {k.shape}")
    if not np.isfinite(w2c).all() or not np.isfinite(k).all():
        raise ValueError("Non-finite predicted camera parameters")
    c2w = np.linalg.inv(w2c[0])
    t = float(as_numpy(timestamp).item())
    if not np.isfinite(t):
        raise ValueError("Non-finite timestamp")

    qnorm = np.linalg.norm(q, axis=1)
    valid = (
        np.isfinite(xyz).all(1) & np.isfinite(q).all(1)
        & np.isfinite(s).all(1) & np.isfinite(a) & np.isfinite(rgb).all(1)
        & np.isfinite(qnorm) & (qnorm > 1e-12)
        & (s > 0).all(1) & (a > 0)
    )
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise ValueError("No valid positive-opacity Gaussians to export")
    xyz, q, s, a, rgb = xyz[valid], q[valid], s[valid], a[valid], rgb[valid]
    q /= qnorm[valid, None]
    # Conventional 3DGS PLY stores RGB as SH DC, scale as log(s),
    # and alpha as logit(alpha). The renderer already applied activations.
    rgb_clipped = int(np.count_nonzero((rgb < 0) | (rgb > 1)))
    alpha_clipped = int(np.count_nonzero((a < 1e-6) | (a > 1 - 1e-6)))
    dc = (np.clip(rgb, 0, 1) - 0.5) / SH_C0
    a = np.clip(a, 1e-6, 1 - 1e-6)
    logit = np.log(a) - np.log1p(-a)
    log_s = np.log(s)

    vertices = np.zeros(n_valid, dtype=DTYPE)
    for i, name in enumerate(("x", "y", "z")):
        vertices[name] = xyz[:, i]
    for i in range(3):
        vertices[f"f_dc_{i}"] = dc[:, i]
        vertices[f"scale_{i}"] = log_s[:, i]
    vertices["opacity"] = logit
    for i in range(4):
        vertices[f"rot_{i}"] = q[:, i]

    header = [
        "ply", "format binary_little_endian 1.0",
        "comment DGGT per-time render snapshot, SH degree 0",
        f"element vertex {n_valid}",
        *(f"property float {name}" for name in FIELDS),
        "end_header",
    ]
    tmp = path.with_suffix(".ply.tmp")
    with tmp.open("wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        vertices.tofile(f)
    tmp.replace(path)

    metadata = {
        "frame_index": int(frame_index),
        "start_idx": int(start_idx),
        "timestamp": t,
        "width": int(width),
        "height": int(height),
        "world_to_camera": w2c[0].tolist(),
        "camera_to_world": c2w.tolist(),
        "intrinsics": k[0].tolist(),
        "camera_convention": "OpenCV: x right, y down, z forward",
        "coordinates": "DGGT predicted world coordinates; not metric-aligned",
        "sh_degree": 0,
        "input_gaussians": n,
        "exported_gaussians": n_valid,
        "dropped_invalid_or_zero_alpha": n - n_valid,
        "clipped_rgb_components": rgb_clipped,
        "clipped_alpha_count": alpha_clipped,
        "sky_model_included": False,
    }
    sidecar = path.with_suffix(".json")
    tmp_json = sidecar.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    tmp_json.replace(sidecar)
    print(f"[PLY] {path}: {n_valid:,}/{n:,} Gaussians "
          f"(dropped {n-n_valid:,}, RGB clipped {rgb_clipped:,}, alpha clipped {alpha_clipped:,})",
          flush=True)


def read_exported_ply(path):
    """Read this exporter's exact binary PLY layout; no plyfile dependency."""
    with Path(path).open("rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"Not a PLY: {path}")
        if f.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError("Expected binary little-endian PLY")
        n = None
        properties = []
        for _ in range(128):
            line = f.readline()
            if not line:
                raise ValueError("Truncated PLY header")
            parts = line.decode("ascii").split()
            if not parts or parts[0] == "comment":
                continue
            if parts[0] == "element":
                if len(parts) != 3 or parts[1] != "vertex" or n is not None:
                    raise ValueError("Unsupported PLY elements")
                n = int(parts[2])
            elif parts[0] == "property":
                if len(parts) != 3 or parts[1] != "float":
                    raise ValueError("Unexpected PLY property")
                properties.append(parts[2])
            elif parts[0] == "end_header":
                break
            else:
                raise ValueError(f"Unexpected header line: {parts}")
        else:
            raise ValueError("No end_header")
        if n is None or n < 1 or tuple(properties) != FIELDS:
            raise ValueError("Not the expected DGGT Gaussian PLY format")
        data = np.fromfile(f, dtype=DTYPE, count=n)
        if len(data) != n or f.read(1):
            raise ValueError("PLY payload size does not match its header")
    return data


def is_mode2(node):
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return (isinstance(test, ast.Compare)
            and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
            and ast.unparse(test.left) == "args.mode"
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == 2)


def patch_inference(source, destination):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination must differ")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    text = source.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(source))
    parents = {child: node for node in ast.walk(tree)
               for child in ast.iter_child_nodes(node)}
    required = ("means", "quats", "scales", "opacities", "colors",
                "viewmats", "Ks", "width", "height")
    candidates = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "rasterization":
            continue
        stmt = parents.get(node)
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign)) or stmt.value is not node:
            continue
        # Require an enclosing mode-2 *body* and the existing idx frame loop.
        child, parent = stmt, parents.get(stmt)
        mode2, frame_loop = False, False
        while parent is not None:
            if is_mode2(parent) and child in parent.body:
                mode2 = True
            if (isinstance(parent, ast.For)
                    and isinstance(parent.target, ast.Name)
                    and parent.target.id == "idx" and child in parent.body):
                frame_loop = True
            child, parent = parent, parents.get(parent)
        kw = {item.arg: item.value for item in node.keywords}
        if mode2 and frame_loop and all(name in kw for name in required):
            candidates.append((stmt, kw))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one mode-2 rasterization in the idx loop; "
            f"found {len(candidates)}. No file written. Inspect your local script."
        )
    stmt, kw = candidates[0]
    lines = text.splitlines(keepends=True)
    at = stmt.lineno - 1
    indent = lines[at][:len(lines[at]) - len(lines[at].lstrip(" \t"))]
    block = [
        "from dggt_gaussian_export import export_snapshot\n",
        "export_snapshot(\n",
        "    output_path=args.output_path, scene_idx=scene_idx,\n",
        "    frame_index=idx, start_idx=args.start_idx, timestamp=timestamps[idx],\n",
        *(f"    {name}={ast.unparse(kw[name])},\n" for name in required),
        ")\n",
    ]
    lines[at:at] = [indent + line for line in block]
    patched = "".join(lines)
    compile(patched, str(destination), "exec")
    destination.write_text(patched, encoding="utf-8")
    print(f"PATCH OK: {source} -> {destination}")
    print(f"Inserted export before mode-2 rasterization at source line {stmt.lineno}.")
    print("Original inference source unchanged.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="inference_street_smoke.py")
    p.add_argument("--destination", default="inference_export_ply.py")
    a = p.parse_args()
    patch_inference(a.source, a.destination)


if __name__ == "__main__":
    main()
