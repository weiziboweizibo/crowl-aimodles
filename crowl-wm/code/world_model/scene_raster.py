"""结构化 3D 状态 -> 3D 体素网格（"真 3D 场景"张量）。

输入来自 Three.js 环境（env.js）每步输出的 JSON：
    {
      "objects": [
        {"type": str, "pos": [x,y,z], "quat": [x,y,z,w],
         "size": [sx,sy,sz], "color": [r,g,b]},
        ...
      ]
    }
输出：(C=4, R, R, R) float32 体素网格，通道 = [occupancy, r, g, b]。

注：这是 3D 潜空间世界模型的"观测"。tri-plane / 3DGS 解码器可作为
升级路径直接替换 Decoder3D，本文件只负责把真 3D 状态变成可训练张量。
"""

from __future__ import annotations

import numpy as np
from logging_utils import log


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """四元数 [x,y,z,w] -> 3x3 旋转矩阵。"""
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w) + 1e-8
    x, y, z, w = (np.array([x, y, z, w]) / n)[:3].tolist() + [w / n]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def state_to_voxel(objects: list[dict], vox_res: int = 24,
                   world_size: float = 8.0) -> np.ndarray:
    """把物体列表栅格化为 (4, R, R, R) 体素网格。"""
    log.call("state_to_voxel", n_objects=len(objects), vox_res=vox_res)
    grid = np.zeros((4, vox_res, vox_res, vox_res), dtype=np.float32)
    # 体素中心坐标（世界系，[-world_size/2, world_size/2]）
    coords = np.linspace(-world_size / 2, world_size / 2, vox_res)
    cx, cy, cz = np.meshgrid(coords, coords, coords, indexing="ij")
    world_pts = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1)  # (N,3)

    for obj in objects:
        pos = np.array(obj["pos"], dtype=np.float32)
        quat = np.array(obj.get("quat", [0, 0, 0, 1]), dtype=np.float32)
        size = np.array(obj["size"], dtype=np.float32)
        color = np.array(obj.get("color", [0.8, 0.8, 0.8]), dtype=np.float32)
        R = _quat_to_matrix(quat)
        # 世界点 -> 物体局部
        local = (world_pts - pos) @ R.T  # (N,3)
        radius = obj.get("radius")
        if radius is not None:
            # 球体（orb 等自主动力学物体）：按欧氏距离判定
            inside = np.linalg.norm(local, axis=1) <= float(radius)
        else:
            half = size / 2.0
            inside = (np.abs(local) <= half).all(axis=1)
        idx = np.where(inside)[0]
        if len(idx) == 0:
            continue
        gi = idx // (vox_res * vox_res)
        rem = idx % (vox_res * vox_res)
        gj = rem // vox_res
        gk = rem % vox_res
        grid[0, gi, gj, gk] = 1.0
        grid[1, gi, gj, gk] = color[0]
        grid[2, gi, gj, gk] = color[1]
        grid[3, gi, gj, gk] = color[2]
    return grid


def voxel_to_png(vox: np.ndarray, axis: int = 0, threshold: float = 0.5):
    """可视化辅助：沿某轴投影occupancy+rgb为 RGB 图像 (R,R,3) uint8。"""
    occ = vox[0]
    rgb = vox[1:4]
    proj_occ = (occ > threshold).any(axis=axis)
    proj_rgb = rgb.max(axis=axis + 1) if axis == 0 else rgb.max(axis=axis)
    out = np.zeros((*proj_occ.shape, 3), dtype=np.float32)
    out[proj_occ] = proj_rgb.transpose(1, 2, 0)[proj_occ] if axis == 0 else proj_rgb.transpose(1, 2, 0)[proj_occ]
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


if __name__ == "__main__":
    demo = [{"type": "box", "pos": [0, 0, 0], "quat": [0, 0, 0, 1],
             "size": [2, 2, 2], "color": [1.0, 0.2, 0.2]}]
    v = state_to_voxel(demo, vox_res=24)
    print("voxel shape:", v.shape, "occupied voxels:", int(v[0].sum()))
