"""把模拟器 rollout（data/sim/rollout_*.npz）导出为可交互 Three.js 3D 网页。

每帧只保留占据体素（occ>0.5），稀疏 JSON 直接内嵌 HTML，双击即可打开：
    python world_model/export_sim_web.py                    # 取最新 rollout
    python world_model/export_sim_web.py --rollout xx.npz --out sim_viewer.html
"""

from __future__ import annotations

import os
import glob
import json
import argparse

import numpy as np

from logging_utils import log
from config import Config

WORLD_SIZE = 8.0  # 与 env.js / scene_raster / simulate.py 一致（[-4, 4]）


def frame_to_voxels(frame: np.ndarray, res: int) -> list[list[int]]:
    """一帧 (4,R,R,R) -> 稀疏体素列表 [[x,y,z,r,g,b], ...]，索引 0..res-1，颜色 0..255。"""
    occ = frame[0] > 0.5
    idx = np.argwhere(occ)  # (N,3) as (x,y,z)
    out = []
    for x, y, z in idx:
        r, g, b = (np.clip(frame[1:, x, y, z], 0, 1) * 255).astype(np.uint8)
        out.append([int(x), int(y), int(z), int(r), int(g), int(b)])
    return out


def export(rollout: str, out_html: str, edits: dict[int, str]):
    log.start("export_sim_web", src=os.path.basename(rollout), out=out_html)
    d = np.load(rollout)
    frames = d["frames"]            # (T+1, 4, R, R, R) 每帧含当步干预后的场景
    lat = d.get("latency_ms", np.array([0.0]))
    T, R = frames.shape[0], frames.shape[-1]
    log.info("export_sim_web", "loaded", frames=T, vox_res=R,
             avg_infer_ms=round(float(np.mean(lat)), 1))

    data = {
        "res": int(R),
        "world": WORLD_SIZE,
        "fps": 30,
        "avg_infer_ms": round(float(np.mean(lat)), 1),
        "edits": {str(k): v for k, v in edits.items()},
        "frames": [frame_to_voxels(frames[i], R) for i in range(T)],
    }
    total_vox = sum(len(f) for f in data["frames"])
    log.info("export_sim_web", "voxels", total=total_vox,
             avg_per_frame=round(total_vox / T, 1))

    with open(os.path.join(os.path.dirname(__file__), "sim_template.html"),
              "r", encoding="utf-8") as fh:
        tpl = fh.read()
    html = tpl.replace("__SIM_DATA__", json.dumps(data, separators=(",", ":")))
    with open(out_html, "w", encoding="utf-8") as fh:
        fh.write(html)
    size_mb = os.path.getsize(out_html) / 1e6
    log.stop("export_sim_web", size_MB=round(size_mb, 2))
    print(f"✅ 导出完成：{out_html}（{T} 帧，共 {total_vox} 个占据体素，{size_mb:.2f} MB）")


def main():
    ap = argparse.ArgumentParser(description="rollout -> 3D 网页查看器")
    ap.add_argument("--rollout", type=str, default=None, help="rollout npz（缺省取最新）")
    ap.add_argument("--out", type=str, default="sim_viewer.html", help="输出 HTML 路径")
    args = ap.parse_args()
    if args.rollout is None:
        cands = sorted(glob.glob(os.path.join(Config().raw_dir, "..", "sim", "rollout_*.npz")))
        if not cands:
            raise SystemExit("❌ 无 rollout，先运行 simulate.py")
        args.rollout = cands[-1]
    # 与 simulate.py --demo 一致的内置干预表（用于网页时间轴标注）
    edits = {40: "paint 红块 (0,0,0)", 80: "shift 推移 (+1,0)"}
    export(args.rollout, args.out, edits)


if __name__ == "__main__":
    main()
