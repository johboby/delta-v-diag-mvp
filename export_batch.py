#!/usr/bin/env python3
"""从 bo_lab_v7 的确定性实验导出真实轨迹批次，供 delta_v_diag.py 诊断。

数据全部来自可复现实验（run_pi35.run_cell2），不构造、不插值、不编造。
每条记录 = 一条 GP-UCB 轨迹：gain_T 为标量标签，dV 为 T 步 ΔV(t) 序列。
"""
from __future__ import annotations
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..", "bo_lab_v7")
sys.path.insert(0, LAB)
import run_pi33 as P33          # noqa: E402
import run_pi34 as P34          # noqa: E402
import run_pi35 as P35          # noqa: E402
import run_pi38 as X            # noqa: E402

SEED0 = 20261230               # 与 pi38.json 同源
N_SEED = 6                     # 演示批次；产品化可放大到 48
OUT = os.path.join(HERE, "data", "demo_batch.json")


def main():
    cells = {}
    for np_ in X.NPS:
        for h in X.HS:
            for gain in X.GAINS:
                cfg, alpha = X.cfg_at(gain, np_, h)
                cells[f"{gain}/{h}/{np_}"] = X.collect(cfg, N_SEED, alpha=alpha)

    rows = []
    for grid, d in cells.items():
        gain_mode, field, np_ = grid.split("/")
        for key, z in sorted(d.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2])):
            fname, seed, w = key
            rows.append({
                "cell": f"{fname}:{seed}:{int(w):+d}",
                "grid": grid,
                "gain_mode": gain_mode,
                "field_type": "lowdim_kernel" if field == "lowrank" else "world_diff",
                "np_scale": int(np_),
                "kernel": "RBF",
                "d": int(P33.FUNCS[fname][1]) if fname in P33.FUNCS else 3,
                "T": len(z["s"]),
                "dV": [float(v) for v in z["s"]],
                "gain_T": float(z["y"]),        # 1.0 / 0.0 标签
                "absorb": float(z["absorb"]),
            })

    out = {
        "schema": "delta-v-diag/batch@1",
        "source": "bo_lab_v7/run_pi38.py · collect() · SEED0=20261230 · n_seed=6",
        "grids": sorted(cells),
        "n_trajectories": len(rows),
        "T": 8,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"导出 {len(rows)} 条真实轨迹 → {OUT}")
    for g in out["grids"]:
        sub = [r for r in rows if r["grid"] == g]
        pos = sum(r["gain_T"] for r in sub)
        print(f"  {g:<24} n={len(sub):>3}  pos={int(pos):>3}  neg={int(len(sub)-pos):>3}")


if __name__ == "__main__":
    main()
