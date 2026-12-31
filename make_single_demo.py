#!/usr/bin/env python3
"""从真实演示批次抽取 3 条单轨迹，生成 trajectory@1 输入（不改数据）。

同时输出汇总 demo_singles.json 与 3 个可直接喂给 CLI 的单文件，
使 data/single_*.html 报告的复现输入齐备。
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
batch = json.load(open(os.path.join(D, "demo_batch.json"), encoding="utf-8"))

wanted = ["split/fourier/600", "split/lowrank/600", "joint/fourier/600"]
out = []
for i, g in enumerate(wanted):
    r = next(z for z in batch["rows"] if z["grid"] == g)
    z = {
        "schema": "delta-v-diag/trajectory@1",
        "source": f"bo_lab_v7 演示批次抽取 · cell={r['cell']} · 原数据未改动",
        "cell": r["cell"], "grid": r["grid"],
        "gain_mode": r["gain_mode"], "field_type": r["field_type"],
        "np_scale": r["np_scale"], "kernel": r["kernel"], "d": r["d"],
        "T": r["T"], "dV": r["dV"], "gain_T": r["gain_T"],
    }
    out.append(z)
    json.dump(z, open(os.path.join(D, f"single_{i}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
json.dump(out, open(os.path.join(D, "demo_singles.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"生成 {len(out)} 条单轨迹输入")
for i, z in enumerate(out):
    print(f"  single_{i}.json  {z['grid']:<24} cell={z['cell']:<22} "
          f"末步 ΔV={z['dV'][-1]:+.4f} gain_T={z['gain_T']:.1f}")
