#!/usr/bin/env python3
"""从研究主检验与分析结果导出只读经验校准基线。

数据来源：
  · bo_lab_v7/results/pi38.json · e90.primary（n_seed=48，672 配对）
  · data/calibration_diagnostics.json（嵌套收敛、弃权主判据）
  · data/abstain_exploratory.json（探索性逐格 Holm 线索）

该基线只读，不参与打分、不重拟合、不与演示批次 n_seed=6 的数值横比。
"""
from __future__ import annotations
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "bo_lab_v7", "results", "pi38.json")
DIAG = os.path.join(HERE, "data", "calibration_diagnostics.json")
EXPL = os.path.join(HERE, "data", "abstain_exploratory.json")
OUT = os.path.join(HERE, "data", "calibration.json")


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    pri = d["e90"]["primary"]
    dg = pri["diag"]
    rows = {}
    for grid, auc in pri["auc"].items():
        gain_mode, field, np_ = grid.split("/")
        z = dg[grid]
        rows[grid] = {
            "grid": grid, "gain_mode": gain_mode,
            "field_type": "lowdim_kernel" if field == "lowrank" else "world_diff",
            "np_scale": int(np_),
            "auc_T8": float(auc), "ci": [float(x) for x in z["ci"]],
            "acc": float(z["acc"]), "sep": float(z["sep"]),
            "n_pairs": int(pri["n_pairs"]),
        }
    diag = json.load(open(DIAG, encoding="utf-8"))
    expl = json.load(open(EXPL, encoding="utf-8"))
    out = {
        "schema": "delta-v-diag/calibration@1",
        "source": "bo_lab_v7/results/pi38.json · e90.primary · n_seed=48 · 672 配对",
        "theory": "C153 / C154 / C155",
        "T": 8,
        "sep_spearman": float(d["e91"]["spearman_sep_auc"]),
        "sep_perm_p": float(d["e91"]["perm_p_sep"]),
        "grids": rows,
        "usage": "仅作预期判别力的只读参考；不与 n_seed=6 演示批次数值横比",
        "convergence": {
            "design": "同一 RNG 流内按 seed<k 取嵌套子集，8 格平均绝对偏差",
            "by_k": diag["e1"]["by_k"],
            "exact_repro_max_err": diag["e1"]["exact_repro_max_err"],
            "monotone": diag["e1"]["monotone"],
            "loglog_slope": diag["e1"]["loglog_slope"],
            "note": "k=48 精确复现主检验，斜率受该端点影响，不是一般统计收敛律",
        },
        "abstain": {
            "enabled": bool(diag["e2"]["set_tau"]),
            "main_test": diag["e2"]["low_vs_high"],
            "decision": "主判据 p>=0.05，按预注册规则不设弃权阈值",
            "exploratory": {
                "note": expl["note"], "n_sig_holm": expl["n_sig_holm"],
                "n_positive": expl["n_positive"],
                "verdict": expl["verdict"],
            },
        },
        "nesting": {
            "nested": False,
            "note": "export_batch.py 的 n_seed=6 与主检验 n_seed=48 使用不同 RNG "
                    "消费顺序，不构成嵌套子样本；84 个共同键中仅 12 个 ΔV 序列逐位一致、"
                    "21 个标签不同。两套数值不可横比。",
            "common_keys": 84, "identical_sequences": 12, "different_labels": 21,
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"导出 {len(rows)} 格校准基线 + 收敛 / 弃权 / 嵌套口径 → {OUT}")
    print(f"  收敛 k=6 mean_err={out['convergence']['by_k'][1]['mean_err']:.4f} "
          f"k=24 mean_err={out['convergence']['by_k'][3]['mean_err']:.4f}")
    print(f"  弃权启用={out['abstain']['enabled']} 主判据 p={out['abstain']['main_test']['perm_p']:.4f}")


if __name__ == "__main__":
    main()
