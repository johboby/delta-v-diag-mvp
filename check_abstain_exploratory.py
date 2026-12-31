#!/usr/bin/env python3
"""探索性补充：逐格检查近零带弃权是否有稳定增益。

明确声明：E2 的主判据（低层 vs 高层置换）已失败，本脚本**不改变**「不设
弃权阈值」的产品决定；此处仅事后分层核查结论是否稳健，全部 8 个检验做
Holm 校正，且不得据任何单格显著结果重新启用弃权机制。
"""
from __future__ import annotations
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bo_lab_v7"))
import run_pi38 as X          # noqa: E402
import delta_v_diag as M      # noqa: E402
import run_calibration as C   # noqa: E402

OUT = os.path.join(HERE, "data", "abstain_exploratory.json")
TAU = 0.0982567352814103       # E2 候选 2（固定，不重新挑）


def main():
    diag = json.load(open(os.path.join(HERE, "data", "calibration_diagnostics.json"),
                          encoding="utf-8"))
    scale = diag["e2"]["scale"]
    cells = C.collect_all(48, X.SEED0)
    rows = []
    for g, c in cells.items():
        sd = scale[g]["sd_dV8"]
        ks = sorted(c)
        s = np.array([c[k]["s"][-1] for k in ks])
        y = np.array([c[k]["y"] for k in ks])
        m = np.abs(s)/sd
        keep, drop = m > TAU, m <= TAU
        ak = M.zero_param_acc(s[keep], y[keep])
        ad = M.zero_param_acc(s[drop], y[drop])
        d = ak-ad
        # 配对 bootstrap（保留/弃权各自重抽）
        rng = np.random.default_rng(77); bs = []
        for _ in range(1000):
            ii = rng.choice(np.where(keep)[0], keep.sum(), replace=True)
            jj = rng.choice(np.where(drop)[0], drop.sum(), replace=True)
            bs.append(M.zero_param_acc(s[ii], y[ii])-M.zero_param_acc(s[jj], y[jj]))
        ci = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
        # 置换：打乱 margin 分组标签，固定组大小
        pool = np.arange(len(ks)); nk = int(keep.sum())
        rg = np.random.default_rng(78); null = []
        for _ in range(1000):
            pm = rg.permutation(pool)
            null.append(M.zero_param_acc(s[pm[nk:]], y[pm[nk:]]) -
                        M.zero_param_acc(s[pm[:nk]], y[pm[:nk]]))
        p = float((sum(z >= d for z in null)+1)/1001)
        rows.append({"grid": g, "n": len(ks), "keep_rate": float(keep.mean()),
                     "keep_acc": float(ak), "drop_acc": float(ad),
                     "diff": float(d), "ci": ci, "perm_p": p})
    # Holm
    ps = [r["perm_p"] for r in rows]
    order = np.argsort(ps); adj = np.zeros(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps)-r)*ps[i])); adj[i] = run
    for r, a in zip(rows, adj): r["holm_p"] = float(a)
    out = {"note": "探索性事后分层；不改变 E2 主判据「不设弃权阈值」的决定",
           "tau": TAU, "rows": rows,
           "n_sig_holm": int(sum(a < .05 for a in adj)),
           "n_positive": int(sum(r["diff"] > 0 for r in rows)),
           "mean_diff": float(np.mean([r["diff"] for r in rows])),
           "verdict": ("逐格无 Holm 显著增益，支持不设阈值"
                       if not any(a < .05 for a in adj)
                       else "存在 Holm 显著格，仍按主判据不启用（记录为探索性线索）")}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)
    for r in rows:
        print(f"  {r['grid']:<24} d={r['diff']:+.4f} CI=[{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] "
              f"p={r['perm_p']:.4f} Holm={r['holm_p']:.4f}")
    print(out["verdict"], "| n_positive", out["n_positive"], "/8")


if __name__ == "__main__":
    main()
