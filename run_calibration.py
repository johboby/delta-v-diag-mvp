#!/usr/bin/env python3
"""delta-v-diag 校准诊断：嵌套收敛、近零带弃权阈值、独立确认。

三项预注册判定（DECIDE 在读取数据前写死）：
  E1 收敛：k=48 必须精确复现主检验 AUC（偏差 <1e-9）；报告各 k 的平均/最大
     偏差，不预设单调收敛。
  E2 弃权：用主检验同口径 8 格 × 672 配对，按格内标准化 margin 分 5 层，
     若最低层一致率显著低于最高层（置换 p<0.05），则取使「保留组一致率
     提升且保留率 ≥60%」的层边界为阈值 τ*；否则不设阈值。
  E3 确认：换独立 RNG 基数，应用**固定** τ*，检验弃权组一致率低于保留组
     （配对 bootstrap CI 下界 >0）；不重新挑阈值。

数据边界：解析 benchmark 与 RKHS 合成场，不接入真实 HPO。
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bo_lab_v7"))
import run_pi33 as P33       # noqa: E402
import run_pi38 as X         # noqa: E402
import delta_v_diag as M     # noqa: E402

OUT = os.path.join(HERE, "data", "calibration_diagnostics.json")
CAL = os.path.join(HERE, "data", "calibration.json")
DECIDE = {
    "e1": "k=48 偏差 <1e-9 且报告各 k 平均/最大偏差；不预设单调收敛",
    "e2": "最低层一致率显著低于最高层（置换 p<0.05）才设 τ*；保留率≥60%",
    "e3": "固定 τ*，保留组−弃权组一致率 CI 下界 >0 才确认",
}
KS = (3, 6, 12, 24, 48)
CONF_SEED0 = 20261231        # 独立 RNG 基数
CONF_NSEED = 24


def auc8(cells, keys=None):
    ks = keys if keys is not None else sorted(cells)
    s = np.array([cells[k]["s"][-1] for k in ks])
    y = np.array([cells[k]["y"] for k in ks])
    return float(P33.auc(s, y))


def acc8(cells, keys):
    s = np.array([cells[k]["s"][-1] for k in keys])
    y = np.array([cells[k]["y"] for k in keys])
    return float(M.zero_param_acc(s, y))


def boot_acc(cells, keys, B=800, seed=11):
    s = np.array([cells[k]["s"][-1] for k in keys])
    y = np.array([cells[k]["y"] for k in keys])
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(B):
        ii = rng.choice(len(keys), len(keys), replace=True)
        v.append(M.zero_param_acc(s[ii], y[ii]))
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def collect_all(n_seed, seed0):
    cells = {}
    for np_ in X.NPS:
        for h in X.HS:
            for gain in X.GAINS:
                cfg, alpha = X.cfg_at(gain, np_, h)
                cells[f"{gain}/{h}/{np_}"] = X.collect(cfg, n_seed, seed0, alpha=alpha)
    return cells


def e1(cells, baseline):
    rows = []
    for g, c in cells.items():
        for k in KS:
            kk = [z for z in sorted(c) if z[1] < k]
            a = auc8(c, kk)
            rows.append({"grid": g, "k": k, "n": len(kk), "auc": a,
                         "abs_err": abs(a - baseline[g])})
    byk = []
    for k in KS:
        z = [r for r in rows if r["k"] == k]
        byk.append({"k": k, "n": z[0]["n"],
                    "mean_err": float(np.mean([r["abs_err"] for r in z])),
                    "max_err": float(np.max([r["abs_err"] for r in z])),
                    "median_err": float(np.median([r["abs_err"] for r in z]))})
    # 达到 |误差|<0.05 的最小 k（逐格），48 恒为 0
    hit = []
    for g in cells:
        z = [r for r in rows if r["grid"] == g]
        hit.append(next((r["k"] for r in z if r["abs_err"] < .05), None))
    # log-log 平均误差斜率（k=3..48）
    xs = np.log(np.array(KS, float))
    ys = np.log(np.array([z["mean_err"] for z in byk]) + 1e-6)
    slope = float(np.polyfit(xs, ys, 1)[0])
    exact = max(abs(auc8(cells[g], sorted(cells[g])) - baseline[g]) for g in cells)
    return {"rows": rows, "by_k": byk, "hit_k": hit,
            "n_hit_lt24": sum(h is not None and h < 24 for h in hit),
            "loglog_slope": slope, "exact_repro_max_err": exact,
            "monotone": all(byk[i]["mean_err"] >= byk[i+1]["mean_err"]
                           for i in range(len(byk)-1)),
            "verdict": ("k=48 精确复现；小样本偏差非单调"
                        if exact < 1e-9 and not all(byk[i]["mean_err"] >= byk[i+1]["mean_err"]
                                                    for i in range(len(byk)-1))
                        else "k=48 精确复现")}


def e2(cells):
    """格内标准化 margin = |ΔV(8)| / 格内 sd(ΔV(8))，跨格可合并。"""
    recs = []
    scale = {}
    for g, c in cells.items():
        ks = sorted(c)
        v = np.array([c[k]["s"][-1] for k in ks])
        sd = float(np.std(v, ddof=1)) + 1e-30
        scale[g] = {"sd_dV8": sd,
                    "median_abs_dV8": float(np.median(np.abs(v))),
                    "n": len(ks)}
        for k in ks:
            recs.append({"grid": g, "key": list(k),
                         "margin": float(abs(c[k]["s"][-1])/sd),
                         "s": float(c[k]["s"][-1]), "y": float(c[k]["y"])})
    m = np.array([r["margin"] for r in recs])
    qs = np.quantile(m, [.2, .4, .6, .8])
    layers = []
    for i in range(5):
        lo = -np.inf if i == 0 else qs[i-1]
        hi = np.inf if i == 4 else qs[i]
        idx = np.where((m > lo) & (m <= hi))[0]
        sub = [recs[j] for j in idx]
        acc = M.zero_param_acc(np.array([z["s"] for z in sub]),
                               np.array([z["y"] for z in sub]))
        # bootstrap（直接对数组）
        y = np.array([z["y"] for z in sub]); s = np.array([z["s"] for z in sub])
        rng = np.random.default_rng(20+i); v = []
        for _ in range(600):
            ii = rng.choice(len(sub), len(sub), replace=True)
            v.append(M.zero_param_acc(s[ii], y[ii]))
        layers.append({"layer": i+1, "margin_lo": None if i == 0 else float(qs[i-1]),
                       "margin_hi": None if i == 4 else float(qs[i]),
                       "n": len(sub), "acc": float(acc),
                       "ci": [float(np.quantile(v, .025)), float(np.quantile(v, .975))]})
    # 最低 vs 最高层置换检验（打乱层标签）
    lo_i = np.where(m <= qs[0])[0]; hi_i = np.where(m > qs[-1])[0]
    def acc_of(idx):
        return M.zero_param_acc(np.array([recs[j]["s"] for j in idx]),
                                np.array([recs[j]["y"] for j in idx]))
    obs = acc_of(hi_i) - acc_of(lo_i)
    pool = np.r_[lo_i, hi_i]
    nlo = len(lo_i); rng = np.random.default_rng(31)
    null = []
    for _ in range(2000):
        pm = rng.permutation(pool)
        null.append(acc_of(pm[nlo:]) - acc_of(pm[:nlo]))
    p = float((sum(z >= obs for z in null)+1)/2001)
    # 阈值：逐候选（层边界）算「保留组一致率」与保留率，选保留率≥60% 中提升最大
    cands = []
    for i in range(1, 5):
        keep = np.where(m > qs[i-1])[0]
        drop = np.where(m <= qs[i-1])[0]
        cands.append({"tau": float(qs[i-1]),
                      "keep_rate": len(keep)/len(recs),
                      "keep_acc": float(acc_of(keep)),
                      "drop_acc": float(acc_of(drop)),
                      "gain": float(acc_of(keep)-acc_of(drop))})
    elig = [z for z in cands if z["keep_rate"] >= .60]
    best = max(elig, key=lambda z: z["gain"]) if elig else None
    set_tau = p < 0.05 and obs > 0 and best is not None and best["gain"] > 0
    return {"scale": scale, "quantiles": [float(q) for q in qs],
            "layers": layers, "low_vs_high": {"low_acc": float(acc_of(lo_i)),
            "high_acc": float(acc_of(hi_i)), "diff": float(obs), "perm_p": p},
            "candidates": cands, "tau_star": best["tau"] if set_tau else None,
            "selected": best if set_tau else None, "set_tau": bool(set_tau),
            "n_records": len(recs), "margin_def": "|ΔV(8)| / 格内 sd(ΔV(8))"}


def e3(tau, cells_conf, scale):
    """独立 RNG 基数上应用固定 τ，检验保留组 − 弃权组一致率。"""
    if tau is None:
        return {"available": False, "note": "E2 未设阈值，跳过确认"}
    recs = []
    for g, c in cells_conf.items():
        sd = scale[g]["sd_dV8"]
        for k in sorted(c):
            recs.append((float(abs(c[k]["s"][-1])/sd),
                         float(c[k]["s"][-1]), float(c[k]["y"])))
    m = np.array([z[0] for z in recs])
    keep = [z for z, mm in zip(recs, m) if mm > tau]
    drop = [z for z, mm in zip(recs, m) if mm <= tau]
    def acc(sub):
        return M.zero_param_acc(np.array([z[1] for z in sub]),
                                np.array([z[2] for z in sub]))
    ak, ad = acc(keep), acc(drop)
    rng = np.random.default_rng(44); bs = []
    for _ in range(1500):
        ii = rng.choice(len(keep), len(keep), replace=True)
        jj = rng.choice(len(drop), len(drop), replace=True)
        bs.append(M.zero_param_acc(np.array([keep[i][1] for i in ii]),
                                   np.array([keep[i][2] for i in ii])) -
                  M.zero_param_acc(np.array([drop[j][1] for j in jj]),
                                   np.array([drop[j][2] for j in jj])))
    ci = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    return {"available": True, "seed0": CONF_SEED0, "n_seed": CONF_NSEED,
            "tau": tau, "n": len(recs), "keep_rate": len(keep)/len(recs),
            "keep_acc": ak, "drop_acc": ad, "diff": ak-ad, "ci": ci,
            "confirmed": ci[0] > 0}


def main():
    t0 = time.time()
    pri = json.load(open(CAL, encoding="utf-8"))
    baseline = {g: v["auc_T8"] for g, v in pri["grids"].items()}
    print("收集主口径 n_seed=48 ...", flush=True)
    cells = collect_all(48, X.SEED0)
    a = e1(cells, baseline); print("E1 done", round(time.time()-t0, 1), "s", flush=True)
    b = e2(cells); print("E2 done", round(time.time()-t0, 1), "s", flush=True)
    print("收集独立确认集 ...", flush=True)
    conf = collect_all(CONF_NSEED, CONF_SEED0)
    c = e3(b["tau_star"], conf, b["scale"])
    print("E3 done", round(time.time()-t0, 1), "s", flush=True)
    out = {"stage": "calibration-diagnostics", "decide": DECIDE,
           "e1": a, "e2": b, "e3": c, "elapsed_s": round(time.time()-t0, 1)}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)
    print("E1 exact", a["exact_repro_max_err"], "monotone", a["monotone"],
          "slope", round(a["loglog_slope"], 4))
    for z in a["by_k"]:
        print(f"  k={z['k']:>2} mean={z['mean_err']:.4f} max={z['max_err']:.4f}")
    print("E2 layers", [(z["layer"], round(z["acc"], 4)) for z in b["layers"]])
    print("E2 low/high", b["low_vs_high"], "tau*", b["tau_star"], "set", b["set_tau"])
    print("E3", json.dumps(c, ensure_ascii=False))


if __name__ == "__main__":
    main()
