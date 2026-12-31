#!/usr/bin/env python3
"""delta-v-diag v0.3.0 — GP-UCB 轨迹的 ΔV(t) 符号预警诊断工具。

输入  轨迹批次 JSON (delta-v-diag/batch@1) 或单条轨迹 (delta-v-diag/trajectory@1)
输出  终端报告 / JSON / 单页 HTML

口径（与研究全集一致，见 §10.97–10.104）：
  · AUC 为「跨样本、固定 t」计算，不是单条轨迹内跨时间点（C44/C139）
  · 零参数规则 ŷ = 1[ΔV(t) > 0]，一致率同样跨样本
  · 适用条件：gain==split（C145）+ 场非低维（C155）；
    np 仅调制强度，不作为 pass/fail（C149/C153）
  · sep = ΔV(T) 在 y=1 / y=0 两组间的标准化均值差（C154）

数据边界：解析 benchmark 与 RKHS 合成场，不接入真实 HPO。
依赖：仅 numpy + 标准库。
"""
from __future__ import annotations
import argparse, json, math, os, sys
from datetime import datetime
import numpy as np

VERSION = "0.4.0"
THEORY = "C44 / C139 / C145 / C149 / C153 / C154 / C155"
CAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", "calibration.json")
_CAL_CACHE = None


# ------------------------------------------------------------------ 统计核心
def rank_auc(score: np.ndarray, label: np.ndarray) -> float:
    """Mann–Whitney U 型 AUC，处理并列为 0.5；与 run_pi33.auc 同口径。"""
    s, y = np.asarray(score, float), np.asarray(label, float)
    idx1, idx0 = np.where(y > 0)[0], np.where(y <= 0)[0]
    if len(idx1) == 0 or len(idx0) == 0:
        return 0.5
    p, n = s[idx1], s[idx0]
    win = np.sum(p[:, None] > n[None, :])
    tie = np.sum(p[:, None] == n[None, :])
    return float((win + 0.5 * tie) / (len(p) * len(n)))


def boot_ci(score: np.ndarray, label: np.ndarray, B: int = 800,
            seed: int = 11, fn=rank_auc) -> list[float]:
    """分层 bootstrap：正负标签各自重抽，保持类比例。"""
    rng = np.random.default_rng(seed)
    s, y = np.asarray(score, float), np.asarray(label, float)
    i1, i0 = np.where(y > 0)[0], np.where(y <= 0)[0]
    v = []
    for _ in range(B):
        a = rng.choice(i1, len(i1), replace=True)
        b = rng.choice(i0, len(i0), replace=True)
        ii = np.r_[a, b]
        z = fn(s[ii], y[ii])
        if np.isfinite(z):
            v.append(z)
    if not v:
        return [0.5, 0.5]
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def zero_param_acc(score: np.ndarray, label: np.ndarray) -> float:
    return float(np.mean((score > 0) == (label > 0)))


def sep_stat(score: np.ndarray, label: np.ndarray) -> float:
    """C154: 世界间标准化均值差。"""
    s, y = np.asarray(score, float), np.asarray(label, float)
    p, n = s[y > 0], s[y <= 0]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    sd = float(np.std(s, ddof=1)) + 1e-30
    return float((p.mean() - n.mean()) / sd)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    def rk(a):
        return np.argsort(np.argsort(np.asarray(a, float)))
    return float(np.corrcoef(rk(x), rk(y))[0, 1])


# ------------------------------------------------------------------ 条件检查
class ConditionChecker:
    """C145 / C149 / C153 / C155。

    注意：np_scale 不是适用条件。C153 的 2×2×2 全析因给出
    `gain`×h 二阶交互在 np=200 / 600 两层量级相同（+0.1027 / +0.1011），
    C149 只说明 np=200 判别强度下降（0.6274 对 0.6992）。
    """

    @staticmethod
    def check(gain_mode: str, field_type: str, np_scale: int) -> dict:
        gain_ok = gain_mode == "split"
        field_ok = field_type != "lowdim_kernel"
        if gain_ok and field_ok:
            level, verdict = "full", "适用：ΔV 预警预期有效"
        elif gain_ok and not field_ok:
            level, verdict = "field_limited", "受限：低维场压低世界间分离度（C155 唯一实质失效轴）"
        else:
            level, verdict = "inapplicable", "不适用：gain 条件不满足，ΔV 与实选 gain 脱耦"
        # 强度调制，不参与 pass/fail
        strength = ("较强（np=600，C149/C139 复评口径）" if np_scale >= 600
                    else "定性（np=200，仅定性复现、s=2 前缀提升未达显著）")
        return {
            "gain_split": {"value": gain_mode, "ok": gain_ok,
                           "note": "C145 可加型必要条件；split 口径下 V(C,t) 与 best_T(C) 同源"},
            "field_type": {"value": field_type, "ok": field_ok,
                           "note": "C155：低维场为唯一实质失效轴；C154 归因于 sep 塌缩"},
            "np_scale": {"value": np_scale, "strength": strength,
                         "note": "C153：二阶交互跨 np 层稳定，故仅调制强度、不作 pass/fail"},
            "level": level, "verdict": verdict,
        }


# ------------------------------------------------------------------ 批次诊断
class BatchDiagnostics:
    def __init__(self, batch: dict):
        self.raw = batch
        rows = batch["rows"]
        self.T = int(batch.get("T", max(len(r["dV"]) for r in rows)))
        self.rows = [r for r in rows if len(r["dV"]) >= self.T]
        self.grids = sorted({r["grid"] for r in self.rows})

    def _subset(self, grid=None):
        return [r for r in self.rows if grid is None or r["grid"] == grid]

    @staticmethod
    def _meta(rows):
        return {
            "gain_mode": rows[0]["gain_mode"],
            "field_type": rows[0]["field_type"],
            "np_scale": int(rows[0]["np_scale"]),
        }

    def trajectory(self, grid=None) -> dict:
        """逐 t 的 AUC / 零参数一致率 / CI / sep。"""
        rows = self._subset(grid)
        metas = {(r["gain_mode"], r["field_type"], int(r["np_scale"]))
                 for r in rows}
        if len(metas) > 1:
            cond = {"level": "mixed",
                    "verdict": "混合口径：批次含多个实验格，适用条件须逐格判定",
                    "gain_split": {"value": "mixed", "ok": None, "note": "见分格诊断"},
                    "field_type": {"value": "mixed", "ok": None, "note": "见分格诊断"},
                    "np_scale": {"value": "mixed", "strength": "见分格诊断",
                                 "note": "C153 二阶交互跨 np 层稳定"}}
        else:
            cond = ConditionChecker.check(**self._meta(rows))
        out = []
        for t in range(1, self.T + 1):
            s = np.array([r["dV"][t-1] for r in rows])
            y = np.array([r["gain_T"] for r in rows])
            out.append({
                "t": t,
                "auc": rank_auc(s, y),
                "ci": boot_ci(s, y),
                "acc": zero_param_acc(s, y),
                "sep": sep_stat(s, y),
                "n": len(y), "n_pos": int((y > 0).sum()),
            })
        return {"grid": grid or "ALL", "n": len(rows), "condition": cond,
                "by_t": out,
                "auc_T": out[-1]["auc"], "ci_T": out[-1]["ci"],
                "acc_T": out[-1]["acc"], "sep_T": out[-1]["sep"],
                "t_peak": int(np.argmax([z["auc"] for z in out])) + 1}

    def grid_table(self) -> list[dict]:
        out = []
        for g in self.grids:
            z = self.trajectory(g)
            out.append({
                "grid": g, "n": z["n"], "level": z["condition"]["level"],
                "auc_T": z["auc_T"], "ci_T": z["ci_T"],
                "acc_T": z["acc_T"], "sep_T": z["sep_T"],
                "auc_1": z["by_t"][0]["auc"], "auc_2": z["by_t"][1]["auc"],
            })
        return out

    def sep_association(self) -> dict:
        """C154：8 格上 sep 与 AUC 的 Spearman 关联 + 全排列置换 p（8! 可穷举）。"""
        import itertools
        gt = self.grid_table()
        sep = np.array([z["sep_T"] for z in gt])
        auc = np.array([z["auc_T"] for z in gt])
        obs = spearman(sep, auc)
        n = len(gt)
        if n <= 8:
            cnt = tot = 0
            for pm in itertools.permutations(range(n)):
                r = spearman(sep, auc[list(pm)])
                if np.isfinite(r):
                    tot += 1
                    cnt += (abs(r) >= abs(obs) - 1e-12)
            p = cnt / tot
            method = "全排列"
        else:
            rng = np.random.default_rng(7)
            null = [spearman(sep, auc[rng.permutation(n)]) for _ in range(2000)]
            p = float((sum(abs(x) >= abs(obs)-1e-12 for x in null) + 1) / 2001)
            method = "2000 次置换"
        return {"spearman": obs, "perm_p": float(p), "method": method,
                "n_grids": n}

    def report(self, grid=None) -> dict:
        sa = self.sep_association()   # 全库 8 格关联，口径独立标注
        sa["scope"] = "全库 8 格（不受 --grid 筛选影响）"
        out = {
            "tool": "delta-v-diag", "version": VERSION,
            "mode": "batch",
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "theory": THEORY,
            "source": self.raw.get("source", ""),
            "n_trajectories": len(self.rows), "T": self.T,
            "overall": self.trajectory(grid),
            "grids": ([z for z in self.grid_table() if z["grid"] == grid]
                      if grid else self.grid_table()),
            "sep_association": sa,
        }
        if grid:
            out["grid_filter"] = grid
        out["calibration"] = calibration(out["overall"]["condition"])
        n_per = (len(self._subset(grid)) if grid else
                 min(len(self._subset(g)) for g in self.grids))
        out["calibration"]["reliability"] = reliability(
            n_per, mixed=(grid is None))
        return out


# ------------------------------------------------------------------ 呈现
def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    return f"{x:.{nd}f}"


def terminal(rep: dict):
    W = 68
    print("\n" + "=" * W)
    print(f"  ΔV 符号预警诊断 | delta-v-diag v{VERSION}")
    n_show = rep["overall"]["n"]
    tag = f" · 筛选格 {rep['grid_filter']}" if rep.get("grid_filter") else ""
    print(f"  {rep['generated']}  ·  诊断 {n_show} 条轨迹 / 共 {rep['n_trajectories']} 条  ·  T={rep['T']}{tag}")
    print("=" * W)
    o = rep["overall"]
    print(f"\n  ── 适用条件 · {o['condition']['verdict']} ──")
    for k in ("gain_split", "field_type"):
        v = o["condition"][k]
        mark = "·" if v["ok"] is None else ("✓" if v["ok"] else "✗")
        print(f"  [{mark}] {k:<12} = {str(v['value']):<16} {v['note']}")
    v = o["condition"]["np_scale"]
    print(f"  [·] np_scale    = {v['value']:<16} {v['strength']}")

    print("\n  ── 逐 t 判别力（跨样本、固定 t）──")
    print(f"  {'t':>3} {'AUC':>8} {'95% CI':>22} {'零参数一致率':>12} {'sep':>9}")
    for z in o["by_t"]:
        print(f"  {z['t']:>3} {fmt(z['auc']):>8} "
              f"[{fmt(z['ci'][0])}, {fmt(z['ci'][1])}]".rjust(22)
              + f" {fmt(z['acc']):>12} {fmt(z['sep']):>9}")
    print(f"  峰值 t={o['t_peak']}；t=8 AUC {fmt(o['auc_T'])} "
          f"CI [{fmt(o['ci_T'][0])}, {fmt(o['ci_T'][1])}]")

    print("\n  ── 分格诊断 ──")
    print(f"  {'格':<24} {'n':>4} {'判定':<15} {'AUC8':>7} {'一致率':>7} {'sep':>8}")
    for z in rep["grids"]:
        print(f"  {z['grid']:<24} {z['n']:>4} {z['level']:<15} "
              f"{fmt(z['auc_T']):>7} {fmt(z['acc_T']):>7} {fmt(z['sep_T']):>8}")
    cal = rep.get("calibration") or {}
    if cal.get("available"):
        print(f"\n  只读校准（{cal['grid']}）：预期 AUC(t=8) {fmt(cal['expected_auc_T8'])} "
              f"CI [{fmt(cal['expected_ci'][0])}, {fmt(cal['expected_ci'][1])}]")
        print(f"  {cal['note']}")
    rr = (rep.get("calibration") or {}).get("reliability")
    if rr and rr.get("mode") in ("batch", "mixed"):
        print(f"  复测偏差量级：最近嵌套 k={rr['nearest_k']}（n={rr['nearest_n']}）"
              f"平均 {fmt(rr['mean_err'])}、最大 {fmt(rr['max_err'])}"
              + ("（按每格样本量，混合口径仅供量级参考）"
                 if rr.get("mode") == "mixed" else ""))
    cobj = load_cal() or {}
    if cobj.get("abstain") and not cobj["abstain"].get("enabled"):
        print(f"  弃权机制未启用（近零带主判据 p="
              f"{fmt(cobj['abstain']['main_test']['perm_p'])} ≥0.05）")
    sa = rep["sep_association"]
    print(f"\n  C154  sep↔AUC Spearman {fmt(sa['spearman'])} "
          f"（{sa['method']}置换 p={fmt(sa['perm_p'])}，{sa['n_grids']} 格；{sa.get('scope','')}）")
    print(f"\n  注：演示批次 n_seed=6，与主检验 n_seed=48 不同，分格数值不横比")
    print(f"  数据：{rep['source']}")
    print(f"  理论：{THEORY}")
    print("=" * W + "\n")


def svg_curve(rep: dict) -> str:
    by = rep["overall"]["by_t"]
    W, H, P = 640, 240, 48
    xs = [P + (W-2*P)*i/max(len(by)-1, 1) for i in range(len(by))]
    def yv(a): return H-P - (H-2*P)*(a-0.4)/0.45
    def path(vals):
        return "M " + " L ".join(f"{x:.1f},{yv(v):.1f}" for x, v in zip(xs, vals))
    a = [z["auc"] for z in by]
    lo = [z["ci"][0] for z in by]; hi = [z["ci"][1] for z in by]
    band = (path(hi) + " L " + " L ".join(f"{x:.1f},{yv(v):.1f}"
            for x, v in zip(reversed(xs), reversed(lo))) + " Z")
    pts = "".join(f'<circle cx="{x:.1f}" cy="{yv(v):.1f}" r="3.2" fill="#2b5d8a"/>'
                  for x, v in zip(xs, a))
    ticks = "".join(
        f'<text x="{x:.1f}" y="{H-P+18}" text-anchor="middle" font-size="11" '
        f'fill="#555">{z["t"]}</text>' for x, z in zip(xs, by))
    yticks = "".join(
        f'<line x1="{P}" y1="{yv(v):.1f}" x2="{W-P}" y2="{yv(v):.1f}" '
        f'stroke="#eee" stroke-width="1"/>'
        f'<text x="{P-8}" y="{yv(v)+4:.1f}" text-anchor="end" font-size="11" '
        f'fill="#555">{v:.1f}</text>' for v in (0.4, 0.5, 0.6, 0.7, 0.8))
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
            f'aria-label="逐 t AUC 曲线">{yticks}'
            f'<path d="{band}" fill="#2b5d8a" opacity="0.13"/>'
            f'<line x1="{P}" y1="{yv(.5):.1f}" x2="{W-P}" y2="{yv(.5):.1f}" '
            f'stroke="#888" stroke-dasharray="4 3"/>'
            f'<path d="{path(a)}" fill="none" stroke="#2b5d8a" stroke-width="2"/>'
            f'{pts}{ticks}'
            f'<text x="{W/2:.0f}" y="{H-6}" text-anchor="middle" font-size="11" '
            f'fill="#555">轨迹步 t</text></svg>')


def html(rep: dict, out: str):
    o = rep["overall"]
    c = o["condition"]
    rows_t = "\n".join(
        f"<tr><td>{z['t']}</td><td>{fmt(z['auc'])}</td>"
        f"<td>[{fmt(z['ci'][0])}, {fmt(z['ci'][1])}]</td>"
        f"<td>{fmt(z['acc'])}</td><td>{fmt(z['sep'])}</td>"
        f"<td>{z['n_pos']}/{z['n']}</td></tr>" for z in o["by_t"])
    LVL = {"full": "适用", "field_limited": "受限", "inapplicable": "不适用",
           "mixed": "混合口径"}
    lvl = LVL[c["level"]]
    rows_g = "\n".join(
        f"<tr><td><code>{z['grid']}</code></td><td>{z['n']}</td>"
        f"<td>{LVL[z['level']]}</td>"
        f"<td>{fmt(z['auc_T'])}</td><td>[{fmt(z['ci_T'][0])}, {fmt(z['ci_T'][1])}]</td>"
        f"<td>{fmt(z['acc_T'])}</td><td>{fmt(z['sep_T'])}</td>"
        f"<td>{fmt(z['auc_1'])}</td><td>{fmt(z['auc_2'])}</td></tr>"
        for z in rep["grids"])
    sa = rep["sep_association"]
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ΔV 符号预警诊断报告</title>
<style>
:root{{--ink:#1d2733;--sub:#5b6875;--line:#d8dfe6;--accent:#2b5d8a;--bg:#fbfcfd}}
*{{box-sizing:border-box}}
body{{font-family:"Songti SC","Noto Serif CJK SC",Georgia,serif;color:var(--ink);
 background:var(--bg);margin:0;padding:32px 20px;line-height:1.65}}
main{{max-width:1000px;margin:0 auto}}
h1{{font-size:1.6rem;border-bottom:2px solid var(--ink);padding-bottom:10px;margin:0 0 6px}}
h2{{font-size:1.12rem;margin:32px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}}
.meta{{color:var(--sub);font-size:.86rem;margin:0 0 22px}}
.badge{{display:inline-block;padding:2px 12px;border:1px solid var(--line);
 border-radius:2px;font-size:.82rem}}
.b-full{{background:#eaf3ea;border-color:#a8c9a8}}
.b-field_limited{{background:#fbf3e2;border-color:#dcc48c}}
.b-inapplicable{{background:#f8eaea;border-color:#d5aaaa}}
.b-mixed{{background:#eef1f4;border-color:#bcc6d0}}
table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:.88rem}}
th,td{{border-top:1px solid var(--line);border-bottom:1px solid var(--line);
 padding:7px 10px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
thead th{{border-top:2px solid var(--ink);border-bottom:1px solid var(--ink);
 background:#f2f5f8;font-weight:600}}
code{{font-family:ui-monospace,Menlo,monospace;font-size:.84rem;background:#f2f5f8;padding:1px 5px}}
.figure{{border:1px solid var(--line);background:#fff;padding:14px;margin:14px 0}}
.cap{{font-size:.82rem;color:var(--sub);margin-top:6px}}
.note{{font-size:.86rem;color:var(--sub);background:#f5f7f9;padding:12px 16px;
 border-left:3px solid var(--accent);margin:14px 0}}
footer{{margin-top:44px;border-top:1px solid var(--line);padding-top:12px;
 color:var(--sub);font-size:.8rem}}
.tw{{overflow-x:auto}}
@media print{{body{{padding:0;background:#fff}}.note{{break-inside:avoid}}}}
</style></head><body><main>
<h1>ΔV 符号预警诊断报告</h1>
<p class="meta">delta-v-diag v{VERSION} · {rep['generated']} ·
诊断 {rep['overall']['n']} 条 / 共 {rep['n_trajectories']} 条轨迹 · T={rep['T']} · 理论 {THEORY}</p>

<h2>1 适用条件</h2>
<p><span class="badge b-{c['level']}">{lvl}</span> — {c['verdict']}</p>
<div class="tw"><table><thead><tr><th>条件</th><th>值</th><th>状态</th><th>依据</th></tr></thead><tbody>
<tr><td><code>gain == split</code></td><td><code>{c['gain_split']['value']}</code></td>
<td>{'·' if c['gain_split']['ok'] is None else ('✓' if c['gain_split']['ok'] else '✗')}</td><td style="text-align:left">{c['gain_split']['note']}</td></tr>
<tr><td>场结构</td><td><code>{c['field_type']['value']}</code></td>
<td>{'·' if c['field_type']['ok'] is None else ('✓' if c['field_type']['ok'] else '✗')}</td><td style="text-align:left">{c['field_type']['note']}</td></tr>
<tr><td><code>np</code> 规模</td><td>{c['np_scale']['value']}</td><td>·</td>
<td style="text-align:left">{c['np_scale']['strength']}；{c['np_scale']['note']}</td></tr>
</tbody></table></div>

<h2>2 逐 t 判别力</h2>
<div class="figure">{svg_curve(rep)}
<div class="cap">图 1　跨样本、固定 t 的 ΔV(t) 判别 AUC；带 95% 分层 bootstrap 区间，
虚线为随机水平 0.5。峰值 t={o['t_peak']}。</div></div>
<div class="tw"><table><thead><tr><th>t</th><th>AUC</th><th>95% CI</th>
<th>零参数一致率</th><th>sep</th><th>正类/总数</th></tr></thead>
<tbody>{rows_t}</tbody></table></div>
<p class="note">AUC 与一致率均按「跨样本、固定 t」计算（C44/C139 口径），
不是单条轨迹内跨时间点；<code>t=1</code> 近随机对应 C35 的初始不可判别。</p>

<h2>3 分格诊断</h2>
<div class="tw"><table><thead><tr><th>格</th><th>n</th><th>判定</th><th>AUC(t=8)</th>
<th>95% CI</th><th>一致率</th><th>sep</th><th>AUC(t=1)</th><th>AUC(t=2)</th>
</tr></thead><tbody>{rows_g}</tbody></table></div>
<p>C154　sep 与 AUC 的 Spearman = {fmt(sa['spearman'])}
（{sa['method']}置换 p={fmt(sa['perm_p'])}，{sa['n_grids']} 格；{sa.get('scope','')}）。
低维场通过压低世界间分离度损失判别力，且损失在 <code>split</code> 层放大。</p>

{conv_section((rep.get('calibration') or {}).get('reliability'))}

<h2>5 边界</h2>
<p class="note">数据：{rep['source']}。全部为解析 benchmark 与 RKHS 合成场，
不接入真实 HPO、理论最优 MF-BO 或 LLM 先验对照。
sep 是统计关联与分解一致，不是从 GP 后验导出的解析定理；
{('只读校准（'+rep['calibration']['grid']+'）：预期 AUC(t=8) '
   + fmt(rep['calibration']['expected_auc_T8']) + '，来自主检验 n_seed=48，'
   + '仅作参考、不与演示批次横比。') if rep.get('calibration',{}).get('available') else ''}
单翻转 / 二阶交互的普适性不得外推到真实任务。演示批次为
<code>n_seed=6</code>，与研究全集主检验的 <code>n_seed=48</code>
不是同一样本量，分格数值仅用于验证诊断链路，不与主检验数值横比。</p>
<footer>delta-v-diag v{VERSION} · {THEORY} · 合成目标优先</footer>
</main></body></html>"""
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    return out


# ------------------------------------------------------------------ 校准可信度
def load_cal():
    global _CAL_CACHE
    if _CAL_CACHE is None:
        if not os.path.exists(CAL_PATH):
            return None
        _CAL_CACHE = json.load(open(CAL_PATH, encoding="utf-8"))
    return _CAL_CACHE


def reliability(n: int | None = None, mixed: bool = False) -> dict | None:
    """按当前批次数给出「复测 AUC 相对主检验的典型偏差」。

    嵌套设计下每档 n = 14k（7 fname × k seed × 2 世界）。不做插值，
    只取最近档并显式标注。n=None 用于单轨迹模式，给固定说明。
    """
    cal = load_cal()
    if not cal or "convergence" not in cal:
        return None
    byk = cal["convergence"]["by_k"]
    if n is None:
        z = byk[3]        # k=24
        return {"mode": "single", "nearest_k": z["k"], "nearest_n": z["n"],
                "mean_err": z["mean_err"], "max_err": z["max_err"],
                "note": "单条轨迹不产生 AUC；此处给小批次复测的典型偏差量级"}
    z = min(byk, key=lambda x: abs(x["n"] - n))
    return {"mode": "mixed" if mixed else "batch", "query_n": n,
            "nearest_k": z["k"], "nearest_n": z["n"],
            "mean_err": z["mean_err"], "max_err": z["max_err"],
            "note": ("按每格样本量取最近嵌套档；混合口径 AUC 不是单格基线，"
                     "此值仅为复测波动量级，不表示精确复现" if mixed else
                     "取最近嵌套档，不做插值")}


def svg_convergence() -> str:
    cal = load_cal()
    if not cal or "convergence" not in cal:
        return ""
    byk = cal["convergence"]["by_k"]
    W, H, P = 640, 220, 46
    ymax = max(z["max_err"] for z in byk) * 1.12
    def yy(v): return H-P - (H-2*P)*v/ymax
    xs = [P + (W-2*P)*i/(len(byk)-1) for i in range(len(byk))]
    def path(vals):
        return "M " + " L ".join(f"{x:.1f},{yy(v):.1f}" for x, v in zip(xs, vals))
    a = [z["mean_err"] for z in byk]
    b = [z["max_err"] for z in byk]
    pts = "".join(f'<circle cx="{x:.1f}" cy="{yy(v):.1f}" r="3.2" '
                  f'fill="#2b5d8a"/>' for x, v in zip(xs, a))
    pts2 = "".join(f'<circle cx="{x:.1f}" cy="{yy(v):.1f}" r="2.6" '
                   f'fill="none" stroke="#b05252" stroke-width="1.4"/>'
                   for x, v in zip(xs, b))
    ticks = "".join(f'<text x="{x:.1f}" y="{H-P+17}" text-anchor="middle" '
                    f'font-size="11" fill="#555">{z["k"]}</text>'
                    for x, z in zip(xs, byk))
    yt = "".join(f'<line x1="{P}" y1="{yy(v):.1f}" x2="{W-P}" y2="{yy(v):.1f}" '
                 f'stroke="#eee"/><text x="{P-7}" y="{yy(v)+4:.1f}" '
                 f'text-anchor="end" font-size="10" fill="#555">{v:.2f}</text>'
                 for v in (0.05, 0.10, 0.15, 0.20))
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
            f'aria-label="校准收敛曲线">{yt}'
            f'<path d="{path(a)}" fill="none" stroke="#2b5d8a" stroke-width="2"/>'
            f'<path d="{path(b)}" fill="none" stroke="#b05252" stroke-width="1.4" '
            f'stroke-dasharray="4 3"/>{pts}{pts2}{ticks}'
            f'<text x="{W/2:.0f}" y="{H-5}" text-anchor="middle" font-size="11" '
            f'fill="#555">嵌套子集 seed 上限 k（每档 n=14k）</text></svg>')


def conv_section(rel: dict | None) -> str:
    """批次报告第 4 节：校准收敛、弃权判定、嵌套口径。"""
    cal = load_cal()
    if not cal or "convergence" not in cal:
        return ""
    byk = cal["convergence"]["by_k"]
    rows = "\n".join(
        f"<tr><td>{z['k']}</td><td>{z['n']}</td><td>{fmt(z['mean_err'])}</td>"
        f"<td>{fmt(z['max_err'])}</td></tr>" for z in byk)
    ab = cal.get("abstain", {})
    mt = ab.get("main_test", {})
    ex = ab.get("exploratory", {})
    rel_txt = (f"当前诊断口径按 n={rel['query_n']} 取最近嵌套档 k={rel['nearest_k']} "
               f"（n={rel['nearest_n']}）：相对主检验 AUC 的平均偏差 "
               f"{fmt(rel['mean_err'])}、最大偏差 {fmt(rel['max_err'])}。{rel['note']}。"
               if rel and rel.get("mode") in ("batch", "mixed") else "")
    return f"""<h2>4 校准收敛与弃权判定</h2>
<div class="figure">{svg_convergence()}
<div class="cap">图 2　嵌套子集相对主检验 AUC 的绝对偏差；实线为 8 格平均、
虚线为最大，k=48 精确复现（偏差 {fmt(cal['convergence']['exact_repro_max_err'])}）。
斜率 {fmt(cal['convergence']['loglog_slope'])} 受该端点影响，不是一般统计收敛律。</div></div>
<div class="tw"><table><thead><tr><th>k</th><th>n</th><th>平均偏差</th><th>最大偏差</th>
</tr></thead><tbody>{rows}</tbody></table></div>
<p>{rel_txt}主检验 <code>n_seed=48</code> / 672 配对为精确基线；
<code>k=6</code>（84 配对）平均偏差 {fmt(byk[1]['mean_err'])}，
<code>k=24</code>（336 配对）降至 {fmt(byk[3]['mean_err'])}，
平均偏差逐档递减 {str(cal['convergence']['monotone']).lower()}。</p>
<p class="note"><b>弃权机制未启用。</b>按格内标准化
<code>|ΔV(8)|/sd</code> 分 5 层，最低层零参数一致率
{fmt(mt.get('low_acc'))}、最高层 {fmt(mt.get('high_acc'))}，差
{fmt(mt.get('diff'))}，置换 <i>p</i>={fmt(mt.get('perm_p'))} ≥0.05；
预注册规则要求 <i>p</i>&lt;0.05 才设阈值，故不引入低置信弃权。
探索性逐格 Holm 后 {ex.get('n_sig_holm')}/8 格显著、{ex.get('n_positive')}/8 正向，
仅记为线索，{ex.get('verdict')}。<br>
<b>两套批次不嵌套：</b>{cal.get('nesting',{}).get('note','')}</p>"""


# ------------------------------------------------------------------ 校准基线
def calibration(cond: dict) -> dict | None:
    """按适用条件匹配只读校准格，给出预期判别力；不与演示批次横比。"""
    if not os.path.exists(CAL_PATH):
        return None
    cal = json.load(open(CAL_PATH, encoding="utf-8"))
    g = cond.get("gain_split", {}).get("value")
    f = cond.get("field_type", {}).get("value")
    n = cond.get("np_scale", {}).get("value")
    if cond.get("level") == "mixed" or g in (None, "mixed"):
        return {"available": False, "reliability": reliability(),
                "note": "混合口径无可比单格基线；请用 --grid 逐格判定",
                "source": cal["source"]}
    field = "lowrank" if f == "lowdim_kernel" else "fourier"
    key = f"{g}/{field}/{n}"
    hit = cal["grids"].get(key)
    if hit is None:
        return {"available": False, "note": f"校准基线无 {key} 格",
                "source": cal["source"]}
    return {"available": True, "grid": key,
            "reliability": reliability(),
            "expected_auc_T8": hit["auc_T8"], "expected_ci": hit["ci"],
            "expected_acc": hit["acc"], "cal_sep": hit["sep"],
            "n_pairs": hit["n_pairs"],
            "source": cal["source"],
            "usage": cal["usage"],
            "note": "预期判别力来自主检验 n_seed=48；单条轨迹不产生 AUC，本值不可当作实测"}


# ------------------------------------------------------------------ 单轨迹诊断
class SingleDiagnostics:
    """产品定义承诺「输入一条轨迹」；单条轨迹无跨样本标签，不能算 AUC。

    输出：适用条件、逐 t 零参数规则、只读校准基线给出的预期判别力；
    若调用方自愿提供 gain_T，只作「规则是否与标签一致」的单点核对，
    绝不上报为 AUC 或准确率。
    """

    def __init__(self, traj: dict):
        self.raw = traj
        self.dV = np.asarray(traj["dV"], float)
        self.T = len(self.dV)
        self.gain_T = traj.get("gain_T")     # 可选，仅单点核对

    def report(self) -> dict:
        cond = ConditionChecker.check(self.raw["gain_mode"],
                                      self.raw["field_type"],
                                      int(self.raw["np_scale"]))
        rule = (self.dV > 0).astype(int)
        by_t = [{"t": t + 1, "dV": float(v), "rule": int(r),
                 "rule_label": "y=1 (gain>0)" if r else "y=0 (gain<=0)"}
                for t, (v, r) in enumerate(zip(self.dV, rule))]
        out = {
            "tool": "delta-v-diag", "version": VERSION, "mode": "trajectory",
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "theory": THEORY,
            "source": self.raw.get("source", "外部输入单条轨迹"),
            "cell": self.raw.get("cell", "trajectory"),
            "grid": self.raw.get("grid", ""),
            "T": self.T,
            "condition": cond,
            "by_t": by_t,
            "final_rule": int(rule[-1]),
            "t_peak": int(np.argmax(np.abs(self.dV))) + 1,
            "auc": None,
            "auc_note": "单条轨迹无跨样本标签，AUC / 一致率不可计算；"
                        "需要批次诊断 (batch@1) 或 --grid 模式",
            "calibration": calibration(cond),
        }
        if self.gain_T is not None:
            lab = 1 if float(self.gain_T) > 0 else 0
            out["label_check"] = {
                "gain_T": float(self.gain_T),
                "rule_at_T": int(rule[-1]),
                "agree": bool(int(rule[-1]) == lab),
                "note": "单点核对，不是 AUC / 准确率，不得外推为判别力",
            }
        return out


def terminal_single(rep: dict):
    W = 68
    c = rep["condition"]
    cal = rep.get("calibration") or {}
    print("\n" + "=" * W)
    print(f"  ΔV 单轨迹预警 | delta-v-diag v{VERSION}")
    print(f"  {rep['generated']}  ·  {rep['cell']}  ·  T={rep['T']}")
    print("=" * W)
    print(f"\n  ── 适用条件 · {c['verdict']} ──")
    for k in ("gain_split", "field_type"):
        v = c[k]
        print(f"  [{'✓' if v['ok'] else '✗'}] {k:<12} = {str(v['value']):<16} {v['note']}")
    print(f"  [·] np_scale    = {c['np_scale']['value']:<16} {c['np_scale']['strength']}")
    print("\n  ── 逐 t 零参数规则 ŷ = 1[ΔV(t)>0] ──")
    print(f"  {'t':>3} {'ΔV(t)':>11} {'ŷ':>4}  {'判定':<20}")
    for z in rep["by_t"]:
        print(f"  {z['t']:>3} {fmt(z['dV']):>11} {z['rule']:>4}  {z['rule_label']:<20}")
    print(f"\n  末步预警 ŷ={rep['final_rule']}；|ΔV| 峰值 t={rep['t_peak']}")
    print(f"\n  ── 判别力 ──\n  {rep['auc_note']}")
    if cal.get("available"):
        print(f"  只读校准（{cal['grid']}）：预期 AUC(t=8) {fmt(cal['expected_auc_T8'])} "
              f"CI [{fmt(cal['expected_ci'][0])}, {fmt(cal['expected_ci'][1])}]，"
              f"预期一致率 {fmt(cal['expected_acc'])}")
        print(f"  {cal['note']}；口径 {cal['source']}")
        rr = cal.get("reliability")
        if rr:
            print(f"  复测偏差量级：嵌套 k={rr['nearest_k']}（n={rr['nearest_n']}）"
                  f"平均 {fmt(rr['mean_err'])}、最大 {fmt(rr['max_err'])}；{rr['note']}")
    else:
        print(f"  校准基线：{cal.get('note', '不可用')}")
    lc = rep.get("label_check")
    if lc:
        print(f"\n  单点核对：gain_T={lc['gain_T']:.1f} 与 ŷ={lc['rule_at_T']} "
              f"{'一致' if lc['agree'] else '不一致'}（{lc['note']}）")
    print("\n" + "=" * W + "\n")


def html_single(rep: dict, out: str) -> str:
    c = rep["condition"]
    cal = rep.get("calibration") or {}
    LVL = {"full": "适用", "field_limited": "受限", "inapplicable": "不适用"}
    rows = "\n".join(
        f"<tr><td>{z['t']}</td><td>{fmt(z['dV'])}</td><td>{z['rule']}</td>"
        f"<td style='text-align:left'>{z['rule_label']}</td></tr>"
        for z in rep["by_t"])
    ys = [z["dV"] for z in rep["by_t"]]
    W, H, P = 640, 200, 44
    lo, hi = min(ys + [0]), max(ys + [0])
    rng = (hi-lo) or 1.0
    def yy(v): return H-P - (H-2*P)*(v-lo)/rng
    xs = [P+(W-2*P)*i/max(len(ys)-1, 1) for i in range(len(ys))]
    d = "M " + " L ".join(f"{x:.1f},{yy(v):.1f}" for x, v in zip(xs, ys))
    pts = "".join(f'<circle cx="{x:.1f}" cy="{yy(v):.1f}" r="3.2" '
                  f'fill="{"#2b5d8a" if v>0 else "#b05252"}"/>'
                  for x, v in zip(xs, ys))
    ticks = "".join(f'<text x="{x:.1f}" y="{H-P+16}" text-anchor="middle" '
                    f'font-size="11" fill="#555">{i+1}</text>'
                    for i, x in enumerate(xs))
    svg = (f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
           f'aria-label="ΔV 序列"><line x1="{P}" y1="{yy(0):.1f}" '
           f'x2="{W-P}" y2="{yy(0):.1f}" stroke="#888" stroke-dasharray="4 3"/>'
           f'<path d="{d}" fill="none" stroke="#2b5d8a" stroke-width="2"/>'
           f'{pts}{ticks}</svg>')
    calrow = (f"<p>只读校准（<code>{cal['grid']}</code>）：预期 AUC(t=8) "
              f"{fmt(cal['expected_auc_T8'])} CI "
              f"[{fmt(cal['expected_ci'][0])}, {fmt(cal['expected_ci'][1])}]，"
              f"预期一致率 {fmt(cal['expected_acc'])}，{cal['n_pairs']} 配对。</p>"
              if cal.get("available") else
              f"<p>校准基线：{cal.get('note','不可用')}</p>")
    rr = cal.get("reliability")
    relhtml = (f"<p>复测偏差量级：嵌套 k={rr['nearest_k']}（n={rr['nearest_n']}）"
               f"相对主检验 AUC 的平均偏差 {fmt(rr['mean_err'])}、"
               f"最大偏差 {fmt(rr['max_err'])}；{rr['note']}。</p>" if rr else "")
    calobj = load_cal() or {}
    ab = calobj.get("abstain", {})
    abhtml = ("<p class='note'><b>弃权机制未启用</b>：近零带主判据置换 "
              f"<i>p</i>={fmt(ab.get('main_test',{}).get('perm_p'))} ≥0.05，"
              "按预注册规则不为小幅度 ΔV 设低置信阈值，末步预警保持硬判定。</p>"
              if ab and not ab.get("enabled") else "")
    lc = rep.get("label_check")
    lch = (f"<p>单点核对：gain_T={lc['gain_T']:.1f} 与 ŷ={lc['rule_at_T']} "
           f"{'一致' if lc['agree'] else '不一致'}（{lc['note']}）</p>" if lc else "")
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ΔV 单轨迹预警</title>
<style>
:root{{--ink:#1d2733;--sub:#5b6875;--line:#d8dfe6;--accent:#2b5d8a;--bg:#fbfcfd}}
*{{box-sizing:border-box}}
body{{font-family:"Songti SC","Noto Serif CJK SC",Georgia,serif;color:var(--ink);
 background:var(--bg);margin:0;padding:32px 20px;line-height:1.65}}
main{{max-width:900px;margin:0 auto}}
h1{{font-size:1.6rem;border-bottom:2px solid var(--ink);padding-bottom:10px;margin:0 0 6px}}
h2{{font-size:1.12rem;margin:30px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}}
.meta{{color:var(--sub);font-size:.86rem;margin:0 0 20px}}
.badge{{display:inline-block;padding:2px 12px;border:1px solid var(--line);border-radius:2px;font-size:.82rem}}
.b-full{{background:#eaf3ea;border-color:#a8c9a8}}
.b-field_limited{{background:#fbf3e2;border-color:#dcc48c}}
.b-inapplicable{{background:#f8eaea;border-color:#d5aaaa}}
table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:.88rem}}
th,td{{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:7px 10px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
thead th{{border-top:2px solid var(--ink);border-bottom:1px solid var(--ink);background:#f2f5f8}}
code{{font-family:ui-monospace,Menlo,monospace;font-size:.84rem;background:#f2f5f8;padding:1px 5px}}
.figure{{border:1px solid var(--line);background:#fff;padding:14px;margin:14px 0}}
.cap{{font-size:.82rem;color:var(--sub);margin-top:6px}}
.note{{font-size:.86rem;color:var(--sub);background:#f5f7f9;padding:12px 16px;
 border-left:3px solid var(--accent);margin:14px 0}}
footer{{margin-top:44px;border-top:1px solid var(--line);padding-top:12px;color:var(--sub);font-size:.8rem}}
.tw{{overflow-x:auto}}
</style></head><body><main>
<h1>ΔV 单轨迹预警诊断报告</h1>
<p class="meta">delta-v-diag v{VERSION} · {rep['generated']} ·
{rep['cell']} · T={rep['T']} · 理论 {THEORY}</p>

<h2>1 适用条件</h2>
<p><span class="badge b-{c['level']}">{LVL[c['level']]}</span> — {c['verdict']}</p>
<div class="tw"><table><thead><tr><th>条件</th><th>值</th><th>状态</th><th>依据</th></tr></thead><tbody>
<tr><td><code>gain == split</code></td><td><code>{c['gain_split']['value']}</code></td>
<td>{'✓' if c['gain_split']['ok'] else '✗'}</td><td style="text-align:left">{c['gain_split']['note']}</td></tr>
<tr><td>场结构</td><td><code>{c['field_type']['value']}</code></td>
<td>{'✓' if c['field_type']['ok'] else '✗'}</td><td style="text-align:left">{c['field_type']['note']}</td></tr>
<tr><td><code>np</code> 规模</td><td>{c['np_scale']['value']}</td><td>·</td>
<td style="text-align:left">{c['np_scale']['strength']}</td></tr>
</tbody></table></div>

<h2>2 逐 t 零参数规则</h2>
<div class="figure">{svg}<div class="cap">图 1　ΔV(t) 序列；虚线为零阈值，蓝色为正、红色为负。</div></div>
<div class="tw"><table><thead><tr><th>t</th><th>ΔV(t)</th><th>ŷ</th><th>判定</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p>末步预警 ŷ={rep['final_rule']}；|ΔV| 峰值 t={rep['t_peak']}。</p>

<h2>3 判别力与校准</h2>
<p class="note">{rep['auc_note']}</p>
{calrow}{relhtml}{abhtml}{lch}
<p class="note">校准基线来自研究主检验 <code>n_seed=48</code>，仅作预期判别力参考；
不与演示批次 <code>n_seed=6</code> 的数值横比，也不是本条轨迹的实测判别力。
数据边界：解析 benchmark 与 RKHS 合成场，不接入真实 HPO、理论最优 MF-BO 或 LLM 先验。</p>
<footer>delta-v-diag v{VERSION} · {THEORY} · 合成目标优先</footer>
</main></body></html>"""
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    return out


# ------------------------------------------------------------------ 自检
def selftest() -> bool:
    rng = np.random.default_rng(3)
    s, y = rng.normal(size=200), np.r_[np.ones(100), np.zeros(100)]
    a = rank_auc(s, y)
    # 完全分离时必须为 1
    s2 = np.r_[np.ones(100)*2, np.zeros(100)]
    assert abs(rank_auc(s2, y) - 1.0) < 1e-12
    assert abs(zero_param_acc(s2, y) - 1.0) < 1e-12
    assert abs(rank_auc(-s2, y)) < 1e-12
    assert np.isfinite(sep_stat(s2, y)) and sep_stat(s2, y) > 0
    ci = boot_ci(s, y, B=200)
    assert ci[0] <= a <= ci[1] or abs(a-ci[0]) < .1
    print(f"  selftest OK  (随机 AUC={a:.4f}, CI=[{ci[0]:.4f},{ci[1]:.4f}], "
          f"完全分离 AUC={rank_auc(s2, y):.1f})")
    return True


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description="ΔV(t) 符号预警诊断工具")
    ap.add_argument("input", nargs="?", help="JSON 路径或 - 读 stdin；支持 batch@1 / trajectory@1")
    ap.add_argument("--calibration", default=None, help="覆盖校准基线路径")
    ap.add_argument("--grid", default=None, help="只诊断指定格，如 split/fourier/600")
    ap.add_argument("--html", default=None, help="输出单页 HTML 报告")
    ap.add_argument("--json", dest="json_out", default=None, help="输出结构化 JSON 结果")
    ap.add_argument("--selftest", action="store_true", help="运行统计核心自检")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        if not args.input:
            return
    if not args.input:
        ap.error("需要输入批次 JSON，或使用 --selftest")

    global CAL_PATH
    if args.calibration:
        CAL_PATH = args.calibration
    raw = sys.stdin.read() if args.input == "-" else open(args.input, encoding="utf-8").read()
    data = json.loads(raw)
    schema = data.get("schema")

    if schema == "delta-v-diag/trajectory@1":
        if args.grid:
            ap.error("单轨迹模式不支持 --grid")
        rep = SingleDiagnostics(data).report()
        terminal_single(rep)
        if args.html:
            print(f"  HTML 报告 → {html_single(rep, args.html)}")
    elif schema == "delta-v-diag/batch@1":
        d = BatchDiagnostics(data)
        if args.grid and args.grid not in d.grids:
            ap.error(f"未知格 {args.grid}；可选：{', '.join(d.grids)}")
        rep = d.report(args.grid)
        terminal(rep)
        if args.html:
            print(f"  HTML 报告 → {html(rep, args.html)}")
    else:
        ap.error(f"不支持的 schema: {schema}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)
        print(f"  JSON 结果 → {args.json_out}")


if __name__ == "__main__":
    main()
