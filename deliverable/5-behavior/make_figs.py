"""〈AI 的行為分析〉的圖。資料讀 ../../rl-train/ 的結果檔與成對重玩紀錄，只讀不重算。
全頁的 AI 1 都用六個 AI 那一批開局（AI 1＝m1）。圖上用中文，用詞跟正文一致。
輸出 figs/fig1_success.png、fig2_depends.png、fig4a_pairs.png、fig4b_timing.png、fig5_pause.png。
用法：python3 make_figs.py（圖 3 是網頁裡的動畫，資料由 make_replay_data.py 產生）
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE = Path(__file__).resolve().parent
RL = HERE.parents[1] / "rl-train"
RES = RL / "analysis/results"
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)

for _f in ("msjh.ttc", "msjhbd.ttc"):          # 微軟正黑體（本機 ~/.local/share/fonts）；繁中字形
    _p = Path.home() / ".local/share/fonts" / _f
    if _p.exists():
        font_manager.fontManager.addfont(str(_p))
INK, INK2, FAINT = "#2b2b2b", "#6b6b6b", "#d6d3cc"
GREEN, GREY = "#1f7a52", "#9a9a9a"
plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"], "font.size": 14, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})
SIX = [f"m{m}" for m in range(1, 7)]


def J(p):
    return json.load(open(RES / p))


def pct_axis(ax, axis="x"):
    t, lab = [0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"]
    if axis == "x":
        ax.set_xlim(0, 1); ax.set_xticks(t); ax.set_xticklabels(lab)
    else:
        ax.set_ylim(0, 1); ax.set_yticks(t); ax.set_yticklabels(lab)


# ---- 圖 1：成功率 ----
def fig1():
    q = J("ablation/q1_baselines.json")
    six = [q["normal"][f"model{i}"]["success"][0] for i in range(1, 7)]
    rows = [("隨機移動", q["conditions"]["random_uniform5"]["per_set"]["six"]["success"][0], None),
            ("未訓練網路", q["conditions"]["untrained"]["per_set"]["net2"]["success"][0], None),
            ("事先約好固定站一對\n（不交換資訊）", q["conditions"]["fixed_pair"]["per_set"]["six"]["success"][0], None),
            ("AI 1", q["normal"]["model1"]["success"][0], (min(six), max(six))),
            ("Bot（照固定約定傳訊）", q["conditions"]["bot"]["per_set"]["six"]["success"][0], None)]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.axvspan(0.5, 1, color="#eef5f0", zorder=0)
    ax.text(0.76, 0.5, "超過 50%：一定有從隊友\n的走法拿到資訊", ha="center", va="center", fontsize=12.5, color=GREEN)
    for i, (lab, v, rng) in enumerate(rows):
        col = GREEN if lab == "AI 1" else ("#8a8a8a" if lab.startswith("Bot") else "#c9c2b4")
        ax.barh(i, v, color=col, height=0.5, zorder=2)
        ax.text(v + 0.012, i, "不到 1%" if v < 0.01 else f"{v*100:.0f}%", va="center", fontsize=13, color=INK, zorder=3)
        if rng:
            ax.plot(rng, [i - 0.4] * 2, color=GREEN, lw=2, alpha=0.6, zorder=3)
            ax.text(rng[0] - 0.01, i - 0.4, "六個 AI", ha="right", va="center", fontsize=11, color=GREEN)
    ax.axvline(0.5, color=INK2, lw=1.2, ls="--", zorder=1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    pct_axis(ax); ax.set_xlabel("成功率（2,000 回合）")
    ax.set_ylim(-0.7, len(rows) - 0.3)
    fig.savefig(OUT / "fig1_success.png"); plt.close(fig)


# ---- 圖 2：一次改一樣東西 ----
def succ(d, u):
    v = d["units"][u]["success"]
    return v[0] if isinstance(v, list) else v


def fig2():
    rows = []

    def add(group, label, f, variants=False):
        d = J(f"ablation/{f}.json")
        vs = list(d["variants"].values()) if variants else [d]
        rows.append((group, label, [succ(v, "m1") for v in vs], [succ(v, u) for v in vs for u in SIX]))
    add("", "原版", "normal")
    add("隊友", "看不到隊友", "R1")
    p10 = J("ablation/P10.json")
    rows.append(("隊友", "隊友換成另一個 AI", [v["success"] for k, v in p10["units"].items() if "m1" in k.split("_")],
                 [v["success"] for v in p10["units"].values()]))
    add("隊友", "兩人可以互相穿過", "E1")
    add("私有資訊", "兩人的私有資訊換成亂數", "P1")
    add("地圖", "只轉一人的地圖", "P8", True)
    add("地圖", "兩人的地圖一起轉", "P9", True)

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    y, ys, labs, last = 0, [], [], None
    for g, lab, a1, six in rows:
        if g != last:
            if last is not None:
                y += 0.45
            if g:
                ax.text(-0.01, -y, g, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=13, weight="bold", color=INK2)
                y += 0.8
        last = g
        ys.append(-y); labs.append(lab)
        ax.plot([min(six), max(six)], [-y, -y], color=FAINT, lw=9, solid_capstyle="butt", zorder=1)
        if len(a1) > 1:
            ax.plot([min(a1), max(a1)], [-y, -y], color=GREEN, lw=3, zorder=2)
        else:
            ax.plot(a1, [-y], "o", color=GREEN, ms=9, zorder=3)
        y += 1
    ax.set_yticks(ys); ax.set_yticklabels(labs)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    pct_axis(ax); ax.set_xlabel("成功率")
    base, top = rows[0][2][0], 0.6
    for x, t, ha in [(0.5, "不交換資訊最多 50%", "right"), (base, f"原版 {base*100:.0f}%", "left")]:
        ax.axvline(x, color=INK2, lw=1, ls="--", zorder=0)
        ax.text(x + (0.008 if ha == "left" else -0.008), top, t, ha=ha, va="bottom", fontsize=12, color=INK2)
    ax.set_ylim(-y + 0.4, top + 0.6)
    ax.plot([], [], "o", color=GREEN, ms=9, label="AI 1")
    ax.plot([], [], color=GREEN, lw=3, label="AI 1（同一項的多種做法）")
    ax.plot([], [], color=FAINT, lw=9, label="六個 AI 的範圍")
    ax.legend(loc="lower left", bbox_to_anchor=(0, -0.32), ncol=3, frameon=False, fontsize=12)
    fig.savefig(OUT / "fig2_depends.png"); plt.close(fig)


# ---- 圖 4：成對重玩的比例與時間 ----
def fig4():
    s = J("paired/summary.json")["units"]
    tc = J("paired/timecourse.json")
    fa, a = plt.subplots(figsize=(8.5, 5.0))
    fb, b = plt.subplots(figsize=(9.5, 5.4))
    conds = [("flip", "換掉私有資訊"), ("null", "只讓走法\n隨機不同"), ("relabel", "換私有資訊，\n但指向同一對"), ("kick", "只在一步\n改走法")]
    for j, (c, lab) in enumerate(conds):
        vals = [np.mean([s[u][c + t]["pair_change"][0] for t in "AB"]) for u in SIX]
        a.bar(j, vals[0], color=GREEN if c == "flip" else "#c9c2b4", width=0.62, zorder=2)
        a.plot(j + np.linspace(-0.18, 0.18, 5), vals[1:], "o", color=INK, ms=4.5, zorder=3)
        a.text(j, max(vals) + 0.03, f"AI 1：{vals[0]*100:.0f}%", ha="center", fontsize=13)
    a.set_xticks(range(4)); a.set_xticklabels([c[1] for c in conds], fontsize=12.5)
    pct_axis(a, "y"); a.set_ylabel("另一人最後站的那一對\n跟原版不同的回合")
    a.text(-0.12, 1.03, "a", transform=a.transAxes, fontsize=18, weight="bold")
    L = np.array(tc["lags"])
    lines = [("m1", "flip", GREEN, "-", "AI 1\n換掉私有資訊", 7.2),
             ("m1", "null", GREY, "-", "AI 1\n只讓走法隨機不同", -1.0),
             ("bot", "flip", INK, "--", "Bot\n換掉私有資訊", 9.6)]
    b.axvspan(4, 6, color="#eef5f0", zorder=0)
    b.text(5, 10.3, "AI 1 約從這裡\n開始和對照不同", ha="center", va="top", fontsize=11.5, color=GREEN)
    for u, key, col, ls, lab, ly in lines:
        r = tc["units"][u]["flipA"][key]
        m, lo, hi = -np.array(r["mean"]), -np.array(r["hi"]), -np.array(r["lo"])
        b.fill_between(L, lo, hi, color=col, alpha=0.15, lw=0)
        b.plot(L, m, color=col, ls=ls, lw=2.4)
        b.text(40.8, ly, lab, va="center", fontsize=11, color=col)
    b.axvline(0, color=INK2, lw=1, ls=":")
    b.text(0.5, -0.5, "第一次互相看到", fontsize=11.5, color=INK2, va="top")
    b.axhline(0, color=INK2, lw=0.8)
    b.set_xlim(-3, 40); b.set_ylim(-1.8, 10.5)
    b.set_xlabel("兩人第一次互相看到後的步數")
    b.set_ylabel("另一人比原版多靠近新的那一對（格）")
    b.text(-0.1, 1.03, "b", transform=b.transAxes, fontsize=18, weight="bold")
    fa.savefig(OUT / "fig4a_pairs.png"); fb.savefig(OUT / "fig4b_timing.png"); plt.close(fa); plt.close(fb)


# ---- 圖 5：站定前先等一步 ----
def fig5():
    q = J("q3_behavior.json")["units"]
    names = [f"ai{m}" for m in range(1, 7)]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for j, (k, col) in enumerate([("lock", GREEN), ("leave", "#c9c2b4")]):
        vals = [q[n]["pause_before_lock"][k]["rate"] for n in names]
        ax.bar(j, vals[0], color=col, width=0.55, zorder=2)
        ax.plot(j + np.linspace(-0.15, 0.15, 5), vals[1:], "o", color=INK, ms=4.5, zorder=3)
        ax.text(j, max(vals) + 0.03, f"AI 1：{vals[0]*100:.0f}%", ha="center", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["後來在格上站定", "後來又走開"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 0.85); ax.set_yticks([0, .2, .4, .6, .8]); ax.set_yticklabels(["0", "20%", "40%", "60%", "80%"])
    ax.set_ylabel("走上圖案格的前一步\n在格外原地等的比例")
    fig.savefig(OUT / "fig5_pause.png"); plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig4(); fig5()
