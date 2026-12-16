"""第 6 樣（網路狀態分析）的圖。只讀 ../../rl-train/analysis/results/neural/ 的結果檔，不重算。
輸出 figs/fig1_method.png（做法示意）、fig2_when.png（交換時間與改站比例）、fig_read.png（從網路狀態讀隊友的私有資訊）、
fig3_example.png（三組在第一個共享方向上的散點）、fig4_plsc.png（共享方向裡有什麼）。頁面上的圖號依出現順序，跟檔名不同。
用法：python3 -I make_figs.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "rl-train/analysis/results/neural"
OUT = HERE / "figs"; OUT.mkdir(exist_ok=True)
for _f in ("msjh.ttc", "msjhbd.ttc"):
    _p = Path.home() / ".local/share/fonts" / _f
    if _p.exists():
        font_manager.fontManager.addfont(str(_p))
INK, INK2 = "#2b2b2b", "#6b6b6b"
GREEN, GREY, LGREY, PURPLE = "#1f7a52", "#8a8a8a", "#b9b9b9", "#7a4fb0"
RED, BLUE = "#d2453a", "#2f6fd0"
plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"], "font.size": 15, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
                     "axes.unicode_minus": False})


# ---- 圖 1：做法示意 ----
def fig1():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis("off")
    xs = np.linspace(2.6, 8.2, 9)
    t0, ts = 3, 6                                   # 兩人第一次互相看到、交換的那一步（示意）
    rows = [(3.3, "原版", "1P 拿到紅色", RED), (1.2, "另一版", "只把 1P 換成藍色", BLUE)]
    for y, name, desc, col in rows:
        ax.text(0.15, y + 0.18, name, fontsize=17, fontweight="bold", va="center", color=INK)
        ax.text(0.15, y - 0.32, desc, fontsize=14, va="center", color=col)
        ax.plot([xs[0] - 0.3, xs[-1] + 0.3], [y, y], color="#d6d3cc", lw=2, zorder=0)
        for i, x in enumerate(xs):
            if i < t0:
                fc = "#bdbdbd"
            elif y > 2:
                fc = "#e8b4ae" if i <= ts else ("#9fc3f0" if i == ts + 1 else "#cdb8ea")
            else:
                fc = "#9fc3f0"
            ax.add_patch(Circle((x, y), 0.22, fc=fc, ec=INK, lw=1.2, zorder=2))
    ax.plot([xs[t0] - 0.33] * 2, [0.45, 4.1], ls="--", color=INK2, lw=1.4)
    ax.text(xs[t0] - 0.33, 4.3, "兩人第一次互相看到", ha="center", fontsize=13.5, color=INK2)
    ax.add_patch(FancyArrowPatch((xs[ts] + 0.05, 1.45), (xs[ts + 1] - 0.05, 3.05), arrowstyle="-|>", mutation_scale=22,
                                 lw=2.4, color=GREEN, zorder=3))
    ax.text(xs[ts] + 0.62, 2.25, "第 t 步：把原版 2P 的\n網路狀態換成另一版的", fontsize=13.5, color=GREEN, va="center")
    ax.text(xs[0] - 0.3, 0.2, "● ＝ 2P 每一步的網路狀態（128 個數字）。灰＝兩版相同；紅＝原版；藍＝另一版；紫＝換入後照原版畫面繼續玩", fontsize=13, color=INK2)
    ax.add_patch(FancyBboxPatch((8.75, 2.75), 2.1, 1.1, boxstyle="round,pad=0.05", fc="#fff", ec=INK, lw=1.2))
    ax.text(9.8, 3.3, "原版 2P 最後站\n原來那一對，還是\n新的那一對？", ha="center", va="center", fontsize=13)
    fig.savefig(OUT / "fig1_method.png"); plt.close(fig)


S = json.load(open(RES / "interchange_summary.json"))
KS = [-2, 0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30]
DON = [("flip", "換成另一版（1P 拿藍色）的網路狀態", GREEN, "-"),
       ("relabel", "對照：換私有資訊，但指向同一對", GREY, "-"),
       ("null", "對照：只讓走法隨機不同", LGREY, "--")]


def fig2():
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ks = np.array(KS); sel = ks >= 0
    for dc, lab, col, ls in DON:
        a = np.array([[np.nanmean([S[f"m{m}_{X}"]["rows"][dc][i]["all"]["other"] for X in "AB"]) for i in range(len(KS))]
                      for m in range(1, 7)])[:, sel] * 100
        ax.fill_between(ks[sel], a.min(0), a.max(0), color=col, alpha=0.15, lw=0)
        ax.plot(ks[sel], a[0], color=col, lw=2.6, ls=ls, marker="o", ms=5, label=lab)
    ax.set_xlabel("交換的時間：兩人第一次互相看到之後第幾步")
    ax.set_ylabel("原版 2P 改站新的那一對（%）")
    ax.set_ylim(0, 100); ax.set_xlim(-0.5, 30.5); ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.legend(frameon=False, loc="upper left", fontsize=13)
    ax.grid(axis="y", color="#e6e3dc", lw=0.8); ax.set_axisbelow(True)
    fig.savefig(OUT / "fig2_when.png"); plt.close(fig)


def fig3():
    E = json.load(open(RES / "plsc_example.json"))
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.9), sharex=True, sharey=True)
    for ax, (name, title, col) in zip(axs, (("真搭檔", "a　真隊友\n一起玩的 2P", GREEN), ("假搭檔", "b　假隊友\n另一次遊戲的 2P", PURPLE),
                                              ("未訓練2P", "c　未訓練網路\n看到同樣的畫面", GREY))):
        e = E[name]
        ax.scatter(e["sx"], e["sy"], s=4, alpha=0.25, color=col, lw=0, rasterized=True)
        ax.set_title(title, loc="left", fontsize=15)
        ax.text(0.04, 0.95, f"相關 {e['r_all']:.2f}", transform=ax.transAxes, va="top", fontsize=15, color=INK)
        ax.set_xlabel("1P 的數值")
        ax.set_aspect("auto")
    axs[0].set_ylabel("2P 的數值")
    fig.savefig(OUT / "fig3_example.png"); plt.close(fig)


G = ["共同", "自己的位置", "隊友現在的位置", "隊友的過去", "隊友3步後的位置"]
GL = ["第幾步、圖案在哪\n（兩人都看得到）", "自己的位置", "隊友現在的位置\n（看得到時）", "隊友最後被看到\n的位置", "隊友 3 步後的位置"]
CONDS = [("real", "真隊友", GREEN), ("fake", "假隊友（另一次遊戲的 2P）", PURPLE), ("replay", "未訓練網路（看到同樣畫面）", LGREY)]


def fig4():
    D = {m: json.load(open(RES / f"plsc_content_m{m}.json")) for m in range(1, 7)}
    fig, ax = plt.subplots(figsize=(10, 6.2))
    y = np.arange(len(G))[::-1]; h = 0.26
    for j, (c, lab, col) in enumerate(CONDS):
        v = np.array([[np.mean([np.mean([s[f"{seat}_共享"]["unique"][g] for s in D[m][c]]) for seat in ("1P", "2P")])
                       for g in G] for m in D]) * 100
        yy = y + (1 - j) * h
        ax.barh(yy, v.mean(0), height=h * 0.9, color=col, alpha=0.88, label=lab)
        for m in range(6):
            ax.plot(v[m], yy, "o", ms=3.2, color="#333333", alpha=0.7)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(GL, fontsize=15)
    ax.set_xlabel("只有這一項解釋得了的部分（%）", fontsize=15)
    ax.tick_params(axis="x", labelsize=14)
    ax.legend(frameon=False, loc="lower right", fontsize=14)
    fig.savefig(OUT / "fig4_plsc.png"); plt.close(fig)


READ = [("h_hgb", "網路狀態", GREEN, "-"), ("B1_hgb", "看過的畫面（不用網路狀態）", GREY, "--")]
BINLAB = ["看到前", "0", "1～2", "3～5", "6～10", "11～20", "21～30", "31～50"]


def fig_read():
    D = [json.load(open(RES / f"partner_hint_m{m}.json"))["curve_from_first_sight"]["all"] for m in range(1, 7)]
    x = np.arange(len(BINLAB))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for key, lab, col, ls in READ:
        a = np.array([[c[key]["v"] for c in d] for d in D])
        ax.fill_between(x, a.min(0), a.max(0), color=col, alpha=0.15, lw=0)
        ax.plot(x, a[0], color=col, lw=2.6, ls=ls, marker="o", ms=5, label=lab)
    ax.axhline(0.5, color=INK2, lw=1, ls="-", zorder=0)
    ax.text(len(BINLAB) - 0.6, 0.505, "亂猜 0.5", ha="right", va="bottom", fontsize=13, color=INK2)
    ax.axvline(0.5, color=INK2, lw=1.2, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(BINLAB, fontsize=14)
    ax.set_xlabel("兩人第一次互相看到之後第幾步")
    ax.set_ylabel("讀對率")
    ax.set_ylim(0.45, 0.95); ax.set_xlim(-0.4, len(BINLAB) - 0.6)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.1, 1.0), fontsize=13)
    ax.grid(axis="y", color="#e6e3dc", lw=0.8); ax.set_axisbelow(True)
    fig.savefig(OUT / "fig_read.png"); plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig_read(); fig3(); fig4()
    print("ok")
