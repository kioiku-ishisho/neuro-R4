"""第 4 樣（AI 的架構與訓練）的圖，版式仿 Zhang 2025 Fig. 5 的示意與學習曲線。資料讀 ../../rl-train/runs/，只讀不重算。
輸出 figs/figA_agent.png、figB_training.png、figC_retrains.png。
用法：python3 make_figs.py（系統 python3 的 matplotlib 即可；圖上文字用微軟正黑體，跟正文用詞一致）
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle, RegularPolygon
import numpy as np

HERE = Path(__file__).resolve().parent
RL = HERE.parents[1] / "rl-train"
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)
GAMES_PER_UPDATE = 256
for _f in ("msjh.ttc", "msjhbd.ttc"):
    _p = Path.home() / ".local/share/fonts" / _f
    if _p.exists():
        font_manager.fontManager.addfont(str(_p))

INK, INK2, GRID = "#2b2b2b", "#6b6b6b", "#d9d9d9"
P1, P2 = "#1f7a52", "#7a4fb0"
RED, BLUE = "#c8473a", "#3b6fc4"
STAGE_FILL = ["#f3f3f3", "#ffffff"]
plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"], "font.size": 13, "axes.unicode_minus": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def box(ax, x, y, w, h, text, fc="#ffffff", ec=INK, size=13, color=INK, lw=1.6, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight)


def arrow(ax, a, b, color=INK, lw=1.6, style="-|>", rad=0.0, ms=14):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}"))



# ---------- 讀訓練紀錄 ----------
def curve(run, seed, cut=None, key="success"):
    L = [json.loads(l) for l in open(RL / "runs" / run / "log.jsonl")]
    u = np.array([d["update"] for d in L]); v = np.array([d[key][seed] for d in L])
    if cut is not None:
        m = u <= cut; u, v = u[m], v[m]
    return u, v


def smooth(v, k=5):
    if len(v) < k:
        return v
    p = np.pad(v, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(p, np.ones(k) / k, mode="valid")



# (run, 用哪個 seed, 用到第幾個 update 的存檔, 第幾關, 這一段在練什麼)
AI1 = [("G1_S3b", 0, 13000, 1, ""), ("G2_extra", 0, 20400, 2, ""),
       ("G3a_relabel", 1, None, 3, "practice"), ("G3a_relabel2", 1, None, 3, "practice"),
       ("G3w_signame", 1, None, 3, "practice+bonus"), ("G3w_signame2", 1, None, 3, "practice+bonus"),
       ("G3s_w", 1, None, 3, "practice+bonus"), ("G3s_L1", 1, None, 3, "bonus"),
       ("G3s_L1noaux", 1, None, 3, ""), ("G3s_s1x3", 2, 12600, 3, ""),
       ("G4_L2", 2, 6900, 4, ""), ("G5_L3", 2, None, 5, ""), ("G5_L3b", 2, 13200, 5, "")]


STAGE_SHORT = {1: "第 1 關\n只有一人\n在走", 2: "第 2 關\n兩人都知道\n完整答案", 3: "第 3 關\n各知道一半", 4: "第 4 關\n私有資訊\n只在第 1 步", 5: "第 5 關\n正式規則"}


def tile(ax, cx, cy, col, shape, r=.32):
    if shape == "c":
        ax.add_patch(Circle((cx, cy), r, fc=col, ec="none"))
    else:
        ax.add_patch(Rectangle((cx - r * .9, cy - r * .9), r * 1.8, r * 1.8, fc=col, ec="none"))


# ---------- 圖 A：環境＋網路 ----------
def figA():
    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    ax.set_xlim(0, 28.6); ax.set_ylim(-0.6, 9.9); ax.axis("off"); ax.set_aspect("equal")
    # a：地圖
    ax.text(0, 9.6, "a", fontsize=18, weight="bold", va="top")
    ox, oy, g = 0.9, 0.0, 0.9
    for i in range(11):
        ax.plot([ox, ox + 10 * g], [oy + i * g] * 2, color=GRID, lw=.8)
        ax.plot([ox + i * g] * 2, [oy, oy + 10 * g], color=GRID, lw=.8)
    C = lambda c, r: (ox + (c + .5) * g, oy + (9 - r + .5) * g)
    me, pa = (3, 6), (5, 4)
    ax.add_patch(Rectangle((ox + (me[0] - 3) * g, oy + (9 - me[1] - 3) * g), 7 * g, 7 * g, fill=False, ec=P1, lw=2, ls=(0, (4, 3))))
    for (c, r), col, sh in [((1, 1), RED, "c"), ((7, 2), RED, "s"), ((8, 7), BLUE, "c"), ((2, 8), BLUE, "s")]:
        tile(ax, *C(c, r), col, sh)
    for (c, r), col, lab in [(me, P1, "1P"), (pa, P2, "2P")]:
        ax.add_patch(Circle(C(c, r), .34, fc=col, ec="white", lw=1.5))
        ax.text(*C(c, r), lab, ha="center", va="center", fontsize=8.5, color="white", weight="bold")
    ax.text(ox + 5 * g, -0.45, "2P 在 1P 周圍 7×7 內，1P 才看得到它", ha="center", va="top", fontsize=13, color=P1)
    # b：網路
    ax.text(11.2, 9.6, "b", fontsize=18, weight="bold", va="top")
    rows = ["自己的位置", "隊友的位置\n（在視野內時）", "四個圖案格的位置", "私有資訊\n（只在第 1 步）", "剩餘步數、\n自己是否已站定"]
    y = 8.4
    for t in rows:
        box(ax, 11.6, y - 1.25, 4.6, 1.15, t, size=11.5)
        arrow(ax, (16.2, y - .68), (16.6, 4.6), color=INK2, lw=1.1, ms=10)
        y -= 1.55
    ax.text(11.6, 0.8, "＋上述位置的 x、y 座標\n＝每步 619 個數字", ha="left", va="top", fontsize=11, color=INK2)
    box(ax, 16.6, 3.5, 1.95, 2.2, "全連接層\n128", size=10.5)
    arrow(ax, (18.55, 4.6), (19.0, 4.6))
    box(ax, 19.0, 3.3, 2.6, 2.6, "GRU\n128", fc="#fff3cf", size=14, weight="bold")
    arrow(ax, (19.7, 5.9), (20.9, 5.9), rad=-1.5, ms=12)
    ax.text(20.3, 7.05, "網路狀態", ha="center", fontsize=12.5, color=INK2)
    box(ax, 22.4, 5.0, 6.0, 1.35, "下一步：上 下 左 右 停", size=12)
    box(ax, 22.4, 2.85, 6.0, 1.35, "預期得分", size=12)
    arrow(ax, (21.6, 5.0), (22.4, 5.67)); arrow(ax, (21.6, 4.2), (22.4, 3.52))
    ax.text(25.4, 1.2, "同一個網路，\n複製給 1P 與 2P", ha="center", fontsize=12.5, style="italic", color=INK)
    fig.savefig(OUT / "figA_agent.png"); plt.close(fig)


# ---------- 圖 B：AI 1 的學習曲線 ----------
def figB():
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x0, spans, xs, vs = 0.0, [], [], []
    for run, seed, cut, st, note in AI1:
        u, v = curve(run, seed, cut)
        x = x0 + u * GAMES_PER_UPDATE / 1e4
        xs.append((x, "practice" in note)); vs.append(smooth(v))
        if spans and spans[-1][0] == st:
            spans[-1][2] = x[-1]
        else:
            spans.append([st, x0, x[-1]])
        x0 = x[-1]
    for k, (s, a, b) in enumerate(spans):
        ax.axvspan(a, b, color=STAGE_FILL[k % 2], zorder=0, lw=0)
        ax.text((a + b) / 2, 1.25, STAGE_SHORT[s], ha="center", va="top", fontsize=12.5, color=INK)
    bon = [(x[0], x[-1]) for (x, _), (r, sd, c, st, note) in zip(xs, AI1) if "bonus" in note]
    for a, b in bon:
        ax.add_patch(Rectangle((a, 0.955), b - a, 0.03, color="#e2a03f", lw=0, zorder=2))
    ax.text(bon[-1][1] + 20, 0.97, "額外獎勵", fontsize=11.5, color="#b9781f", va="center")
    for (x, prac), v in zip(xs, vs):
        ax.plot(x, v, color="#9cc9b3" if prac else P1, lw=1.8, zorder=3)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=P1, lw=2), Line2D([], [], color="#9cc9b3", lw=2)],
              ["該關規則", "簡化練習版"], loc="lower right", fontsize=11.5, frameon=False)
    s3 = next(a for st, a, b in spans if st == 3)
    ax.hlines(0.5, s3, x0, color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.text(x0 + 30, 0.5, "不從隊友\n取得資訊時\n的上限", ha="left", va="center", fontsize=11.5, color=INK2, clip_on=False)
    ax.set_xlim(0, x0); ax.set_ylim(0, 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("訓練回合數（萬）"); ax.set_ylabel("成功率")
    ax.set_yticks([0, .5, 1]); ax.set_yticklabels(["0", "50%", "100%"])
    fig.savefig(OUT / "figB_training.png"); plt.close(fig)
    return x0


# ---------- 圖 C：重練 10 次的最終成功率 ----------
FAIL = "#b0b0b0"


def figC():
    final = []
    for rep in ("rep_A", "rep_B"):
        ev = json.load(open(RL / "runs" / rep / "eval_L3" / "eval.json"))
        final += [ev["seeds"][str(s)]["normal"]["success"][0] for s in range(5)]
    final = np.sort(np.array(final))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ok = final > 0.55
    ax.scatter(np.arange(10), final, s=90, c=[P1 if o else FAIL for o in ok], zorder=3, edgecolor="white", lw=1)
    ax.scatter([10.4], [0.787], s=170, marker="*", color=INK, zorder=3)
    ax.text(10.4, 0.84, "AI 1", ha="center", fontsize=12.5, color=INK)
    ax.axhline(0.5, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(9.4, 0.52, "50%", ha="right", va="bottom", fontsize=12, color=INK2)
    ax.text(1, 0.24, "沒學會", ha="center", fontsize=12.5, color=INK2)
    ax.text(7, 0.86, "學會", ha="center", fontsize=12.5, color=P1, weight="bold")
    ax.set_xlim(-.7, 11.0); ax.set_ylim(0, 1); ax.set_xticks([])
    ax.set_xlabel("重練 10 次，依成功率排序"); ax.set_ylabel("成功率")
    ax.set_yticks([0, .5, 1]); ax.set_yticklabels(["0", "50%", "100%"])
    fig.savefig(OUT / "figC_retrains.png"); plt.close(fig)
    return final


if __name__ == "__main__":
    figA()
    total = figB()
    final = figC()
    print(f"AI 1 訓練總回合數 {total:.0f} 萬；重練 10 次最終成功率 {[round(f, 3) for f in final]}")
