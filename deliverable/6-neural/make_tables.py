"""第 6 樣方法節的表（HTML 片段），從 rl-train 結果檔產生。輸出 tables.html（貼進 index.html 方法節）。用法：python3 -I make_tables.py"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "rl-train/analysis/results"
S = json.load(open(RES / "neural/interchange_summary.json"))
KS = [-2, 0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30]
pc = lambda v: "—" if v is None else f"{v*100:.0f}%"


def span(lo, hi, unit="%"):
    """範圍；上下限相同時寫單一值。"""
    return f"{lo}{unit}" if lo == hi else f"{lo}{unit}～{hi}{unit}"


out = []
# 表 1：交換網路狀態，各 AI（兩方向平均）
out.append('<div class="tscroll wide"><table class="qtable"><thead><tr><th>AI</th><th class="num">第一次互相看到時交換</th><th class="num">第 10 步交換</th><th class="num">第 20 步交換</th><th class="num">第 25 步交換</th><th class="num">兩種對照（第 0～30 步）</th><th class="num">第 25 步交換後沒站定</th></tr></thead><tbody>')
for m in range(1, 7):
    B = [S[f"m{m}_{X}"] for X in "AB"]
    f = lambda dc, k, key="other", sub="all": np.mean([b["rows"][dc][KS.index(k)][sub][key] for b in B])
    ctrl = [np.mean([b["rows"][dc][i]["all"]["other"] for b in B]) for dc in ("relabel", "null") for i in range(1, len(KS))]
    out.append(f'<tr><td style="white-space:nowrap">AI {m}</td><td class="num">{pc(f("flip",0))}</td><td class="num">{pc(f("flip",10))}</td><td class="num">{pc(f("flip",20))}</td>'
               f'<td class="num">{pc(f("flip",25))}</td><td class="num">{span(f"{min(ctrl)*100:.0f}", f"{max(ctrl)*100:.0f}")}</td><td class="num">{pc(f("flip",25,"nolock"))}</td></tr>')
out.append("</tbody></table></div>")
# 表 2：距離分層（六個 AI × 兩方向的範圍）
lab = ["0–1", "1–2", "2–3", "3–5", "5 以上"]
out.append('<div class="tscroll wide"><table class="qtable"><thead><tr><th>換入的網路狀態與原版的差距</th><th class="num">另一版（1P 拿藍色）</th><th class="num">對照：換私有資訊，但指向同一對</th><th class="num">對照：只讓走法隨機不同</th></tr></thead><tbody>')
for b in range(5):
    cells = []
    for dc in ("flip", "relabel", "null"):
        v = [S[k]["strat"][dc]["by_dist"][b]["other"] for k in S if S[k]["strat"][dc]["by_dist"][b]["other"] is not None]
        n = [S[k]["strat"][dc]["by_dist"][b]["n"] for k in S]
        cells.append(span(f"{min(v)*100:.0f}", f"{max(v)*100:.0f}") + f'<span class="kind">（{span(f"{min(n):,}", f"{max(n):,}", "")} 回合）</span>')
    out.append(f'<tr><td>{lab[b]}</td>' + "".join(f'<td class="num">{c}</td>' for c in cells) + "</tr>")
out.append("</tbody></table></div>")
# 表 3：共享方向的內容（真／假隊友、未訓練網路；六個 AI 範圍）
G = ["共同", "自己的位置", "隊友現在的位置", "隊友的過去", "隊友3步後的位置"]
GL = ["第幾步、圖案在哪（兩人都看得到）", "自己的位置", "隊友現在的位置（看得到時）", "隊友最後被看到的位置（與隔了幾步）", "隊友 3 步後的位置"]
D = {m: json.load(open(RES / f"neural/plsc_content_m{m}.json")) for m in range(1, 7)}
def val(m, c, sub, g=None, key="unique"):
    xs = [np.mean([s[f"{seat}_{sub}"][key] if g is None else s[f"{seat}_{sub}"]["unique"][g] for s in D[m][c]]) for seat in ("1P", "2P")]
    return float(np.mean(xs))
def rg(vals):
    a = np.array(vals) * 100
    lo, hi = a.min(), a.max()
    f = lambda x: "0.0" if abs(x) < 0.05 else f"{x:.1f}".replace("-", "−")
    return span(f(lo), f(hi), "")
SUBS = [("共享", "共享方向")]   # 個人方向三欄正文沒用到，不列
CN = [("real", "真隊友"), ("fake", "假隊友"), ("replay", "未訓練網路")]
out.append('<div class="tscroll wide"><table class="qtable"><thead><tr><th>解釋用的資訊</th>' + "".join(f'<th class="num">{sl}：{cl}</th>' for _, sl in SUBS for _, cl in CN) + '</tr></thead><tbody>')
for g, gl in zip(G, GL):
    out.append(f"<tr><td>{gl}</td>" + "".join(f'<td class="num">{rg([val(m, c, sub, g) for m in D])}</td>' for sub, _ in SUBS for c, _ in CN) + "</tr>")
out.append(f'<tr class="grp"><td colspan="{1 + len(SUBS) * len(CN)}">合計（模型另含私有資訊三項，見上文）</td></tr>')
out.append("<tr><td>全部項目一起的解釋量</td>" + "".join(f'<td class="num">{rg([val(m, c, sub, key="full") for m in D])}</td>' for sub, _ in SUBS for c, _ in CN) + "</tr>")
out.append("<tr><td>這兩個方向占網路狀態總變化</td>" + "".join(f'<td class="num">{rg([val(m, c, sub, key="var_frac") for m in D])}</td>' for sub, _ in SUBS for c, _ in CN) + "</tr>")
out.append("</tbody></table></div>")
(HERE / "tables.html").write_text("\n".join(out))
print("\n".join(out)[:3000])
