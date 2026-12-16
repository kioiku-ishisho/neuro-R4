"""〈AI 的行為分析〉方法節的兩張表（第 1、2 節），從 rl-train 結果檔產生 HTML 片段，貼進 index.html 的方法節。
AI 1＝m1（六個 AI 那一批開局）。用法：python3 make_tables.py > /tmp/tables.html
"""
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "rl-train/analysis/results/ablation"
SIX = [f"m{m}" for m in range(1, 7)]
J = lambda f: json.load(open(RES / f"{f}.json"))
pc = lambda v: f"{v*100:.1f}%"
rg = lambda vs: f"{min(vs)*100:.1f}%～{max(vs)*100:.1f}%"


def val(x):
    return x[0] if isinstance(x, list) else x


def q1():
    q = J("q1_baselines")
    six = [q["normal"][f"model{i}"] for i in range(1, 7)]
    m = q["normal"]["model1"]
    rows = [("AI 1", m, None), ("六個 AI", None, six)]
    for k, lab in [("random_uniform5", "隨機移動（每步五個動作均勻抽）"), ("random_move95", "隨機移動（95% 移動、5% 停）"),
                   ("untrained", "未訓練網路＊"), ("fixed_pair", "事先約好固定站一對（不交換資訊）"), ("bot", "Bot 對 Bot")]:
        ps = q["conditions"][k]["per_set"]
        rows.append((lab, ps.get("six") or ps["net2"], None))
    out = ['<div class="tscroll"><table>',
           '<tr><th>玩法</th><th class="num">成功</th><th class="num">站錯</th><th class="num">超時</th><th class="num">站定步數中位數</th></tr>']
    for lab, r, six in rows:
        if six:
            cells = [rg([val(s[k]) for s in six]) for k in ("success", "wrong", "timeout")]
            med = f"{min(val(s['median_lock_step']) for s in six):g}～{max(val(s['median_lock_step']) for s in six):g}"
        else:
            s = r["success"]
            cells = [f"{pc(s[0])} [{s[1]*100:.1f}, {s[2]*100:.1f}]", pc(val(r["wrong"])), pc(val(r["timeout"]))]
            med = f"{val(r['median_lock_step']):g}"
        out.append(f'<tr><td>{lab}</td>' + "".join(f'<td class="num">{c}</td>' for c in cells) + f'<td class="num">{med}</td></tr>')
    out.append("</table></div>")
    return "\n".join(out)


ROWS = [  # (組, 名稱, 方式, 檔, 變體)
    ("隊友", "看不到隊友", "拿掉", "R1", None),
    ("隊友", "隊友位置換成另一回合同一步的位置", "換掉", "P6", None),
    ("隊友", "隊友換成另一個 AI", "換掉", "P10", None),
    ("隊友", "兩人可以互相穿過（拿掉碰撞）", "改規則", "E1", None),
    ("私有資訊", "私有資訊清零（兩人）", "拿掉", "R3", None),
    ("私有資訊", "兩人的私有資訊換成亂數", "換掉", "P1", None),
    ("私有資訊", "只把 1P 的換成亂數", "換掉", "P2", None),
    ("私有資訊", "只把 2P 的換成亂數", "換掉", "P3", None),
    ("私有資訊", "只換掉一人的私有資訊（換成另一個值；1P／2P）", "換掉", "P4", "list"),
    ("地圖", "四格圖案的位置輸入清零", "拿掉", "R2", None),
    ("地圖", "四格圖案的位置換成另一回合的擺法", "換掉", "P5", None),
    ("地圖", "只轉一人的地圖（7 種旋轉或鏡像 × 2 人）", "換掉", "P8", "range"),
    ("地圖", "兩人的地圖一起轉（7 種）", "換掉", "P9", "range"),
    ("其他輸入與網路狀態", "剩餘步數設為 0", "拿掉", "R4", None),
    ("其他輸入與網路狀態", "剩餘步數打亂順序", "換掉", "P7", None),
    ("其他輸入與網路狀態", "自己是否已站定的旗標清零", "拿掉", "R5", None),
    ("其他輸入與網路狀態", "座標數值與可見旗標（13 個，位置的另一種寫法）清零", "拿掉", "R6", None),
    ("其他輸入與網路狀態", "每一步都清空網路狀態", "拿掉", "R7", None),
]


def q2():
    n = J("normal")["units"]
    out = ['<div class="tscroll wide"><table class="qtable">',
           '<tr><th>改了什麼</th><th>方式</th><th class="num">AI 1 成功</th><th class="num">站錯</th><th class="num">超時</th>'
           '<th class="num">成功的變化（百分點）</th><th class="num">六個 AI 成功</th></tr>',
           f'<tr><td>原版</td><td class="kind">—</td><td class="num">{pc(n["m1"]["success"])}</td><td class="num">{pc(n["m1"]["wrong"])}</td>'
           f'<td class="num">{pc(n["m1"]["timeout"])}</td><td class="num">—</td><td class="num">{rg([n[u]["success"] for u in SIX])}</td></tr>']
    last = None
    for g, lab, kind, f, var in ROWS:
        if g != last:
            out.append(f'<tr class="grp"><td colspan="7">{g}</td></tr>'); last = g
        d = J(f)
        if f == "P10":
            a1 = [v for k, v in d["units"].items() if "m1" in k.split("_")]
            six = [v["success"] for v in d["units"].values()]
            cells = [rg([v["success"] for v in a1]), rg([v["wrong"] for v in a1]), rg([v["timeout"] for v in a1]), "—",
                     f"{rg(six)}（30 組）"]
        elif var:
            vs = list(d["variants"].values())
            u = [v["units"]["m1"] for v in vs]
            dif = [v["units"]["m1"]["diff_vs_normal"]["success"] for v in vs]
            six = [v["units"][x]["success"] for v in vs for x in SIX]
            if var == "list":
                cells = ["／".join(pc(x["success"]) for x in u), "／".join(pc(x["wrong"]) for x in u),
                         "／".join(pc(x["timeout"]) for x in u), "／".join(f"{x[0]*100:+.1f}" for x in dif), rg(six)]
            else:
                cells = [rg([x["success"] for x in u]), rg([x["wrong"] for x in u]), rg([x["timeout"] for x in u]),
                         f"{min(x[0] for x in dif)*100:+.1f}～{max(x[0] for x in dif)*100:+.1f}", rg(six)]
        else:
            u = d["units"]["m1"]
            df = u["diff_vs_normal"]["success"]
            cells = [pc(u["success"]), pc(u["wrong"]), pc(u["timeout"]),
                     "0（逐回合相同）" if f == "R5" else f"{df[0]*100:+.1f} [{df[1]*100:+.1f}, {df[2]*100:+.1f}]",
                     "同原版" if f == "R5" else rg([d["units"][x]["success"] for x in SIX])]
        out.append(f'<tr><td>{lab}</td><td class="kind">{kind}</td>' + "".join(f'<td class="num">{c}</td>' for c in cells) + "</tr>")
    out.append("</table></div>")
    return "\n".join(out)


if __name__ == "__main__":
    print(q1()); print("@@SPLIT@@"); print(q2())
