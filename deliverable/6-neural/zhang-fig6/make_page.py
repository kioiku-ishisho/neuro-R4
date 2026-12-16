"""〈逐項對照 Zhang 等人（2025）的圖 6〉的組頁程式：從訓練專案複製圖、填入表 1，套用〈AI 的網路狀態分析〉的樣式。
正文在 body.html；圖由訓練專案 rl-train/analysis/neural/fig6_*.py 產生（數字在 rl-train/runs/fig6/）。
用法：python3 -I make_page.py
"""
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
RL = HERE.parents[2] / "rl-train"
FIGS = ["b2_1_size.png", "b2_2_disrupt.png", "b1_2_own.png", "b1_3_partner_t.png", "b4_1_partner_var.png",
        "b4_2_stages.png", "b4_3_vs_perf.png", "b5_1_success.png", "b3_2_overlap.png"]

(HERE / "figs").mkdir(exist_ok=True)
for f in FIGS:
    shutil.copy(RL / "analysis/neural/figs/fig6" / f, HERE / "figs" / f)

bt = json.load(open(RL / "runs/fig6/behavior_table.json"))
name = lambda k: k.replace("非社交 ", "非社交 AI ")
rows = "".join(f'<tr><td>{name(k)}</td>' + "".join(f'<td class="num">{v[c]:.0%}</td>' for c in ("success", "wrong", "timeout", "own_ok", "blocked", "vis"))
               + f'<td class="num">{v["T"]:.0f}</td></tr>' for k, v in bt.items())
table = ('<thead><tr><th></th><th class="num">成功</th><th class="num">站錯</th><th class="num">超時</th><th class="num">站到合自己線索的格</th>'
         '<th class="num">被隊友擋住的步</th><th class="num">看得到隊友的步</th><th class="num">平均步數</th></tr></thead>'
         f"<tbody>{rows}</tbody>")

src = (HERE.parent / "index.html").read_text()
style = "".join(re.findall(r"<style>.*?</style>", src, re.S))
style += "<style>caption{caption-side:top;text-align:left;font-family:var(--sans);font-size:14px;color:var(--fg2);padding-bottom:6px}ol.lede{padding-left:1.4em}ol.lede li{margin:4px 0}</style>"
body = (HERE / "body.html").read_text().replace("TABLE_1", table)
body = re.sub(r'<img src="(figs/[^"]+)"([^>]*)>', r'<a href="\1" target="_blank"><img src="\1"\2></a>', body)   # 手機上點開看原尺寸
page = f"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>逐項對照 Zhang 圖 6</title>
{style}
</head>
<body>
{body}
</body>
</html>
"""
(HERE / "index.html").write_text(page)
print("wrote", HERE / "index.html")
