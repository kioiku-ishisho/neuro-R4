"""產生實驗 A/B 結果報告（report.html）。

讀 experiments/results/run_experiments_runs.csv 和 figures/run_experiments.png，
寫出 R4-G1/report.html。圖以 base64 內嵌，單一檔案可直接用瀏覽器打開。
筆記格的內容存在瀏覽器（localStorage），並可按「下載筆記」存成 Markdown。

用法（在 experiments/ 底下）：../.venv/bin/python make_report.py
"""
import base64
import csv
import html
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(HERE, 'results', 'run_experiments_runs.csv')
FIG = os.path.join(ROOT, 'figures', 'run_experiments.png')
OUT = os.path.join(ROOT, 'report.html')

rows = list(csv.DictReader(open(CSV, encoding='utf-8')))
CONDS = ['baseline', 'A', 'B']
NAMES = {'baseline': '沒限制', 'A': 'A：不准在旁邊停', 'B': 'B：不准逗留'}


def runs(cond):
    return [r for r in rows if r['condition'] == cond]


def main_run(cond):
    return next(r for r in runs(cond) if r['seed'] == '0')


def f(x, nd=3):
    return f'{float(x):.{nd}f}'


def rng(cond, key, nd=3):
    v = [float(r[key]) for r in runs(cond)]
    return f'{min(v):.{nd}f}–{max(v):.{nd}f}'


def pct(x):
    return f'{100 * float(x):.0f}%'


m = {c: main_run(c) for c in CONDS}
n_seeds = len(runs('baseline'))
img = base64.b64encode(open(FIG, 'rb').read()).decode()

# ---- 主結果表 ----
res_rows = ''.join(
    f'<tr><th>{NAMES[c]}</th>'
    f'<td><b>{f(m[c]["succ_among_nontimeout"])}</b><span class="ci">95% 範圍 {f(m[c]["succ_ci_lo"])}–{f(m[c]["succ_ci_hi"])}</span>'
    f'<span class="sub">{m[c]["n_success"]} / {m[c]["n_not_timeout"]} 局；{n_seeds} 組隨機數 {rng(c, "succ_among_nontimeout")}</span></td>'
    f'<td><b>{f(m[c]["timeout"])}</b><span class="sub">{m[c]["n_timeout"]} / {m[c]["n"]} 局；{n_seeds} 組隨機數 {rng(c, "timeout")}</span></td>'
    f'<td>{f(m[c]["mean_steps"], 1)}</td></tr>'
    for c in CONDS)

# 時間到：和沒限制比
def tdiff(c):
    r = m[c]
    return (f'+{f(r["timeout_diff_vs_base"])}（95% 範圍 {f(r["timeout_diff_ci_lo"])}–{f(r["timeout_diff_ci_hi"])}，'
            f'p = {float(r["timeout_p_vs_base"]):.0e}）')

b, A, B = m['baseline'], m['A'], m['B']

# ---- 假設對照 + 筆記格 ----
hyps = [
    ('h1', '在圖案格旁邊按「停」是 AI 1 傳遞資訊的手段', 'A：不准在旁邊停', '贏率（扣掉時間到）≈ 隨機 1/6',
     f'{f(A["succ_among_nontimeout"])}（沒限制 {f(b["succ_among_nontimeout"])}）'),
    ('h2', '在旁邊按「停」與會不會時間到無關', 'A：不准在旁邊停', '時間到比例不變',
     f'{f(A["timeout"])}（沒限制 {f(b["timeout"])}；差 {tdiff("A")}）'),
    ('h3', '在圖案格旁邊逗留是傳遞資訊的手段', 'B：不准逗留', '贏率（扣掉時間到）≈ 隨機 1/6',
     f'{f(B["succ_among_nontimeout"])}（沒限制 {f(b["succ_among_nontimeout"])}）'),
    ('h4', '在旁邊逗留與會不會時間到無關', 'B：不准逗留', '時間到比例不變',
     f'{f(B["timeout"])}（沒限制 {f(b["timeout"])}；差 {tdiff("B")}）'),
]
hyp_html = ''
for i, (key, h, op, pred, got) in enumerate(hyps, 1):
    hyp_html += f'''
<section class="card hyp">
  <div class="hyp-head"><span class="num">假設 {i}</span><h3>{html.escape(h)}</h3></div>
  <dl class="kv">
    <dt>操作</dt><dd>{op}</dd>
    <dt>預期</dt><dd>{pred}</dd>
    <dt>實際</dt><dd>{got}</dd>
  </dl>
  <label class="note-label" for="{key}-match">結果和預期相符嗎？</label>
  <textarea class="note" id="{key}-match" data-title="假設 {i}：結果和預期相符嗎？" rows="2" placeholder="學生填寫"></textarea>
  <label class="note-label" for="{key}-why">我們的詮釋（可能的解釋、還需要什麼檢查）</label>
  <textarea class="note" id="{key}-why" data-title="假設 {i}：我們的詮釋" rows="4" placeholder="學生填寫"></textarea>
</section>'''

page = f'''<!DOCTYPE html>
<html lang="zh-Hant-TW">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>R4-G1 實驗 A／B 結果</title>
<style>
  :root {{
    --bg:#f7f7f5; --card:#fff; --ink:#1d1d1f; --mute:#6b6b70; --line:#e3e3e0;
    --accent:#2a7de1; --note:#fffdf3; --noteline:#e9e2c4;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#17171a; --card:#212125; --ink:#ececef; --mute:#9a9aa2; --line:#34343a;
             --accent:#5aa0f0; --note:#2a2820; --noteline:#4a4530; }}
    .fig img {{ background:#fff; }}
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
         font:16px/1.65 -apple-system,"PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif; }}
  main {{ max-width:960px; margin:0 auto; padding:40px 20px 80px; }}
  h1 {{ font-size:28px; margin:0 0 4px; }}
  h2 {{ font-size:20px; margin:44px 0 12px; padding-bottom:6px; border-bottom:1px solid var(--line); }}
  h3 {{ font-size:17px; margin:0; }}
  .meta {{ color:var(--mute); font-size:14px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px 20px; margin:14px 0; }}
  table {{ width:100%; border-collapse:collapse; font-size:15px; }}
  th, td {{ text-align:left; padding:10px 8px; border-bottom:1px solid var(--line); vertical-align:top; }}
  thead th {{ color:var(--mute); font-weight:600; font-size:13px; }}
  td b {{ font-size:18px; font-variant-numeric:tabular-nums; }}
  .ci, .sub {{ display:block; color:var(--mute); font-size:13px; font-variant-numeric:tabular-nums; }}
  .fig img {{ width:100%; border-radius:8px; }}
  .fig figcaption {{ color:var(--mute); font-size:14px; margin-top:8px; }}
  .kv {{ display:grid; grid-template-columns:52px 1fr; gap:4px 12px; margin:12px 0 14px; }}
  .kv dt {{ color:var(--mute); }}
  .kv dd {{ margin:0; font-variant-numeric:tabular-nums; }}
  .hyp-head {{ display:flex; gap:10px; align-items:baseline; }}
  .num {{ background:var(--accent); color:#fff; font-size:12px; padding:2px 8px; border-radius:99px; white-space:nowrap; }}
  .note-label {{ display:block; font-size:14px; font-weight:600; margin:10px 0 4px; }}
  textarea.note {{ width:100%; resize:vertical; font:inherit; color:var(--ink); background:var(--note);
                   border:1px dashed var(--noteline); border-radius:8px; padding:10px 12px; }}
  textarea.note:focus {{ outline:2px solid var(--accent); border-color:transparent; }}
  ul {{ padding-left:20px; }} li {{ margin:4px 0; }}
  .bar {{ position:sticky; bottom:0; display:flex; gap:10px; align-items:center; justify-content:flex-end;
          padding:12px 20px; background:var(--card); border-top:1px solid var(--line); }}
  .bar span {{ color:var(--mute); font-size:13px; margin-right:auto; }}
  button {{ font:inherit; font-size:14px; border:1px solid var(--line); background:var(--card); color:var(--ink);
            padding:6px 14px; border-radius:8px; cursor:pointer; }}
  button.primary {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  code {{ font-size:13px; background:var(--bg); padding:1px 5px; border-radius:4px; }}
  @media print {{ .bar {{ display:none; }} textarea.note {{ border:1px solid #999; }} }}
</style>
</head>
<body>
<main>
<h1>圖案格旁邊的「停」與「逗留」：AI 1 的實驗 A／B</h1>
<div class="meta">R4-G1 · 2026-12-10 · AI 1 搭 AI 1 · 每種情況 2000 局（開局和原本紀錄相同）</div>

<h2>我們問什麼</h2>
<div class="card">
  <p style="margin-top:0">總體想法：兩個 AI 之間傳遞資訊，是贏率高於隨機的必要條件。我們猜 AI 1 用「在圖案格旁邊停／逗留」傳遞資訊，所以不讓它這樣做，看贏率和時間到會不會變。</p>
  <ul>
    <li><b>旁邊</b>：四個圖案格任何一個周圍的 8 格（含斜角），不含圖案格本身。</li>
    <li><b>實驗 A</b>：站在旁邊的格子時不准按「停」；在圖案格上按「停」（站定）不受影響。</li>
    <li><b>實驗 B</b>：在某個圖案格的九宮格裡連續待到第 3 步後，下一步不能還留在那個九宮格裡（含踩上圖案格），要先出去才能回來。被擋住、撞牆的步不算。五個動作都被禁止時，那一步不限制。</li>
    <li><b>被禁止的動作</b>：從 AI 原本的動作偏好中拿掉，剩下的照比例重抽。</li>
    <li><b>贏率</b>：扣掉時間到的局，贏 ÷（贏＋選錯）。<b>隨機</b> = 1/6（兩人隨便各站一個不同的圖案格，6 種站法只有 1 種對）。</li>
  </ul>
  <p class="meta" style="margin-bottom:0">完整定義：<code>experiments/design.md</code></p>
</div>

<h2>結果</h2>
<figure class="card fig">
  <img src="data:image/png;base64,{img}" alt="三種情況的贏率與時間到比例">
  <figcaption>左：扣掉時間到之後的贏率，虛線是隨機 1/6。右：時間到的比例（÷ 2000 局）。柱子是主要那組隨機數，短線是 95% 範圍；灰點是另外 5 組隨機數。</figcaption>
</figure>

<div class="card">
<table>
  <thead><tr><th>情況</th><th>贏率（扣掉時間到）</th><th>時間到比例</th><th>平均步數</th></tr></thead>
  <tbody>{res_rows}</tbody>
</table>
<p class="meta" style="margin-bottom:0">隨機 1/6 = 0.167。95% 範圍：重做很多次，真正的值大多會落在這段裡。</p>
</div>

<h2>限制實際作用了多少</h2>
<div class="card">
  <ul>
    <li><b>沒限制時</b>：AI 在旁邊按「停」平均每局 {f(b["beside_stop_per_ep"], 1)} 次（{pct(b["beside_stop_frac_ep"])} 的局至少一次）。</li>
    <li><b>實驗 A</b>：平均每局擋掉 {f(A["A_blocked_stop_per_ep"], 1)} 次「停」；限制後在旁邊按「停」變成 {f(A["beside_stop_per_ep"], 0)} 次。</li>
    <li><b>實驗 B</b>：平均每局把 AI 逼出九宮格 {f(B["B_would_stay_per_ep"], 1)} 次；五個動作都被禁止而不限制的步，平均每局 {f(B["B_allforbid_per_ep"], 1)} 次。B 的站定裡有 {pct(int(B["B_allforbid_lock_total"]) / int(B["n_locks"]))}（{B["B_allforbid_lock_total"]} / {B["n_locks"]}）發生在這種步，也就是走上圖案格後直接站定；我們判斷這比較像直接去圖案格，不算逗留，維持規則不改。</li>
  </ul>
  <p class="meta" style="margin-bottom:0">（每局兩個 AI 合計，主要那組隨機數。）</p>
</div>

<h2>怎麼確認結果可靠</h2>
<div class="card">
  <ul>
    <li>遊戲模擬重播原本 2000 局：位置、看不看得到對方、站定、步數、輸贏<b>全部一致</b>；AI 算出的動作偏好也和紀錄對得上。</li>
    <li>不加限制自己跑時，贏／選錯／時間到 = {f(b["success"])}／{f(b["wrong"])}／{f(b["timeout"])}，原本紀錄是 0.786／0.142／0.073，差異在隨機誤差內。</li>
    <li>另一個助手照 <code>design.md</code> 從頭寫了一份限制規則，跑出的每一步選擇和本程式完全相同。</li>
    <li>「沒時間到」和「兩人都站定」在每次執行都是同一批局。</li>
  </ul>
</div>

<h2>預期 vs 實際，與我們的詮釋</h2>
<p class="meta">下面的筆記格由我們自己填。內容會存在這個瀏覽器；要帶走請按頁面下方「下載筆記」。</p>
{hyp_html}

<section class="card">
  <label class="note-label" for="overall">整體：這兩個實驗告訴我們什麼？</label>
  <textarea class="note" id="overall" data-title="整體：這兩個實驗告訴我們什麼？" rows="5" placeholder="學生填寫"></textarea>
  <label class="note-label" for="next">接下來想做什麼</label>
  <textarea class="note" id="next" data-title="接下來想做什麼" rows="3" placeholder="學生填寫"></textarea>
</section>

<p class="meta">產生方式：<code>experiments/run_experiments.py</code>（模擬與圖）→ <code>experiments/make_report.py</code>（本頁）。</p>
</main>

<div class="bar">
  <span id="saved">筆記自動存在這個瀏覽器</span>
  <button id="clear">清空筆記</button>
  <button class="primary" id="dl">下載筆記（.md）</button>
</div>

<script>
const KEY = 'R4-G1-expAB-notes';
const notes = [...document.querySelectorAll('textarea.note')];
const saved = JSON.parse(localStorage.getItem(KEY) || '{{}}');
notes.forEach(t => {{ if (saved[t.id]) t.value = saved[t.id]; }});
const status = document.getElementById('saved');
function save() {{
  const o = {{}}; notes.forEach(t => o[t.id] = t.value);
  localStorage.setItem(KEY, JSON.stringify(o));
  status.textContent = '已存（' + new Date().toLocaleTimeString() + '）';
}}
notes.forEach(t => t.addEventListener('input', save));
document.getElementById('clear').onclick = () => {{
  if (!confirm('確定清空所有筆記？')) return;
  notes.forEach(t => t.value = ''); save();
}};
document.getElementById('dl').onclick = () => {{
  let md = '# R4-G1 實驗 A／B：我們的詮釋\\n\\n';
  notes.forEach(t => md += '## ' + t.dataset.title + '\\n\\n' + (t.value.trim() || '（未填）') + '\\n\\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([md], {{type:'text/markdown'}}));
  a.download = 'R4-G1_expAB_notes.md'; a.click();
}};
</script>
</body>
</html>
'''
open(OUT, 'w', encoding='utf-8').write(page)
print('wrote', OUT)
