# 把必敗開局這一串實驗畫成圖、整理成表（讀 data/ 裡的 json，不重跑模擬）。
# 需要 Python 3 + matplotlib（只有畫圖需要；模擬本身只要 Node.js）。
# 在這個資料夾執行：python3 make_figs.py  → figures/*.png、figures/tables.md
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

for f in ['/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc']:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    'font.family': ['WenQuanYi Zen Hei', 'sans-serif'], 'font.size': 11,
    'axes.edgecolor': '#c8c8c8', 'axes.labelcolor': '#444444', 'xtick.color': '#666666', 'ytick.color': '#666666',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'figure.dpi': 100,
})
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
SUCC, WRONG, TIME = '#257de0', '#f47230', '#b4b4b4'      # 成功／站錯／時間到（跟 Round_4 投影片一致）
S1, S2, S3 = '#257de0', '#f47230', '#00b894'              # 類別色前三格（已驗證）
NAME = ['紅圓', '紅方', '藍圓', '藍方']
SEEDS = ['1651', '1639', '1211']
os.makedirs('figures', exist_ok=True)
J = lambda p: json.load(open(p, encoding='utf8'))
pc = lambda x: f'{round(x * 100)}%'
tables = ['# 必敗開局實驗：表\n', '由 `make_figs.py` 從 `data/` 產生。全部是每種條件重玩 200 次（一般成功率是 2000 局）。\n']

def save(fig, name):
    fig.savefig(f'figures/{name}.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def note(fig, text, y=-0.02):
    fig.text(0.01, y, text, fontsize=8.5, color=MUTED, ha='left', va='top')

def stacked_h(ax, labels, rows, show_pct=True):
    """rows: [(succ, wrong, to)]，由上到下"""
    y = list(range(len(labels)))[::-1]
    for yi, (s, w, t) in zip(y, rows):
        left = 0
        for v, c in ((s, SUCC), (w, WRONG), (t, TIME)):
            if v > 0:
                ax.barh(yi, v, left=left, color=c, height=0.62, edgecolor='white', linewidth=1.5)
                if show_pct and v >= 0.12:
                    ax.text(left + v / 2, yi, pc(v), ha='center', va='center', fontsize=8.5,
                            color='white' if c != TIME else TEXT)
            left += v
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(['0', '25%', '50%', '75%', '100%'])
    ax.tick_params(axis='y', length=0)

def legend3(fig, y=1.02):
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=SUCC, label='成功'), Patch(color=WRONG, label='站錯'), Patch(color=TIME, label='時間到')],
               loc='upper left', bbox_to_anchor=(0.01, y), ncol=3, frameon=False, fontsize=10)

# ---------- 1. 換模型 ----------
base = [J(f'data/baseline_ai{i}.json')['succ'] for i in range(1, 7)]
fails = [J('data/fail.json')] + [J(f'data/fail_ai{i}.json') for i in range(2, 7)]
grid = [[base[i]] + [fails[i][s]['original']['succ'] for s in SEEDS] for i in range(6)]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
cols = ['一般開局\n（2000 局）', '1651', '1639', '1211']
for r in range(6):
    for c in range(4):
        v = grid[r][c]
        ax.add_patch(Rectangle((c, 5 - r), 0.96, 0.92, color=plt.cm.Blues(0.12 + 0.78 * v)))
        ax.text(c + 0.48, 5 - r + 0.46, pc(v), ha='center', va='center', fontsize=11, color='white' if v > 0.55 else TEXT)
ax.set_xlim(0, 4); ax.set_ylim(0, 6)
ax.set_xticks([c + 0.48 for c in range(4)]); ax.set_xticklabels(cols)
ax.set_yticks([5 - r + 0.46 for r in range(6)]); ax.set_yticklabels([f'AI {i}' for i in range(1, 7)])
ax.xaxis.tick_top(); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.axvline(1, color='white', lw=4)
ax.set_title('AI 1 的必敗開局，對其他 AI 大多不是必敗', loc='left', fontsize=13, color=TEXT, pad=34)
note(fig, '每個 AI 自己配自己。三個開局是挑 AI 1 最差的，對其他 AI 有選擇偏差。顏色越深成功率越高。')
save(fig, '1_換模型成功率')
tables.append('\n## 1. 換模型：每個 AI 自己配自己的成功率\n\n| | 一般開局 | 1651 | 1639 | 1211 |\n|---|---|---|---|---|\n' +
              '\n'.join(f'| AI {i+1} | ' + ' | '.join(pc(v) for v in grid[i]) + ' |' for i in range(6)) + '\n')

# ---------- 2. 同地圖換答案 ----------
C = J('data/compare.json')
fig, axes = plt.subplots(1, 3, figsize=(11, 2.9))
fig.subplots_adjust(wspace=0.15)
for j, (ax, s) in enumerate(zip(axes, SEEDS)):
    b = C[s]['byAnswer']
    stacked_h(ax, [f'答案 {a}' for a in NAME], [(b[a]['succ'], b[a]['wrong'], b[a]['timeout']) for a in NAME])
    if j: ax.set_yticklabels([])
    ax.set_title(f'開局 {s}', loc='left', fontsize=11.5, color=TEXT)
legend3(fig, 1.1)
fig.suptitle('同一張地圖只換答案：每局都有一組答案幾乎必敗', x=0.01, y=1.2, ha='left', fontsize=13, color=TEXT)
note(fig, '地形和起點固定，四種答案各重玩 200 次，同一串亂數。答案紅圓和藍方是同一對格子，紅方和藍圓是同一對，所以失敗總是成對出現。', y=-0.06)
save(fig, '2a_同地圖換答案_結果')

def tv(a, b):
    ks = set(a) | set(b); return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in ks) / 2
rows2 = []
fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True)
for ax, s in zip(axes, SEEDS):
    b = C[s]['byAnswer']
    la = lambda a, p: b[a]['players'][p]['lockAt']
    d = {'換1P線索': {p: (tv(la('紅圓', p), la('藍圓', p)) + tv(la('紅方', p), la('藍方', p))) / 2 for p in ('1P', '2P')},
         '換2P線索': {p: (tv(la('紅圓', p), la('紅方', p)) + tv(la('藍圓', p), la('藍方', p))) / 2 for p in ('1P', '2P')}}
    rows2.append((s, d))
    x = [0, 1]
    for j, (p, c) in enumerate((('1P', S1), ('2P', S2))):
        vals = [d['換1P線索'][p], d['換2P線索'][p]]
        bars = ax.bar([xi + (j - .5) * .36 for xi in x], vals, width=.34, color=c, label=f'{p} 站的位置改變')
        for xi, v in zip(x, vals):
            ax.text(xi + (j - .5) * .36, v + .015, pc(v), ha='center', va='bottom', fontsize=9, color=TEXT)
    ax.axhspan(0, 0.08, color='#f2f2f2', zorder=0)
    ax.set_xticks(x); ax.set_xticklabels(['只換 1P 的線索\n（顏色）', '只換 2P 的線索\n（形狀）'])
    ax.set_ylim(0, 1); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(['0', '25%', '50%', '75%', '100%'])
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(axis='x', length=0)
    ax.set_title(f'開局 {s}', loc='left', fontsize=11.5, color=TEXT)
axes[0].set_ylabel('最後站的格子分布改變多少')
axes[0].legend(loc='upper left', frameon=False, fontsize=9.5, bbox_to_anchor=(0, 1.0))
fig.suptitle('換線索之後，誰的站位跟著變？三局的失敗機制不同', x=0.01, y=1.04, ha='left', fontsize=13, color=TEXT)
note(fig, '改變量 = 兩種答案下「最後站哪格」分布的總變異距離（兩組配對取平均）。灰色底 = 重玩 200 次本身的雜訊（約 5–8%）。\n'
          '1651：換 1P 的線索連 1P 自己都幾乎不變；1639：誰的線索都幾乎不影響；1211：兩邊的線索都有作用。', y=-0.1)
save(fig, '2b_同地圖換答案_誰有用線索')
tables.append('\n## 2. 同地圖換答案\n\n### 成功／站錯／時間到\n\n| 開局 | 答案 | 成功 | 站錯 | 時間到 | 1P 在旁邊按停（次／局） | 2P 在旁邊按停 |\n|---|---|---|---|---|---|---|\n' +
              '\n'.join(f'| {s} | {a} | {pc(C[s]["byAnswer"][a]["succ"])} | {pc(C[s]["byAnswer"][a]["wrong"])} | {pc(C[s]["byAnswer"][a]["timeout"])} | '
                        f'{C[s]["byAnswer"][a]["players"]["1P"]["stopBesideTotal"]:.1f} | {C[s]["byAnswer"][a]["players"]["2P"]["stopBesideTotal"]:.1f} |'
                        for s in SEEDS for a in NAME) + '\n')
tables.append('\n### 換線索後站位改變多少（總變異距離，雜訊約 5–8%）\n\n| 開局 | 只換 1P 線索：1P 變 | 只換 1P 線索：2P 變 | 只換 2P 線索：1P 變 | 只換 2P 線索：2P 變 |\n|---|---|---|---|---|\n' +
              '\n'.join(f'| {s} | {pc(d["換1P線索"]["1P"])} | {pc(d["換1P線索"]["2P"])} | {pc(d["換2P線索"]["1P"])} | {pc(d["換2P線索"]["2P"])} |' for s, d in rows2) + '\n')

# ---------- 3. 只動一格 ----------
SH = J('data/shift.json')
fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
fig.subplots_adjust(wspace=0.06)
cmap = plt.cm.Blues
for ax, s in zip(axes, SEEDS):
    d = SH[s]
    ax.set_xlim(-0.5, 9.5); ax.set_ylim(9.5, -0.5); ax.set_aspect('equal')
    for i in range(11):
        ax.plot([i - .5, i - .5], [-.5, 9.5], color='#eeeeee', lw=.8, zorder=0)
        ax.plot([-.5, 9.5], [i - .5, i - .5], color='#eeeeee', lw=.8, zorder=0)
    bydest = {}
    for m in d['moves']: bydest.setdefault(tuple(m['dest']), []).append(m)
    for (x, y), ms in bydest.items():
        if len(ms) == 1:
            v = ms[0]['succ']
            ax.add_patch(Rectangle((x - .46, y - .46), .92, .92, color=cmap(0.15 + 0.8 * v), zorder=1))
            ax.text(x, y, f'{round(v * 100)}', ha='center', va='center', fontsize=8.5, color='white' if v > 0.5 else TEXT, zorder=3)
        else:   # 兩個格子移到同一格：上下各半，標是哪個格子移來的
            for h, m in enumerate(ms[:2]):
                v = m['succ']; y0 = y - .46 + h * .46
                ax.add_patch(Rectangle((x - .46, y0), .92, .44, color=cmap(0.15 + 0.8 * v), zorder=1))
                ax.text(x, y0 + .22, f'{m["cell"][1]}{round(v * 100)}', ha='center', va='center', fontsize=6.5, color='white' if v > 0.5 else TEXT, zorder=3)
    for k, (x, y) in enumerate(d['pats']):
        col = '#d64545' if k < 2 else '#2b5fb5'
        ax.add_patch(Rectangle((x - .46, y - .46), .92, .92, facecolor='white', edgecolor=col, lw=2, zorder=2))
        ax.text(x, y, NAME[k], ha='center', va='center', fontsize=8, color=col, zorder=3)
    for i, (x, y) in enumerate(d['starts']):
        ax.text(x, y, f'{i+1}P', ha='center', va='center', fontsize=9, color=MUTED, zorder=3,
                bbox=dict(boxstyle='circle,pad=0.25', fc='white', ec='#999999', lw=.8))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(f'開局 {s}（答案 {d["ans"]}，原本 {pc(d["original"]["succ"])}）', loc='left', fontsize=11.5, color=TEXT)
fig.suptitle('只把一個格子移一步：成功率可以從 0% 跳到 90% 以上，相鄰方向結果也可能相反', x=0.01, y=1.0, ha='left', fontsize=13, color=TEXT)
note(fig, '框起來的是原本的四個格子；旁邊有色的格子 = 把那個格子移到這裡後的成功率（%，答案不變，重玩 200 次）。顏色越深越容易贏。\n'
          '分成上下兩半的格子 = 兩個格子都能移到這裡，字首標是哪一個（圓／方）移過來。圓圈 = 兩人的起點。', y=0.06)
save(fig, '3_只動一格')
tables.append('\n## 3. 只動一格（答案不變）\n\n| 開局 | 原本 | 移動 | 移到 | 成功 | 站錯 | 時間到 |\n|---|---|---|---|---|---|---|\n' +
              '\n'.join(f'| {s} | {pc(SH[s]["original"]["succ"])} | {m["cell"]}往{m["dir"]} | ({m["dest"][0]},{m["dest"][1]}) | {pc(m["succ"])} | {pc(m["wrong"])} | {pc(m["to"])} |'
                        for s in SEEDS for m in SH[s]['moves']) + '\n')

# ---------- 4. 救回的地圖換答案 ----------
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), gridspec_kw={'width_ratios': [5, 5, 9]}, sharex=True)
fig.subplots_adjust(wspace=0.42)
tab4 = []
for ax, s in zip(axes, SEEDS):
    D = J(f'data/shift_ans_{s}.json')
    labels = [m['label'] for m in D['maps']]
    y = list(range(len(labels)))[::-1]
    for yi, m in zip(y, D['maps']):
        a, b = m['truePair'], m['otherPair']
        ax.plot([a, b], [yi + .12, yi - .12], color='#d0d0d0', lw=2, zorder=1)
        ax.scatter([a], [yi + .12], s=70, color=S1, zorder=4, edgecolor='white', linewidth=1.5)
        ax.scatter([b], [yi - .12], s=70, color=S2, zorder=3, edgecolor='white', linewidth=1.5)
        tab4.append((s, m['label'], a, b))
    ax.set_yticks(y); ax.set_yticklabels([l.replace('(', '\n(') if l != '原地圖' else '原地圖\n（必敗）' for l in labels], fontsize=9)
    ax.get_yticklabels()[0].set_fontweight('bold')
    ax.set_xlim(-0.03, 1.03); ax.set_xticks([0, .5, 1]); ax.set_xticklabels(['0', '50%', '100%'])
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
    ax.set_title(f'開局 {s}', loc='left', fontsize=11.5, color=TEXT)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker='o', ls='', color=S1, ms=8, label='原答案那一對的成功率'),
                    Line2D([], [], marker='o', ls='', color=S2, ms=8, label='換成另一對答案的成功率')],
           loc='upper left', bbox_to_anchor=(0.01, 1.03), ncol=2, frameon=False, fontsize=10)
fig.suptitle('救回的地圖：換成另一對答案也會贏（17 張裡 16 張），所以是真的恢復協調', x=0.01, y=1.1, ha='left', fontsize=13, color=TEXT)
note(fig, '只列「只動一格」後原答案成功 ≥ 60% 的地圖。每對答案 = 兩種答案各 200 次的平均。只有 1211 紅方往右 (4,9) 是換了一對、剛好選對。')
save(fig, '4_救回的地圖換答案')
tables.append('\n## 4. 救回的地圖換答案\n\n| 開局 | 地圖 | 原答案那一對 | 另一對 |\n|---|---|---|---|\n' +
              '\n'.join(f'| {s} | {l} | {pc(a)} | {pc(b)} |' for s, l, a, b in tab4) + '\n')

# ---------- 5. 當機從第幾步開始 ----------
W = J('data/when_1651.json')
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
style = {'必敗原圖': (S2, '必敗原圖（0%）'), '藍方左': (S1, '藍方往左 (2,8)（88%）'), '紅圓下': (S3, '紅圓往下 (1,2)（78%）')}
T = 31
for ax, (i, lab) in zip(axes, ((0, '1P'), (1, '2P'))):
    ax.axvspan(0.5, 2.5, color='#fdeee6', zorder=0)
    ax.axvspan(10, 13, color='#f2f2f2', zorder=0)
    for pm in W['perMap']:
        c, l = style[pm['name']]
        v = pm['players'][i]['v'][:T]
        ax.plot(range(len(v)), v, color=c, lw=2, label=l)
    ax.axhline(0, color='#cccccc', lw=1)
    ax.set_xlim(0, T - 1); ax.set_xlabel('步數')
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title(f'{lab} 的預期得分', loc='left', fontsize=11.5, color=TEXT)
    ax.text(1.5, 0.74, '第 1–2 步', ha='center', fontsize=9, color='#c0551f')
    ax.text(11.5, -0.22, '第一次看到對方', ha='center', fontsize=8.5, color=MUTED, va='bottom')
axes[0].set_ylabel('平均預期得分'); axes[0].set_ylim(-0.25, 0.8)
axes[1].legend(loc='lower right', frameon=False, fontsize=9.5)
fig.suptitle('開局 1651：必敗地圖的信心在第 1–2 步就崩掉，比兩人看到彼此早得多', x=0.01, y=1.03, ha='left', fontsize=13, color=TEXT)
note(fig, '答案都是藍方，三張地圖用同一串亂數，各重玩 200 次。橘色底 = 當機的時間點；灰色底 = 兩人第一次看到對方（中位數第 10–13 步）。', -0.1)
save(fig, '5a_當機時間點')
EV = J('data/early_value_1651.json')
tables.append('\n## 5. 開局 1651：當機從第幾步開始（前 6 步平均預期得分）\n\n| 地圖 | 答案 | 成功 | 1P 第 0–5 步 | 2P 第 0–5 步 |\n|---|---|---|---|---|\n' +
              '\n'.join(f'| {r["map"]} | {r["ans"]} | {pc(r["succ"])} | {" ".join(f"{x:.2f}" for x in r["v1P"])} | {" ".join(f"{x:.2f}" for x in r["v2P"])} |' for r in EV['rows']) + '\n')

# ---------- 5b. 換輸入 ----------
PR = {(r['group'], r['label']): r for r in J('data/perturb_1651.json')['rows']}
sel = [('原圖', '照原樣', '原圖，什麼都不改'),
       ('線索', '1P看到相反顏色', '1P 看到相反的顏色'),
       ('線索', '2P看到相反形狀', '2P 看到相反的形狀'),
       None,
       ('細分', '藍方左(2,8) 只第0步', '只在第 0 步看到假地圖'),
       ('細分', '藍方左(2,8) 只第0-2步', '只在第 0–2 步看到'),
       ('細分', '藍方左(2,8) 只1P第0-2步', '只有 1P 在第 0–2 步看到'),
       ('細分', '藍方左(2,8) 只2P第0-2步', '只有 2P 在第 0–2 步看到'),
       ('假移一格', '藍方左(2,8)', '整局都看到假地圖'),
       ('真移一格', '藍方左(2,8)', '對照：真的移那一格'),
       None,
       ('細分', '紅圓下(1,2) 只第0步', '只在第 0 步看到假地圖'),
       ('細分', '紅圓下(1,2) 只第0-2步', '只在第 0–2 步看到'),
       ('細分', '紅圓下(1,2) 只1P第0-2步', '只有 1P 在第 0–2 步看到'),
       ('細分', '紅圓下(1,2) 只2P第0-2步', '只有 2P 在第 0–2 步看到'),
       ('假移一格', '紅圓下(1,2)', '整局都看到假地圖'),
       ('真移一格', '紅圓下(1,2)', '對照：真的移那一格')]
fig, ax = plt.subplots(figsize=(8.2, 6.4))
labels, rows, ys, y = [], [], [], 0
heads = []
for it in sel:
    if it is None:
        y += 0.7; continue
    r = PR[(it[0], it[1])]
    labels.append(it[2]); rows.append((r['succ'], r['wrong'], r['to'])); ys.append(y); y += 1
for yi, (s, w, t) in zip(ys, rows):
    left = 0
    for v, c in ((s, SUCC), (w, WRONG), (t, TIME)):
        if v > 0:
            ax.barh(-yi, v, left=left, color=c, height=0.66, edgecolor='white', linewidth=1.5)
            if v >= 0.09:
                ax.text(left + v / 2, -yi, pc(v), ha='center', va='center', fontsize=8.5, color='white' if c != TIME else TEXT)
        left += v
ax.set_yticks([-v for v in ys]); ax.set_yticklabels(labels, fontsize=9.5); ax.tick_params(axis='y', length=0)
ax.set_ylim(-ys[-1] - 0.6, 0.6)
ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(['0', '25%', '50%', '75%', '100%'])
ax.text(-0.02, -(ys[3] - 0.85), '假裝「藍方往左 (2,8)」：', transform=ax.get_yaxis_transform(), ha='right', fontsize=10, color=TEXT, fontweight='bold')
ax.text(-0.02, -(ys[9] - 0.85), '假裝「紅圓往下 (1,2)」：', transform=ax.get_yaxis_transform(), ha='right', fontsize=10, color=TEXT, fontweight='bold')
legend3(fig, 1.0)
fig.suptitle('開局 1651：只改 AI 第一眼看到的地圖就能救回；換線索救不回來', x=0.01, y=1.05, ha='left', fontsize=13, color=TEXT)
note(fig, '答案藍方。「假地圖」= 只改 AI 看到的格子位置，真正的格子、答案、輸贏都照原圖。\n「整局都看到假地圖」大多時間到：AI 會走去不存在的格子，代表它照看到的地圖找路。')
save(fig, '5b_換輸入')
tables.append('\n## 5b. 開局 1651：只改 AI 看到的輸入（答案藍方）\n\n| 條件 | 成功 | 站錯 | 時間到 | 1P 預期得分 第0/1/2/5步 | 2P 預期得分 第0/1/2/5步 |\n|---|---|---|---|---|---|\n' +
              '\n'.join(f'| {r["group"]}：{r["label"]} | {pc(r["succ"])} | {pc(r["wrong"])} | {pc(r["to"])} | {" ".join(f"{x:.2f}" for x in r["v1P"])} | {" ".join(f"{x:.2f}" for x in r["v2P"])} |'
                        for r in J('data/perturb_1651.json')['rows']) + '\n')

open('figures/tables.md', 'w', encoding='utf8').write(''.join(tables))
print('done', sorted(os.listdir('figures')))
