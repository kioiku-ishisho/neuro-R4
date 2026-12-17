"""AI 1 的 FC 層裡，哪些神經元跟隊友有關（社交）？

做法：FC 層＝ReLU(權重·這一步的輸入＋偏差)，沒有記憶，所以「隊友的影響」可以直接量：
同一個畫面，把輸入裡所有跟隊友有關的欄位（100–199 隊友位置、608–609 隊友 x,y、610 看得到隊友）
保留 vs 清零，各跑一次 FC，差值 Δ 就是隊友造成的改變。

畫面是合成的（沒有原始對局紀錄）：20000 個隨機畫面，隊友一定在 7×7 視野內、
第 1–49 步隨機、四個圖案格隨機、都沒站定。所以這裡量的是「網路對隊友輸入的反應方式」，
不是實際對局中各種情況出現的頻率。

接著問三件事：
1. 每顆神經元平均被隊友改變多少（mean |Δ|）
2. Δ 是跟隊友的「絕對位置」有關，還是跟「隊友相對於我的位置」有關（各自能解釋多少 Δ 的變異，R²）
3. 扣掉絕對位置之後，隊友「站在圖案格上／圖案格旁邊」有沒有額外的改變（跟我們的假設有關）

輸出：figures/fc_social.png、experiments/fc_neurons/results/fc_social.json
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
import sim

net = sim.Net(os.path.join(ROOT, 'deliverable/2-viewer/models/six/m1.json'))
fc = lambda x: np.maximum(net._mm(x, 'fc_w') + net.B['fc_b'], 0)

rng = np.random.default_rng(1)
E = 20000
xy = lambda c: np.array([c % 10, c // 10])
pos = np.zeros((E, 2, 2), int); pats = np.zeros((E, 4, 2), int)
for e in range(E):
    pc = rng.choice(100, 4, replace=False)
    a = rng.integers(100)
    while True:
        d = rng.integers(-3, 4, 2); b = xy(a) + d
        if (d != 0).any() and (b >= 0).all() and (b < 10).all():
            break
    pos[e] = [xy(a), b]; pats[e] = [xy(c) for c in pc]
t = rng.integers(1, 50, E)
ans = rng.integers(0, 2, (E, 2))
O = np.zeros((E, 619), np.float32)
for tt in np.unique(t):
    i = t == tt
    o, vis = sim.observe(pos[i], np.zeros((i.sum(), 2), bool), tt, pats[i], ans[i])
    O[i] = o[:, 0]                                   # 1P 的輸入
assert O[:, 610].all()
O0 = O.copy(); O0[:, 100:200] = 0; O0[:, 608:611] = 0
A, A0 = fc(O), fc(O0)
D = A - A0                                           # 隊友造成的改變
eff = np.abs(D).mean(0)

ab = pos[:, 1, 1] * 10 + pos[:, 1, 0]               # 隊友絕對位置
dx, dy = pos[:, 1, 0] - pos[:, 0, 0], pos[:, 1, 1] - pos[:, 0, 1]
rel = (dy + 3) * 7 + (dx + 3)                         # 隊友相對位置


def group_mean(g, y, k):
    return np.bincount(g, y, k) / np.maximum(np.bincount(g, minlength=k), 1)


def r2(g, y, k):
    m = group_mean(g, y, k)
    return float(1 - ((y - m[g]) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


dist = np.abs(pats - pos[:, 1][:, None]).sum(-1)    # (E,4) 隊友到四個圖案格的距離
order = np.argsort(-eff)
rows = []
for n in order[:25]:
    y = D[:, n]
    res = y - group_mean(ab, y, 100)[ab]             # 扣掉絕對位置
    far = (dist > 1).all(1)
    near = {}
    for k in range(4):
        near[f'beside_{k}'] = float(res[dist[:, k] == 1].mean() - res[far].mean())
        near[f'on_{k}'] = float(res[dist[:, k] == 0].mean() - res[far].mean())
    rows.append(dict(neuron=int(n), mean_abs_delta=round(float(eff[n]), 3),
                     mean_delta=round(float(y.mean()), 3), frac_up=round(float((y > 0).mean()), 2),
                     r2_absolute=round(r2(ab, y, 100), 2), r2_relative=round(r2(rel, y, 49), 2),
                     max_abs_pattern_effect=round(max(abs(v) for v in near.values()), 3)))
out = dict(n_states=E, n_live=int((A.max(0) > 0).sum()),
           n_eff_gt_0_3=int((eff > 0.3).sum()), n_eff_gt_0_1=int((eff > 0.1).sum()), top=rows)
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
json.dump(out, open(os.path.join(HERE, 'results/fc_social.json'), 'w'), ensure_ascii=False, indent=1)
for r in rows:
    print(r)
print({k: v for k, v in out.items() if k != 'top'})

# ---------------------------------------------------------------- 圖
for f in font_manager.findSystemFonts():
    if 'wqy-zenhei' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'WenQuanYi Zen Hei', 'font.size': 10, 'axes.edgecolor': '#888',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.unicode_minus': False})
C1, MUTED = '#257de0', '#bbb'
fig = plt.figure(figsize=(15, 6.4))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=0.5, wspace=0.45)

ax = fig.add_subplot(gs[0, 0:3])
x = np.arange(128)
ax.bar(x, eff[order], width=0.8, color=[C1 if eff[n] > 0.3 else MUTED for n in order])
ax.text(11, eff[order[9]] + 0.03, '藍＝|Δ| > 0.3 的 10 顆（名字見 B）', fontsize=8, color='#555')
ax.set_xlim(-1, 128); ax.set_ylim(0, 0.95); ax.set_xticks([])
ax.set_xlabel('128 顆 FC 神經元（由大到小）'); ax.set_ylabel('隊友造成的平均改變 |Δ|')
ax.set_title('A  有隊友 vs 把隊友輸入清零：只有少數神經元被明顯改變', loc='left', fontsize=10)
ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)

ax = fig.add_subplot(gs[0, 3:5])
top = order[:12]
ra = [r2(ab, D[:, n], 100) for n in top]; rr = [r2(rel, D[:, n], 49) for n in top]
xx = np.arange(len(top))
ax.bar(xx - 0.2, ra, 0.38, color=C1, label='隊友的絕對位置')
ax.bar(xx + 0.2, rr, 0.38, color='#f47230', label='隊友相對於我的位置')
ax.set_xticks(xx, [f'#{n}' for n in top], fontsize=8); ax.set_ylim(0, 1.3); ax.set_yticks([0, .25, .5, .75, 1])
ax.set_ylabel('能解釋 Δ 變異的比例 R²'); ax.legend(frameon=False, fontsize=8, loc='upper left', ncol=2)
ax.set_title('B  編碼的是隊友「在地圖哪裡」，不是「在我哪邊」', loc='left', fontsize=10)
ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)

ax = fig.add_subplot(gs[0, 5])
pe = [r['max_abs_pattern_effect'] for r in rows[:12]]
ax.bar(xx, pe, 0.6, color=MUTED)
ax.bar(xx, [eff[n] for n in top], 0.6, color='none', edgecolor=C1, lw=1)
ax.set_xticks(xx, [f'#{n}' for n in top], fontsize=7, rotation=90)
ax.set_title('C  隊友在圖案格上/旁\n的額外改變（灰）vs |Δ|（框）', loc='left', fontsize=9)
ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)

show = [78, 0, 118, 17, 28, 49]
lim = max(np.abs(group_mean(ab, D[:, n], 100)).max() for n in show)
for i, n in enumerate(show):
    ax = fig.add_subplot(gs[1, i])
    m = group_mean(ab, D[:, n], 100).reshape(10, 10)
    im = ax.imshow(m, cmap='RdBu_r', vmin=-lim, vmax=lim, origin='upper')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(('D  ' if i == 0 else '') + f'#{n}：隊友在這格時的 Δ', loc='left', fontsize=9)
    if i == 5:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
fig.suptitle('AI 1 的 FC 層：跟隊友有關的神經元（20000 個合成畫面，隊友都在視野內；1P 座位）',
             x=0.01, ha='left', fontsize=12)
fig.text(0.01, 0.0, 'Δ＝有隊友輸入的 FC 活動 減去 把隊友輸入（位置、x,y、看得到）清零後的活動。D：紅＝隊友在那格時變大、藍＝變小；'
         '左上角＝格子 (x0, y0)。C：扣掉隊友絕對位置後，隊友站在某一種圖案格上或旁邊時 Δ 的額外改變（四種圖案取最大）。',
         fontsize=8, color='#888')
fig.savefig(os.path.join(ROOT, 'figures/fc_social.png'), dpi=150, bbox_inches='tight')
