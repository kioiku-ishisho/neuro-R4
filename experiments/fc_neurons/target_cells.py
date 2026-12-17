"""FC 和 GRU 裡，哪些細胞跟「圖案格（寶藏）在哪裡」有關？

四個圖案格的位置每一步都在輸入裡（整張地圖都看得到），所以「位置」本身不用記。
要記的是：哪兩格跟我的私有資訊相符（1P 拿到紅色＝紅圓、紅方那兩格；以下叫「候選格」）。
哪兩格是候選格每局隨機，所以若一個細胞只是在記「紅圓在哪」這種固定的東西，
用候選格位置和用非候選格位置去解釋它，平均應該一樣多；只有真的在記「我的候選格」的細胞，候選格會明顯比較多。
同樣，「正確的那一對」要兩人的私有資訊合起來才知道，拿它跟「另一對」比。

解釋力＝線性迴歸 R²，特徵＝兩格的 x, y、兩格相對於我的 dx, dy、兩格離我的距離（10 個）。
資料：gen_games.py 的 4000 局；FC 用同樣的局面重算。
輸出：figures/target_cells.png、experiments/fc_neurons/results/target_cells.json
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
import sim

d = np.load(os.path.join(HERE, 'data/games_ai1.npz'))
h = d['h'].astype(np.float32); pats = d['pats']; ans = d['ans']; alive = d['alive']; locked = d['locked']; pos = d['pos']
net = sim.Net(os.path.join(ROOT, 'deliverable/2-viewer/models/six/m1.json'))
E = len(pats); ar = np.arange(E)[:, None]
k = np.arange(4); COL, SHP = k // 2, k % 2          # 圖案編號 k＝顏色×2＋形狀（kstar＝ans0×2＋ans1）


def cand_non(p):
    a = COL if p == 0 else SHP
    return (np.array([np.where(a == v)[0] for v in ans[:, p]]), np.array([np.where(a != v)[0] for v in ans[:, p]]))


ks = ans[:, 0] * 2 + ans[:, 1]
PAIR = np.stack([ks, 3 - ks], 1); OTHER = np.stack([(ks + 2) % 4, 3 - (ks + 2) % 4], 1)


def feats(p, t, idx):
    P = pats[ar, idx].astype(float); rel = P - pos[t, p][:, None, :]
    return np.concatenate([P.reshape(E, 4), rel.reshape(E, 4), np.abs(rel).sum(-1)], 1)


def r2(X, Y):
    X = np.c_[X, np.ones(len(X))]; b, *_ = np.linalg.lstsq(X, Y, rcond=None); r = Y - X @ b
    return 1 - r.var(0) / np.maximum(Y.var(0), 1e-9)


def fc(p, t):
    o, _ = sim.observe(np.swapaxes(pos[t], 0, 1), np.swapaxes(locked[t], 0, 1), t, pats, ans)
    return np.maximum(net._mm(o[:, p], 'fc_w') + net.B['fc_b'], 0)


TS = [0, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40]
R = {}                                               # (layer, 比較, p) -> (len(TS),128,2)
for p in (0, 1):
    c, n = cand_non(p)
    for layer in ('FC', 'GRU'):
        for cmp_, (A, B) in (('cand', (c, n)), ('pair', (PAIR, OTHER))):
            arr = np.zeros((len(TS), 128, 2))
            for i, t in enumerate(TS):
                m = alive[t, p] & ~locked[t, p]
                Y = (fc(p, t) if layer == 'FC' else h[t, p])[m]
                arr[i, :, 0] = r2(feats(p, t, A)[m], Y); arr[i, :, 1] = r2(feats(p, t, B)[m], Y)
            R[layer, cmp_, p] = arr
avg = {key: (R[key + (0,)] + R[key + (1,)]) / 2 for key in [('FC', 'cand'), ('GRU', 'cand'), ('FC', 'pair'), ('GRU', 'pair')]}
i0 = TS.index(0); early = [TS.index(t) for t in (1, 2, 3, 5, 7, 10)]; late = [TS.index(t) for t in (15, 20, 25, 30, 35)]


def top(a, idx, k=6):
    diff = a[idx, :, 0].mean(0) - a[idx, :, 1].mean(0)
    return [(int(u), round(float(a[idx, u, 0].mean()), 2), round(float(a[idx, u, 1].mean()), 2)) for u in np.argsort(-diff)[:k]]


# #3、#27 在讀什麼（相關係數）
def corr_profile(unit, p, t, idx):
    m = alive[t, p] & ~locked[t, p]; P = pats[ar, idx].astype(float); me = pos[t, p].astype(float)
    f = {'兩格平均 x': P[:, :, 0].mean(1), '兩格平均 y': P[:, :, 1].mean(1),
         '兩格在我右邊多少（dx）': (P[:, :, 0] - me[:, None, 0]).mean(1), '兩格在我下方多少（dy）': (P[:, :, 1] - me[:, None, 1]).mean(1)}
    return {k_: round(float(np.corrcoef(v[m], h[t, p, m, unit])[0, 1]), 2) for k_, v in f.items()}


c0, n0 = cand_non(0)
out = dict(
    FC_cand_t0=top(avg['FC', 'cand'], [i0]), FC_cand_t1_10=top(avg['FC', 'cand'], early),
    GRU_cand_t0=top(avg['GRU', 'cand'], [i0]), GRU_cand_t1_10=top(avg['GRU', 'cand'], early),
    GRU_pair_t15_35=top(avg['GRU', 'pair'], late), GRU_pair_t1_10=top(avg['GRU', 'pair'], early),
    unit3_t1_1P={'候選格': corr_profile(3, 0, 1, c0), '非候選格': corr_profile(3, 0, 1, n0)},
    unit27_1P={f't{t}': {'正確的那一對': corr_profile(27, 0, t, PAIR), '另一對': corr_profile(27, 0, t, OTHER)} for t in (2, 20, 30)},
    note='每項 (細胞, R² 用 A 組格子, R² 用 B 組格子)，兩個座位平均')
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
json.dump(out, open(os.path.join(HERE, 'results/target_cells.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))

# ---------------------------------------------------------------- 圖
for f in font_manager.findSystemFonts():
    if 'wqy-zenhei' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'WenQuanYi Zen Hei', 'font.size': 10, 'axes.edgecolor': '#888',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.unicode_minus': False})
C1, MUTED = '#257de0', '#999'
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(wspace=0.3))

ax = axs[0]
a = avg['FC', 'cand']
us = [u for u, *_ in out['FC_cand_t0']]
xx = np.arange(len(us))
ax.bar(xx - 0.2, a[i0, us, 0], 0.38, color=C1, label='候選格位置')
ax.bar(xx + 0.2, a[i0, us, 1], 0.38, color=MUTED, label='非候選格位置')
ax.set_xticks(xx, [f'#{u}' for u in us]); ax.set_ylabel('能解釋活動的比例 R²')
ax.set_title('A  FC：只有第 0 步（看得到線索時）\n把線索和格子位置結合', loc='left', fontsize=10)
ax.set_ylim(0, 0.3); ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper left'); ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)

ax = axs[1]
a = avg['GRU', 'cand']
ax.plot(TS, a[:, 3, 0], color=C1, lw=2); ax.plot(TS, a[:, 3, 1], color=MUTED, lw=2)
ax.text(TS[-1] + 0.5, a[-1, 3, 0], '候選格', fontsize=8, va='center'); ax.text(TS[-1] + 0.5, a[-1, 3, 1], '非候選格', fontsize=8, va='center')
ax.set_xlim(0, 47); ax.set_xlabel('回合內第幾步'); ax.set_ylabel('R²')
ax.set_title('B  GRU #3：記得「我的候選格」在哪\n（候選格偏左時高）；前 10 步最清楚，之後差距變小', loc='left', fontsize=10)
ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)

ax = axs[2]
a = avg['GRU', 'pair']
ax.plot(TS, a[:, 27, 0], color=C1, lw=2); ax.plot(TS, a[:, 27, 1], color=MUTED, lw=2)
ax.text(TS[-1] + 0.5, a[-1, 27, 0], '正確的那一對', fontsize=8, va='center'); ax.text(TS[-1] + 0.5, a[-1, 27, 1], '另一對', fontsize=8, va='center')
ax.set_xlim(0, 50); ax.set_xlabel('回合內第幾步'); ax.set_ylabel('R²')
ax.set_title('C  GRU #27：正確的那一對在我右邊多少\n第 15 步後才出現（要兩人資訊合起來）', loc='left', fontsize=10)
ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)

fig.suptitle('AI 1：跟「圖案格在哪」有關的細胞（4000 局 AI 1×AI 1，兩個座位平均）', x=0.01, ha='left', y=1.06, fontsize=12)
fig.text(0.01, -0.08, '候選格＝跟自己私有資訊相符的兩格（例如 1P 拿到紅色＝紅圓、紅方）。R²＝用那兩格的位置（x, y、相對於我的 dx, dy、距離）線性解釋細胞活動的比例；'
         '每局哪兩格是候選格是隨機的，所以只記固定圖案的細胞兩條線會一樣高。', fontsize=8, color='#888')
fig.savefig(os.path.join(ROOT, 'figures/target_cells.png'), dpi=150, bbox_inches='tight')
