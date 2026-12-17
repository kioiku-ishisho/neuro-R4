"""找 AI 1 的 GRU 層（128 個「網路狀態」單元）裡特別的細胞。

資料：先跑 gen_games.py（4000 局 AI 1×AI 1，存每步 GRU 活動），再跑這支。
另外用檢視器的 tuning 檔（data/ss01_ss01.bin）看「誰已站定」。

效果大小一律用 Cohen's d（兩組平均差 / 合併標準差），先在每一步各自算、再按樣本數加權平均，
所以不會被「回合後段比較常發生」這種時間差異混進來。
「隊友停」＝隊友上一步選了停、雙方都沒站定、上一步和這一步都看得到隊友；
「隊友走」＝上一步選了移動而且真的換了格子。「旁邊」＝隊友在某圖案格周圍 8 格（Chebyshev 距離 1）。

輸出：figures/gru_cells.png、experiments/fc_neurons/results/gru_cells.json
"""
import json, os, sys, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from tuning import load, parts

d = np.load(os.path.join(HERE, 'data/games_ai1.npz'))
h = d['h'].astype(np.float32); alive, locked, pos, act, vis = d['alive'], d['locked'], d['pos'], d['act'], d['vis']
ans, pats = d['ans'], d['pats']
T, _, E, N = h.shape


def cohend(a, b):
    return (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2 + 1e-9)


def avg_d(p, sel, ts):
    """sel(t) -> (組1 mask, 組2 mask)；回傳每步 d 的加權平均 (128,)"""
    D, W = [], []
    for t in ts:
        a, b = sel(t)
        if a.sum() > 10 and b.sum() > 10:
            D.append(cohend(h[t, p, a], h[t, p, b])); W.append(a.sum())
    return np.average(D, 0, W), int(sum(W))


out = {'n_games': E, 'success': float((d['outcome'] == 1).mean())}

# ---------------------------------------------------------------- 1. 群體解碼
TS = list(range(0, 45, 2))
dec = np.zeros((2, 2, len(TS)))          # [座位, 自己/隊友, t]
for p in (0, 1):
    for i, t in enumerate(TS):
        m = alive[t, p] & ~locked[t, p]
        for j, q in enumerate((p, 1 - p)):
            dec[p, j, i] = cross_val_score(LogisticRegression(max_iter=1000), h[t, p, m], ans[m, q], cv=5).mean()
out['decode_t'] = TS
out['decode_own'] = dec[:, 0].round(3).tolist(); out['decode_partner'] = dec[:, 1].round(3).tolist()

# ---------------------------------------------------------------- 2. 自己的私有資訊（第 1–5 步）、隊友的私有資訊（第 15–30 步）
own, partner = {}, {}
for p in (0, 1):
    base = lambda t: alive[t, p] & ~locked[t, p]
    own[p], _ = avg_d(p, lambda t: (base(t) & (ans[:, p] == 1), base(t) & (ans[:, p] == 0)), range(1, 6))
    partner[p], _ = avg_d(p, lambda t: (base(t) & (ans[:, 1 - p] == 1), base(t) & (ans[:, 1 - p] == 0)), range(15, 31))
top = lambda x, k=6: [(int(n), round(float(x[n]), 2)) for n in np.argsort(-np.abs(x))[:k]]
out['own_info_top'] = {f'seat{p}': top(own[p]) for p in (0, 1)}
out['partner_info_top'] = {f'seat{p}': top(partner[p]) for p in (0, 1)}


# ---------------------------------------------------------------- 3. 隊友停
def masks(t, p):
    q = 1 - p
    m = alive[t, p] & ~locked[t, p] & ~locked[t, q] & vis[t, p] & vis[t - 1, p]
    moved = np.abs(pos[t, q] - pos[t - 1, q]).sum(-1) > 0
    cd = np.abs(pos[t, q][:, None, :] - pats).max(-1).min(-1)
    return dict(stop=m & (act[t - 1, q] == 0), move=m & (act[t - 1, q] != 0) & moved, beside=cd == 1, far=cd >= 2)


TT = range(2, 45)
stop = {}; bes = {}
for p in (0, 1):
    stop[p], n_stop = avg_d(p, lambda t: (masks(t, p)['stop'], masks(t, p)['move']), TT)
    for k in ('stop', 'move'):
        bes[p, k], _ = avg_d(p, lambda t: (masks(t, p)[k] & masks(t, p)['beside'], masks(t, p)[k] & masks(t, p)['far']), TT)
out['partner_stop_vs_move_top'] = {f'seat{p}': top(stop[p], 8) for p in (0, 1)}
SHOW = [123, 38, 65, 109]
out['beside_vs_far'] = {f'seat{p}_{k}': {u: round(float(bes[p, k][u]), 2) for u in SHOW} for p in (0, 1) for k in ('stop', 'move')}

# ---------------------------------------------------------------- 4. 站定（tuning 檔）
hd, _, val = load(os.path.join(HERE, 'data/ss01_ss01.bin'))
P = parts(hd, val)
lockm, locklo, lockhi = P['mean'][0, 1, :, 9:12], P['lo'][0, 1, :, 9:12], P['hi'][0, 1, :, 9:12]
LOCK = [23, 40, 48]
out['lock_cells_seat0'] = {u: lockm[u].round(2).tolist() for u in LOCK}

os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
json.dump(out, open(os.path.join(HERE, 'results/gru_cells.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))

# ---------------------------------------------------------------- 圖
for f in font_manager.findSystemFonts():
    if 'wqy-zenhei' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'WenQuanYi Zen Hei', 'font.size': 10, 'axes.edgecolor': '#888',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.unicode_minus': False})
C1, C2, MUTED, INK = '#257de0', '#f47230', '#bbb', '#222'
fig = plt.figure(figsize=(15, 7.4))
gs = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.3)


def grid(ax):
    ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)


ax = fig.add_subplot(gs[0, 0])
for j, (c, lab) in enumerate([(C1, '自己的私有資訊'), (C2, '隊友的私有資訊')]):
    ax.plot(TS, dec[:, j].mean(0), color=c, lw=2)
    ax.text([12, 16][j], [0.80, 0.53][j], lab, fontsize=8, color=c)
ax.axhline(0.5, color=MUTED, lw=1, ls='--'); ax.text(0.5, 0.505, '猜', fontsize=8, color='#888')
ax.set_xlim(0, 46); ax.set_ylim(0.45, 1); ax.set_xlabel('回合內第幾步'); ax.set_ylabel('解碼正確率（5 折交叉驗證）')
ax.set_title('A  用全部 128 個單元一起讀（兩個座位平均）', loc='left', fontsize=10); grid(ax)

ax = fig.add_subplot(gs[0, 1])
x = np.arange(6)
for p, c, lab, dx in [(0, C1, '1P（顏色）', -0.2), (1, C2, '2P（形狀）', 0.2)]:
    tp = np.argsort(-np.abs(own[p]))[:6]
    ax.bar(x + dx, np.abs(own[p][tp]), 0.38, color=c, label=lab)
    for i, n in enumerate(tp):
        ax.text(i + dx, abs(own[p][n]) + 0.02, f'#{n}', ha='center', fontsize=7, rotation=90, va='bottom')
ax.set_xticks([]); ax.set_ylim(0, 1.05); ax.set_ylabel('|d|')
ax.set_title('B  自己的私有資訊：單一單元（第 1–5 步）\n1P 主要靠 #8，2P 換成別的單元', loc='left', fontsize=10)
ax.legend(frameon=False, fontsize=8); grid(ax)
mx = max(np.abs(partner[p]).max() for p in (0, 1))
ax.text(5.5, 0.92, f'隊友的私有資訊：最大單元 |d| 只有 {mx:.2f}', ha='right', fontsize=8, color='#555')

ax = fig.add_subplot(gs[0, 2])
tp = np.argsort(-np.abs(stop[0] + stop[1]))[:8]
xx = np.arange(len(tp))
ax.bar(xx - 0.2, stop[0][tp], 0.38, color=C1, label='1P'); ax.bar(xx + 0.2, stop[1][tp], 0.38, color=C2, label='2P')
ax.axhline(0, color='#888', lw=1)
ax.set_xticks(xx, [f'#{n}' for n in tp], fontsize=8); ax.set_ylabel('d（隊友停 減 隊友走）')
ax.set_title('C  「隊友剛停了」細胞（不管停在哪）', loc='left', fontsize=10); ax.legend(frameon=False, fontsize=8); grid(ax)

ax = fig.add_subplot(gs[1, 0:2])
xx = np.arange(len(SHOW))
for k, c, lab, dx in [('stop', C1, '隊友停：旁邊 vs 遠處', -0.2), ('move', MUTED, '隊友走：旁邊 vs 遠處', 0.2)]:
    v = np.mean([bes[p, k][SHOW] for p in (0, 1)], 0)
    ax.bar(xx + dx, v, 0.38, color=c, label=lab)
ax.axhline(0, color='#888', lw=1)
ax.set_xticks(xx, [f'#{n}' for n in SHOW]); ax.set_ylabel('d（旁邊 減 遠處）')
ax.set_title('D  隊友在圖案格旁邊：#123 停或走都有反應（記的是位置）；只有 #38 對「旁邊＋停」較強，但小', loc='left', fontsize=10)
ax.legend(frameon=False, fontsize=8, loc='lower right'); grid(ax)

ax = fig.add_subplot(gs[1, 2])
xx = np.arange(3)
for i, (u, c) in enumerate(zip(LOCK, [C1, C2, '#00b894'])):
    ax.bar(xx + (i - 1) * 0.27, lockm[u], 0.25, color=c, label=f'#{u}')
    ax.errorbar(xx + (i - 1) * 0.27, lockm[u], yerr=[lockm[u] - locklo[u], lockhi[u] - lockm[u]], fmt='none', ecolor=INK, lw=1)
ax.axhline(0, color='#888', lw=1)
ax.set_xticks(xx, ['都還沒', '只有自己', '只有隊友']); ax.set_ylabel('平均活動（-1～1）')
ax.set_title('E  誰已站定：#23 都沒、#40 只有自己、#48 有人站定', loc='left', fontsize=10)
ax.set_ylim(-0.75, 1.3); ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper left'); grid(ax)

fig.suptitle(f'AI 1 的 GRU 層：特別的細胞（A–D：自己跑的 {E} 局 AI 1×AI 1，成功率 {out["success"]:.3f}；E：檢視器 tuning 檔，1P 座位，誤差線＝95% 區間）',
             x=0.01, ha='left', fontsize=12)
fig.text(0.01, 0.0, 'd＝Cohen\'s d，每一步各自算再加權平均。「隊友停」：隊友上一步選停、雙方都沒站定、兩步都看得到隊友。'
         '「旁邊」：圖案格周圍 8 格。D 是兩個座位平均。', fontsize=8, color='#888')
fig.savefig(os.path.join(ROOT, 'figures/gru_cells.png'), dpi=150, bbox_inches='tight')
