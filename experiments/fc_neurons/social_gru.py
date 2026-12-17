"""AI 1 的 GRU 層裡，哪些細胞是「社交」的？

做法：同樣的 4000 局（gen_games.py 產生）、同樣的動作，用 sim.run 的 teacher 模式重播兩次：
  原版：輸入照常；
  看不到隊友版：整局把輸入裡跟隊友有關的欄位清零（100–199 隊友位置、608–609 隊友 x,y、610 看得到隊友）。
兩人走的路完全一樣，只差「網路有沒有看到隊友」，所以 Δ＝原版 GRU − 看不到隊友版 GRU 就是隊友造成的改變。
（重播原版可重現 gen_games.py 存的 GRU，誤差 < 3e-4，只是 float16 存檔的誤差。）

每一步依「隊友現在看不看得到」分三種：
  還沒看過隊友（Δ 必然是 0，當檢查）；現在看得到；現在看不到、但之前看過（＝記憶）。
社交程度＝平均 |Δ| ÷ 這個細胞在原版裡的標準差（不同細胞可以比）。

輸出：figures/gru_social.png、experiments/fc_neurons/results/gru_social.json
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
net = sim.Net(os.path.join(ROOT, 'deliverable/2-viewer/models/six/m1.json'))
args = (net, d['pats'], d['ans'], d['start'])
kw = dict(mode='teacher', acts=d['act'], keep_net=True)

full = sim.run(*args, **kw)
_obs = sim.observe


def blind(pos, locked, t, pats, ans):
    o, vis = _obs(pos, locked, t, pats, ans)
    o[:, :, 100:200] = 0; o[:, :, 608:611] = 0
    return o, vis


sim.observe = blind
noP = sim.run(*args, **kw)
sim.observe = _obs
assert (full['outcome'] == noP['outcome']).all()

H, H0 = full['h'], noP['h']                       # (50,2,E,128)
D = H - H0
alive, vis = full['alive'], full['vis']
seen = np.cumsum(vis, 0) > 0                         # 到這一步為止看過隊友
cat_vis = alive & vis
cat_mem = alive & ~vis & seen
cat_never = alive & ~seen
sd = H[alive].std(0)
absD = np.abs(D)
idx = lambda m: absD[m].mean(0) / sd
s_vis, s_mem = idx(cat_vis), idx(cat_mem)
s_all = idx(alive)
never_max = float(absD[cat_never].max())

# 隊友離開視野後幾步：|Δ| 怎麼衰減
since = np.zeros_like(vis, dtype=np.int64)
last = np.full(vis.shape[1:], -999)
for t in range(vis.shape[0]):
    last = np.where(vis[t], t, last); since[t] = t - last
LAGS = list(range(0, 16))
decay = np.array([absD[alive & seen & (since == k)].mean(0) / sd for k in LAGS])   # (lag,128)

order = np.argsort(-s_all)
top = lambda x, k=10: [(int(n), round(float(x[n]), 2)) for n in np.argsort(-x)[:k]]
known = {'站定': [23, 40, 48], '隊友剛停了': [65, 68, 109, 121, 115, 75, 38, 21], '圖案格旁': [123],
         '自己私有': [8, 3]}
out = dict(n_games=int(D.shape[2]), never_seen_max_absdelta=never_max,
           top_overall=top(s_all), top_visible=top(s_vis), top_memory=top(s_mem),
           n_overall_gt_0_5=int((s_all > 0.5).sum()), n_overall_gt_0_25=int((s_all > 0.25).sum()),
           median_overall=round(float(np.median(s_all)), 3),
           known_cells={k: {u: dict(all=round(float(s_all[u]), 2), vis=round(float(s_vis[u]), 2), mem=round(float(s_mem[u]), 2))
                            for u in v} for k, v in known.items()},
           memory_half_life_top5={int(n): next((k for k in LAGS if decay[k, n] < decay[0, n] / 2), None)
                                  for n in np.argsort(-s_mem)[:5]})
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
json.dump(out, open(os.path.join(HERE, 'results/gru_social.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))

# ---------------------------------------------------------------- 圖
for f in font_manager.findSystemFonts():
    if 'wqy-zenhei' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'WenQuanYi Zen Hei', 'font.size': 10, 'axes.edgecolor': '#888',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.unicode_minus': False})
C1, C2, C3, MUTED = '#257de0', '#f47230', '#00b894', '#bbb'
fig = plt.figure(figsize=(15, 7.2))
gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.3)


def grid(ax):
    ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)


ax = fig.add_subplot(gs[0, 0:2])
x = np.arange(128)
ax.bar(x, s_all[order], 0.8, color=[C1 if s_all[n] > 0.5 else MUTED for n in order])
ax.set_xlim(-1, 128); ax.set_xticks([]); ax.set_xlabel('128 個 GRU 細胞（由大到小）')
ax.set_ylabel('社交程度（平均 |Δ| ÷ 標準差）')
ax.set_title(f'A  整局看不到隊友時，每個細胞改變多少：{(s_all > 0.5).sum()} 個 > 0.5（藍），中位數 {np.median(s_all):.2f}',
             loc='left', fontsize=10)
ax.text(40, s_all[order[0]] * 0.9, '前 10 名：' + '、'.join(f'#{n}' for n in order[:10]), fontsize=9)
grid(ax)

ax = fig.add_subplot(gs[0, 2])
ax.scatter(s_vis, s_mem, s=14, color=MUTED, linewidths=0)
for n in np.argsort(-s_all)[:8]:
    ax.scatter(s_vis[n], s_mem[n], s=26, color=C1, edgecolors='white', linewidths=1)
    ax.annotate(f'#{n}', (s_vis[n], s_mem[n]), xytext=(3, 3), textcoords='offset points', fontsize=8)
lim = max(s_vis.max(), s_mem.max()) * 1.08
ax.plot([0, lim], [0, lim], color='#ddd', lw=1, zorder=0)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel('隊友現在看得到'); ax.set_ylabel('隊友已離開視野（記憶）')
ax.set_title('B  看得到時 vs 離開視野後', loc='left', fontsize=10)

ax = fig.add_subplot(gs[1, 0])
for n, c in zip(np.argsort(-s_mem)[:3], [C1, C2, C3]):
    ax.plot(LAGS, decay[:, n], color=c, lw=2)
    ax.text(LAGS[-1] + 0.3, decay[-1, n], f'#{n}', fontsize=8, va='center')
ax.plot(LAGS, np.median(decay, 1), color=MUTED, lw=2, ls='--')
ax.text(LAGS[-1] + 0.3, np.median(decay, 1)[-1], '中位數', fontsize=8, va='center', color='#888')
ax.set_xlim(0, 18); ax.set_xlabel('隊友離開視野後第幾步（0＝看得到）'); ax.set_ylabel('社交程度')
ax.set_title('C  記憶最強的 3 個：隊友離開後差異還在、甚至變大', loc='left', fontsize=10); grid(ax)

ax = fig.add_subplot(gs[1, 1:3])
names, vals, cols = [], [], []
for (k, us), c in zip(known.items(), [C1, C2, C3, '#6a4ce2']):
    for u in us:
        names.append(f'#{u}'); vals.append((s_vis[u], s_mem[u])); cols.append(c)
xx = np.arange(len(names)); vals = np.array(vals)
ax.bar(xx - 0.2, vals[:, 0], 0.38, color=cols)
ax.bar(xx + 0.2, vals[:, 1], 0.38, color=cols, alpha=0.45)
ax.set_xticks(xx, names, fontsize=8); ax.set_ylabel('社交程度')
ax.axhline(np.median(s_all), color='#888', lw=1, ls='--')
xs = 0
for (k, us), c in zip(known.items(), [C1, C2, C3, '#6a4ce2']):
    ax.text(xs + (len(us) - 1) / 2, ax.get_ylim()[1] * 0.97, k, ha='center', fontsize=8, color=c)
    xs += len(us)
ax.set_title('D  上一輪找到的細胞：深色＝看得到時、淺色＝離開視野後；虛線＝全部細胞的中位數', loc='left', fontsize=10); grid(ax)

fig.suptitle(f'AI 1 的 GRU 層：哪些細胞靠隊友（{D.shape[2]} 局，同樣動作重播；原版 vs 整局把隊友輸入清零；兩個座位合併）',
             x=0.01, ha='left', fontsize=12)
fig.text(0.01, 0.0, f'檢查：還沒看過隊友的步，兩版 GRU 最大差 {never_max:.1e}（應為 0）。'
         '「記憶」＝這一步看不到隊友、但這局之前看過。', fontsize=8, color='#888')
fig.savefig(os.path.join(ROOT, 'figures/gru_social.png'), dpi=150, bbox_inches='tight')
