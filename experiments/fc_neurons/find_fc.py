"""找 AI 1 的 FC 層裡特別的神經元。

兩個資料來源：
1. 檢視器的 tuning 檔 data/ss01_ss01.bin（AI 1×AI 1 玩 2000 局的平均活動），來源見 tuning.py。
2. AI 1 的權重本身（deliverable/2-viewer/models/six/m1.json）。FC 層＝ReLU(W·這一步的輸入＋b)，
   沒有記憶，所以每顆神經元「看什麼」可以直接從權重讀。
   私有資訊只在第 0 步出現在輸入裡，tuning 檔是全部步數的平均，看不出來，
   所以另外用 4000 個合成的第 0 步畫面直接跑 FC 層。

輸出：figures/fc_neurons.png、results/fc_neurons.json
"""
import base64, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'experiments'))
from tuning import load, parts
import sim

M1 = os.path.join(ROOT, 'deliverable/2-viewer/models/six/m1.json')

# ---------------------------------------------------------------- 權重
W = {k: np.frombuffer(base64.b64decode(v['b64']), '<f4').reshape(v['shape'])
     for k, v in json.load(open(M1))['weights'].items()}
fw, fb = W['fc_w'], W['fc_b']                      # (619,128)
w_time, w_lock = fw[604], fw[605]                  # 剩餘步數比例、自己已站定

# ---------------------------------------------------------------- tuning
h, counts, val = load(os.path.join(HERE, 'data/ss01_ss01.bin'))
P = parts(h, val)
FC = 0
mean, lo, hi = P['mean'][:, FC], P['lo'][:, FC], P['hi'][:, FC]   # [座位, 神經元, 12]
BAR = {'pact': [0, 1, 2, 3, 4], 'priv': [5, 6], 'pair': [7, 8], 'lock': [9, 10, 11]}


def bar_range(g):
    m = mean[..., BAR[g]]
    return np.nanmax(m, -1) - np.nanmin(m, -1)


def map_range(k):
    x = P[k][:, FC]
    return np.nanmax(x, (-1, -2)) - np.nanmin(x, (-1, -2))


tcurve = P['time'][:, FC, :, 0, :]                 # [座位, 神經元, 50]，全部回合
rng_time = np.nanmax(tcurve, -1) - np.nanmin(tcurve, -1)

# ---------------------------------------------------------------- 第 0 步：私有資訊
net = sim.Net(M1)
rng = np.random.default_rng(0)
E = 4000
pos = np.zeros((E, 2, 2), int); pats = np.zeros((E, 4, 2), int)
xy = lambda c: np.array([c % 10, c // 10])
for e in range(E):
    pc = rng.choice(100, 4, replace=False)
    while True:
        a, b = rng.choice(100, 2, replace=False)
        if np.abs(xy(a) - xy(b)).max() >= 4 and a not in pc and b not in pc:
            break
    pos[e] = [xy(a), xy(b)]; pats[e] = [xy(c) for c in pc]
ans = rng.integers(0, 2, (E, 2))
obs, vis = sim.observe(pos, np.zeros((E, 2), bool), 0, pats, ans)
hint_diff = np.zeros((2, 128))                      # 答案 1 減答案 0 的平均活動
for p in range(2):
    a = np.maximum(net._mm(obs[:, p], 'fc_w') + net.B['fc_b'], 0)
    hint_diff[p] = a[ans[:, p] == 1].mean(0) - a[ans[:, p] == 0].mean(0)

# ---------------------------------------------------------------- 整理
flat = [n for n in range(128) if np.nanmax(np.abs(val[:, FC, n])) < 1e-3]
TH = 0.2
hint0 = np.where((hint_diff[0] < -TH) & (hint_diff[1] < -TH))[0]   # 答案 0（紅／圓）時亮
hint1 = np.where((hint_diff[0] > TH) & (hint_diff[1] > TH))[0]     # 答案 1（藍／方）時亮
hint_any = np.where((np.abs(hint_diff) > TH).any(0))[0]


def top(x, k=6):
    return [int(n) for n in np.argsort(-x)[:k]]


out = {
    'flat': flat,
    'lock_top': top(bar_range('lock')[0]),
    'lock_67': {'seat0': mean[0, 67, 9:12].round(3).tolist(), 'w_lock': float(w_lock[67]), 'bias': float(fb[67])},
    'pact_67': mean[0, 67, 0:5].round(3).tolist(),
    'time_top': top(rng_time[0]),
    'time_w': {int(n): round(float(w_time[n]), 2) for n in top(rng_time[0])},
    'self_top': top(map_range('self')[0]),
    'partner_vis_top': top(map_range('pvis')[0]),
    'priv_tuning_maxdiff': round(float(np.nanmax(bar_range('priv'))), 3),
    'pair_tuning_maxdiff': round(float(np.nanmax(bar_range('pair'))), 3),
    'hint_t0_any': hint_any.tolist(),
    'hint_t0_ans0_both_seats': hint0.tolist(),
    'hint_t0_ans1_both_seats': hint1.tolist(),
    'hint_t0_threshold': TH,
    'partner_visible_at_t0': float(vis.mean()),
}
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
json.dump(out, open(os.path.join(HERE, 'results/fc_neurons.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))

# ---------------------------------------------------------------- 圖
for f in font_manager.findSystemFonts():
    if 'wqy-zenhei' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'WenQuanYi Zen Hei', 'font.size': 10, 'axes.edgecolor': '#888',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.unicode_minus': False})
INK, MUTED, C1, C2, C3 = '#222', '#888', '#257de0', '#f47230', '#00b894'

fig = plt.figure(figsize=(15, 6.6))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 0.9], hspace=0.35, wspace=0.45)


def bars(ax, n, idx, labels, title):
    m, l, u = mean[0, n, idx], lo[0, n, idx], hi[0, n, idx]
    x = np.arange(len(idx))
    ax.bar(x, m, width=0.6, color=C1)
    ax.errorbar(x, m, yerr=[m - l, u - m], fmt='none', ecolor=INK, lw=1.2, capsize=3)
    ax.set_xticks(x, labels); ax.set_title(title, loc='left', fontsize=10)
    ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)


ax = fig.add_subplot(gs[0, 0:2])
bars(ax, 67, BAR['lock'], ['都還沒', '只有自己', '只有隊友'], 'A  #67：只在「自己已站定」時亮')
ax.set_ylabel('平均活動')
ax = fig.add_subplot(gs[0, 2:3])
bars(ax, 67, BAR['pact'], ['停', '上', '下', '左', '右'], 'B  #67 對「隊友這一步」')
ax = fig.add_subplot(gs[0, 3:5])
t = np.arange(1, 51)
for n, c in [(28, C1), (94, C2), (67, C3)]:
    ax.plot(t, tcurve[0, n], color=c, lw=2)
    ax.text(50.8, tcurve[0, n, -1], f'#{n}', color=INK, va='center', fontsize=9)
ax.set_xlabel('回合內第幾步'); ax.set_title('C  時間：#28 隨時間遞減、#94 遞增', loc='left', fontsize=10)
ax.set_xlim(1, 54); ax.grid(axis='y', color='#eee')
ax = fig.add_subplot(gs[0, 5])
ax.axhline(0, color='#ccc', lw=1); ax.axvline(0, color='#ccc', lw=1)
ax.scatter(hint_diff[0], hint_diff[1], s=14, color=MUTED, linewidths=0)
sel = np.concatenate([hint0, hint1])
ax.scatter(hint_diff[0, sel], hint_diff[1, sel], s=22, color=C1, edgecolors='white', linewidths=1)
ax.set_xlabel('1P：藍 - 紅'); ax.set_ylabel('2P：方 - 圓')
ax.set_title('D  第 0 步私有資訊', loc='left', fontsize=10)

maps = [('self', 55), ('self', 45), ('self', 84), ('pvis', 78), ('pvis', 118), ('pvis', 0)]
for i, (k, n) in enumerate(maps):
    ax = fig.add_subplot(gs[1, i])
    im = ax.imshow(P[k][0, FC, n], cmap='Blues', origin='upper')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color('#ccc')
    lab = '自己在這格' if k == 'self' else '隊友在這格（看得到時）'
    ax.set_title(('E  ' if i == 0 else 'F  ' if i == 3 else '') + f'#{n}：{lab}', loc='left', fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
fig.suptitle('AI 1 的 FC 層：特別的神經元（AI 1×AI 1，2000 局，1P 座位；誤差線＝95% 區間）', x=0.01, ha='left', fontsize=12)
fig.text(0.01, 0.005, '資料：檢視器 tuning 檔 ss01_ss01.bin（A–C、E–F）；D 為 4000 個合成第 0 步畫面直接跑 FC 層，'
         '藍點＝兩個座位都超過 ±0.2 且同向。地圖左上角＝格子 (x0, y0)，往右 x 增加、往下 y 增加；空白＝樣本少於 30 步。', fontsize=8, color=MUTED)
os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
fig.savefig(os.path.join(ROOT, 'figures/fc_neurons.png'), dpi=150, bbox_inches='tight')
