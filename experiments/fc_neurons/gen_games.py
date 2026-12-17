"""照 deliverable/2-viewer/index.html 的開局規則產生 E 局，AI 1×AI 1 用 sim.run 玩完，存下每步的 GRU 活動。
開局：四個圖案格不重複、答案均勻、1P 在空格、2P 在空格且與 1P 的 Chebyshev 距離 ≥ 4。
（原始紀錄 play/ai1_ai1.npz 不在這台機器上，所以亂數源跟紀錄不同。）
輸出：fc_neurons/data/games_ai1.npz（不進 git，太大；重跑即可）"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
import sim

E = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
rng = np.random.default_rng(2026)
xy = lambda c: np.array([c % 10, c // 10])
pats = np.zeros((E, 4, 2), np.int64); start = np.zeros((E, 2, 2), np.int64)
for e in range(E):
    pc = rng.choice(100, 4, replace=False)
    free = np.setdiff1d(np.arange(100), pc)
    a = rng.choice(free)
    okb = [q for q in free if q != a and np.abs(xy(q) - xy(a)).max() >= 4]
    b = rng.choice(okb)
    pats[e] = [xy(c) for c in pc]; start[e] = [xy(a), xy(b)]
ans = rng.integers(0, 2, (E, 2))
net = sim.Net(os.path.join(ROOT, 'deliverable/2-viewer/models/six/m1.json'))
o = sim.run(net, pats, ans, start, mode='sample', seed=1, keep_net=True,
            keep=('pos', 'vis', 'locked', 'alive', 'act'))
oc = o['outcome']
print('成功', (oc == 1).mean().round(3), '站錯', (oc == 2).mean().round(3), '時間到', (oc == 3).mean().round(3))
np.savez_compressed(os.path.join(HERE, 'data/games_ai1.npz'), pats=pats, ans=ans, start=start,
                    h=o['h'].astype(np.float16), pos=o['pos'], vis=o['vis'], locked=o['locked'],
                    alive=o['alive'], act=o['act'], outcome=oc, T=o['T'], lock_pat=o['lock_pat'])
