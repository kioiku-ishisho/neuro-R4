"""Other Half 遊戲模擬器 + AI 個體網路（numpy，2000 局同時跑）。

規則照 materials/project-b/other-half.html 的 SIM-BEGIN..SIM-END（step 函式）逐行翻譯；
輸入（619 維）照 appendix/data.md；網路是 FC128(ReLU) -> GRU128（PyTorch 慣例）-> logits(5) + value。

數值精度：紀錄裡的 h/logits 是在 GPU 上用 TF32 矩陣乘法算的（乘法的兩個輸入先捨入到
10 位尾數），value 頭則是一般 fp32。這裡預設模擬同樣的捨入（tf32=True），驗證時與紀錄的差距最小；見 verify_sim.py。
"""
import json
import base64
import numpy as np

N, VIEW, MAXSTEP = 10, 3, 50
DXY = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])  # 0 停、1 上(y-1)、2 下(y+1)、3 左(x-1)、4 右(x+1)
DATA = '/mnt/nas2/hsulab/Meng-Xuan/rotation-115-1/project-b-data'
MODELS = '/opt/rotation/neuro-rotation/deliverable/2-viewer/models/six'


# ---------------------------------------------------------------- 網路
def _tf32(a):
    """把 float32 陣列捨入成 TF32（10 位尾數，四捨五入），模擬 GPU 的 TF32 矩陣乘法輸入。"""
    a = np.ascontiguousarray(a, dtype=np.float32).copy()
    u = a.view(np.uint32)
    u[:] = ((u.astype(np.uint64) + 0x1000) & 0xFFFFE000).astype(np.uint32)
    return a


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class Net:
    def __init__(self, path=f'{MODELS}/m1.json', tf32=True):
        m = json.load(open(path))
        assert m['obs_dim'] == 619 and m['hidden'] == 128 and m['use_coords']
        W = {k: np.frombuffer(base64.b64decode(v['b64']), dtype='<f4').reshape(v['shape'])
             for k, v in m['weights'].items()}
        self.tf32 = tf32
        self.W = W
        # 矩陣先捨入一次；偏差（bias）不經過矩陣乘法，不捨入
        self.M = {k: (_tf32(v) if tf32 else v).astype(np.float64) for k, v in W.items() if k.endswith('_w')}
        self.B = {k: v.astype(np.float64) for k, v in W.items() if k.endswith('_b')}

    def _mm(self, x, k):
        x = _tf32(x) if self.tf32 else np.asarray(x, np.float32)
        return (x.astype(np.float64) @ self.M[k]).astype(np.float32)

    def step(self, x, h):
        """x: (n, 619)，h: (n, 128) 上一步的 GRU 活動 -> (新 h, logits (n,5), value (n,))"""
        B = self.B
        a = np.maximum(self._mm(x, 'fc_w') + B['fc_b'], 0).astype(np.float32)
        r = _sig(self._mm(a, 'ir_w') + B['ir_b'] + self._mm(h, 'hr_w'))
        z = _sig(self._mm(a, 'iz_w') + B['iz_b'] + self._mm(h, 'hz_w'))
        n = np.tanh(self._mm(a, 'in_w') + B['in_b'] + r * (self._mm(h, 'hn_w') + B['hn_b']))
        hn = ((1 - z) * n + z * h).astype(np.float32)
        logits = (self._mm(hn, 'pi_w') + B['pi_b']).astype(np.float32)
        # value 頭在紀錄裡是一般 fp32 算的（不經 TF32；從紀錄的 h 反推確認，誤差 ~2e-8）
        value = (hn.astype(np.float64) @ self.W['v_w'].astype(np.float64) + B['v_b']).astype(np.float32)[:, 0]
        return hn, logits, value


# ---------------------------------------------------------------- 輸入
def cell(q):
    """(..., 2) 的 (x, y) -> 格子編號 y*10 + x（由 h 第 0 步反推確認）"""
    return q[..., 1] * N + q[..., 0]


def observe(pos, locked, t, pats, ans):
    """pos (E,2,2)、locked (E,2)、pats (E,4,2)、ans (E,2) -> (E, 2, 619) float32，兩個玩家的輸入。"""
    E = pos.shape[0]
    o = np.zeros((E, 2, 619), np.float32)
    e = np.arange(E)
    vis = np.abs(pos[:, 0] - pos[:, 1]).max(-1) <= VIEW            # (E,) 兩人看得到彼此
    for p in range(2):
        me, ot = pos[:, p], pos[:, 1 - p]
        o[e, p, cell(me)] = 1                                       # 0–99 自己
        o[e[vis], p, 100 + cell(ot[vis])] = 1                       # 100–199 對方（7×7 內才有）
        for k in range(4):
            o[e, p, 200 + 100 * k + cell(pats[:, k])] = 1           # 200–599 四個圖案格
        if t == 0:
            o[e, p, 600 + 2 * p + ans[:, p]] = 1                    # 600–601 1P 顏色；602–603 2P 形狀
        o[:, p, 604] = (MAXSTEP - t) / MAXSTEP                       # 剩餘步數比例
        o[:, p, 605] = locked[:, p]                                  # 自己已站定
        o[:, p, 606:608] = me / 9                                    # 自己 x, y
        o[:, p, 608:610] = np.where(vis[:, None], ot / 9, 0)         # 對方 x, y（看不到為 0）
        o[:, p, 610] = vis
        o[:, p, 611:619] = pats.reshape(E, 8) / 9                    # 四格 x, y
    return o, vis


# ---------------------------------------------------------------- 遊戲
def move(pos, locked, act):
    """照 html 的 step()：同時移動、撞牆、碰撞。回傳 (eff 動作, 想去的格子 tgt, 最後位置 fin)。"""
    eff = np.where(locked, 0, act)
    cur = pos
    tgt = cur + DXY[eff]
    wall = ((tgt < 0) | (tgt >= N)).any(-1)
    tgt = np.where(wall[..., None], cur, tgt)
    same = lambda a, b: (a == b).all(-1)
    both = same(tgt[:, 0], tgt[:, 1]) | (same(tgt[:, 0], cur[:, 1]) & same(tgt[:, 1], cur[:, 0]))
    fin = np.where(both[:, None, None], cur, tgt).copy()
    for i in range(2):                                   # 與 JS 同順序：先 1P 再 2P
        j = 1 - i
        blk = ~both & same(tgt[:, i], cur[:, j]) & same(fin[:, j], cur[:, j])
        fin[blk, i] = cur[blk, i]
    return eff, tgt, fin


def target_cells(pos):
    """每個動作「想去的格子」（撞牆＝原地）：(E,2,5,2)"""
    t = pos[:, :, None, :] + DXY[None, None]
    wall = ((t < 0) | (t >= N)).any(-1)
    return np.where(wall[..., None], pos[:, :, None, :], t)


def load_openings(path=f'{DATA}/play/ai1_ai1.npz'):
    d = np.load(path)
    return d['pats'], d['ans'], np.swapaxes(d['pos'][0], 0, 1)  # 起點 (E,2,2)


def run(net, pats, ans, start, mode='sample', acts=None, restrict=None, seed=0,
        keep=('pos', 'vis', 'locked', 'alive', 'act'), keep_net=False, h_override=None):
    """跑 E 局。

    mode='teacher'：用 acts (50,2,E) 的動作（紀錄重播）；mode='sample'：從 softmax(logits) 抽。
    restrict=None / 'A' / 'B'：見 design.md 與 run_experiments.py 說明。
    h_override (50,2,E,128)：若給，第 t 步改用紀錄的 h[t-1] 當上一步記憶（只用來量單步誤差）。
    回傳 dict：每步陣列 (50,2,E,...) 與每局結果、限制統計。
    """
    E = pats.shape[0]
    rng = np.random.default_rng(seed)
    pos = start.copy().astype(np.int64)
    locked = np.zeros((E, 2), bool)
    lock_pat = -np.ones((E, 2), np.int64)
    lock_step = np.full((E, 2), 99, np.int64)
    done = np.zeros(E, bool)
    outcome = np.zeros(E, np.int64)
    T = np.zeros(E, np.int64)
    h = np.zeros((E * 2, 128), np.float32)
    kstar = ans[:, 0] * 2 + ans[:, 1]

    rec = {k: np.zeros((MAXSTEP, 2, E) + ((2,) if k == 'pos' else ()), np.int64 if k in ('pos', 'act') else bool)
           for k in keep}
    if keep_net:
        rec['h'] = np.zeros((MAXSTEP, 2, E, 128), np.float32)
        rec['logits'] = np.zeros((MAXSTEP, 2, E, 5), np.float32)
        rec['value'] = np.zeros((MAXSTEP, 2, E), np.float32)

    # 限制／行為統計（每局、每玩家；只算「還沒結束、還沒站定」的步）
    st = {k: np.zeros((E, 2), np.int64) for k in (
        'A_active', 'A_blocked_stop', 'beside_stop',       # A：限制生效步數；同一亂數下本來會停的次數；實際在旁邊停的次數
        'B_trig', 'B_onset', 'B_fallback', 'B_would_stay',  # B：觸發步數；觸發開始次數；全禁止次數；本來會留在九宮格的次數
        'B_violate', 'max_c',                               # 計數≥3 還選擇留在九宮格內的次數（含五個全禁的步）；計數最大值
        'B_violate_restrictable',                           # 同上，但不含五個全禁的步（= B 真的會擋掉的選擇）
        'B_allforbid', 'B_allforbid_onpat',                 # 五個動作「想去的格子」全在觸發的九宮格內的步數；其中人站在觸發的圖案格本身
        'B_allforbid_lock')}                                # 在「五個全禁」的步站定（B 條件下 = 靠不限制的那一步站定）
    st['A_pstop_sum'] = np.zeros((E, 2))
    c = np.zeros((E, 2, 4), np.int64)        # 逗留計數（每玩家、每圖案）
    prev_blocked = np.zeros((E, 2), bool)    # 上一步選了移動卻留在原地（撞牆或被擋）
    prev_trig = np.zeros((E, 2), bool)

    for t in range(MAXSTEP):
        alive = ~done
        if alive.sum() == 0:
            break
        obs, vis = observe(pos, locked, t, pats, ans)
        for k, v in (('pos', pos), ('locked', locked), ('alive', np.repeat(alive[:, None], 2, 1)),
                     ('vis', np.repeat(vis[:, None], 2, 1))):
            if k in rec:
                rec[k][t] = np.swapaxes(v, 0, 1)
        hp = h if (h_override is None or t == 0) else np.swapaxes(h_override[t - 1], 0, 1).reshape(E * 2, 128)
        h, logits, value = net.step(obs.reshape(E * 2, 619), hp)
        logits = logits.reshape(E, 2, 5)
        if keep_net:
            rec['h'][t] = np.swapaxes(h.reshape(E, 2, 128), 0, 1)
            rec['logits'][t] = np.swapaxes(logits, 0, 1)
            rec['value'][t] = value.reshape(E, 2).T

        act_ok = alive[:, None] & ~locked                       # 動作會生效的玩家
        # --- 逗留計數（B 用；三個條件都算，方便比較）
        cd = np.abs(pos[:, :, None, :] - pats[:, None, :, :]).max(-1)   # (E,2,4) Chebyshev 距離
        inside = cd <= 1
        c = np.where(~inside, 0, np.where(prev_blocked[..., None], c, c + 1))
        c = np.where(act_ok[..., None], c, 0)
        st['max_c'] = np.maximum(st['max_c'], c.max(-1))
        trig_k = (c >= 3) & act_ok[..., None]                   # (E,2,4)
        tg = target_cells(pos)                                  # (E,2,5,2)
        tgd = np.abs(tg[:, :, :, None, :] - pats[:, None, None, :, :]).max(-1)  # (E,2,5,4)
        forbidB = ((tgd <= 1) & trig_k[:, :, None, :]).any(-1)  # (E,2,5)
        allfB = forbidB.all(-1)                                 # 五個全禁（B 條件下這步不限制）
        st['B_allforbid'] += allfB
        st['B_allforbid_onpat'] += allfB & ((cd == 0) & trig_k).any(-1)
        # --- 旁邊（A 用）
        dmin = cd.min(-1)
        beside = (dmin == 1) & act_ok                           # 在某圖案格 8 鄰格內、本身不是圖案格
        forbidA = np.zeros((E, 2, 5), bool)
        forbidA[..., 0] = beside

        # --- 機率、限制、抽樣
        z = logits.astype(np.float64)
        p = np.exp(z - z.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        u = rng.random((E, 2))
        cum0 = np.cumsum(p, -1)
        a_free = np.minimum((u[..., None] > cum0).sum(-1), 4)  # 不限制時、同一亂數會抽到的動作
        forbid = np.zeros((E, 2, 5), bool)
        if restrict == 'A':
            forbid = forbidA
        elif restrict == 'B':
            allf = forbidB.all(-1)
            st['B_fallback'] += allf
            forbid = forbidB & ~allf[..., None]
        pr = np.where(forbid, 0, p)
        pr /= pr.sum(-1, keepdims=True)
        cum = np.cumsum(pr, -1)
        a_s = np.minimum((u[..., None] > cum).sum(-1), 4)
        a_s = np.where(forbid.all(-1), a_free, a_s)
        if mode == 'teacher':
            act = acts[t].T.astype(np.int64)
        else:
            act = a_s
        if 'act' in rec:
            rec['act'][t] = act.T

        # --- 統計
        st['beside_stop'] += beside & (act == 0)
        st['B_violate'] += act_ok & np.take_along_axis(forbidB, act[..., None], -1)[..., 0]
        st['B_violate_restrictable'] += act_ok & ~allfB & np.take_along_axis(forbidB, act[..., None], -1)[..., 0]
        if restrict == 'A':
            st['A_active'] += beside
            st['A_blocked_stop'] += beside & (a_free == 0)
            st['A_pstop_sum'] += np.where(beside, p[..., 0], 0)
        if restrict == 'B':
            trig = trig_k.any(-1) & ~forbidB.all(-1)
            st['B_trig'] += trig
            st['B_onset'] += trig & ~prev_trig
            st['B_would_stay'] += trig & np.take_along_axis(forbidB, a_free[..., None], -1)[..., 0]
            prev_trig = trig

        # --- 移動與結算（只更新還沒結束的局）
        eff, tgt, fin = move(pos, locked, act)
        onpat = np.full((E, 2), -1)
        for k in range(4):
            onpat = np.where((fin == pats[:, None, k]).all(-1), k, onpat)
        newlock = alive[:, None] & ~locked & (eff == 0) & (onpat >= 0)
        st['B_allforbid_lock'] += newlock & allfB
        prev_blocked = act_ok & (eff > 0) & (fin == pos).all(-1)
        pos = np.where(alive[:, None, None], fin, pos)
        lock_pat = np.where(newlock, onpat, lock_pat)
        lock_step = np.where(newlock, t + 1, lock_step)
        locked = locked | newlock
        both = alive & locked.all(1)
        succ = both & (lock_pat[:, 0] != lock_pat[:, 1]) & (
            ((lock_pat[:, 0] == kstar) & (lock_pat[:, 1] == 3 - kstar)) |
            ((lock_pat[:, 1] == kstar) & (lock_pat[:, 0] == 3 - kstar)))
        outcome = np.where(succ, 1, np.where(both & ~succ, 2, outcome))
        to = alive & ~both & (t + 1 >= MAXSTEP)
        outcome = np.where(to, 3, outcome)
        T = np.where(alive, t + 1, T)
        done = done | both | to

    out = dict(rec)
    out.update(outcome=outcome, T=T, lock_pat=lock_pat, lock_step=lock_step, stats=st)
    return out
