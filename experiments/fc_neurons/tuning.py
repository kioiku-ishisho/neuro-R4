"""讀 Other Half AI 檢視器的 tuning 檔（OHT1 格式）。
來源：https://github.com/IsonaEi/oh-v-nvzf1j models/tuning/fig6/ss01_ss01.bin（ss01 = AI 1，權重逐一比對相同）。
格式照該檢視器 index.html 的 parseTuning。"""
import json, struct
import numpy as np

MAPS = ['time', 'self', 'partner_vis', 'partner_inv', 'bars']


def load(path):
    b = open(path, 'rb').read()
    assert b[:4] == b'OHT1'
    hl = struct.unpack('<I', b[4:8])[0]
    h = json.loads(b[8:8 + hl])
    nc, C, NN, Bn = h['count_cells'], h['cells'], h['neurons'], h['n_bars']
    off = 8 + hl
    cdt = np.uint32 if h.get('count_dtype') == 'uint32' else np.uint16
    counts = np.frombuffer(b, cdt, 2 * nc, off).reshape(2, nc).astype(float)
    off += 2 * nc * np.dtype(cdt).itemsize
    sc = np.frombuffer(b, np.float16, 2 * 2 * NN * 5 * 2, off).astype(float).reshape(2, 2, NN, 5, 2)
    off += sc.size * 2
    raw = np.frombuffer(b, np.uint8, 2 * 2 * NN * C, off).astype(float).reshape(2, 2, NN, C)
    q = np.arange(C)
    mapof = np.where(q < 400, q // 100, 4)
    cnt = np.where(q < 400, q, 400 + (q - 400) % Bn)
    lo = sc[..., 0][..., mapof]; hi = sc[..., 1][..., mapof]
    val = lo + raw / 255 * (hi - lo)              # [seat, layer, neuron, cell]
    bad = counts[:, cnt] < h['min_n']              # [seat, cell]
    val[np.broadcast_to(bad[:, None, None, :], val.shape)] = np.nan
    return h, counts, val


def parts(h, val):
    """拆成：time[...,2,50]（全部回合／只成功）、self/pv/pi[...,10,10]、bars 的 mean/lo/hi[...,12]"""
    Bn = h['n_bars']
    return dict(time=val[..., :100].reshape(*val.shape[:-1], 2, 50),
                self=val[..., 100:200].reshape(*val.shape[:-1], 10, 10),
                pvis=val[..., 200:300].reshape(*val.shape[:-1], 10, 10),
                pinv=val[..., 300:400].reshape(*val.shape[:-1], 10, 10),
                mean=val[..., 400:400 + Bn], lo=val[..., 400 + Bn:400 + 2 * Bn], hi=val[..., 400 + 2 * Bn:])
