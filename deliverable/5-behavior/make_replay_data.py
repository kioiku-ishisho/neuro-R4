"""圖 3 動畫的資料：AI 1（m1）同一開局的原版與「只把 1P 的顏色換掉」兩版，每一步兩人的位置與是否已站定。
回合照事先定的規則選：原版成功、換掉 1P 的顏色後 2P 換到新的那一對、兩版兩人都站定；在這些回合裡，
「兩人第一次互相看到的步數」與「2P 站定的步數」離中位數最近的前三個（同分照回合編號）。
輸出 replay_data.js（window.REPLAY＝[...]），index.html 以 <script src> 讀入。用法：python3 make_replay_data.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "rl-train/runs/paired"
PAIR = lambda k: (k >> 1) ^ (k & 1)
N_PICK = 3


def main():
    n, f = (dict(np.load(RUNS / f"{c}_m1.npz")) for c in ("normal", "flipA"))
    live = lambda d: ~d["done"]
    vis = (n["vis"] & live(n)) | (f["vis"] & live(f))
    t0 = np.where(vis.any(0), vis.argmax(0), 99)
    both = (n["lock_pat"].min(1) >= 0) & (f["lock_pat"].min(1) >= 0) & (f["lock_pat"].sum(1) == 3)
    chg = PAIR(np.maximum(f["lock_pat"][:, 1], 0)) != PAIR(np.maximum(n["lock_pat"][:, 1], 0))
    ok = both & chg & (n["outcome"] == 1) & (t0 < 99)
    c = np.where(ok)[0]
    yl = np.minimum(f["lock_step"][:, 1], 99)
    score = np.abs(t0[c] - np.median(t0[c])) / t0[c].std() + np.abs(yl[c] - np.median(yl[c])) / yl[c].std()
    pick = c[np.argsort(score, kind="stable")][:N_PICK]
    out = []
    for e in pick:
        ver = []
        for d in (n, f):
            T = int(d["T"][e])
            L = min(T + 1, 50)
            ver.append(dict(pos=d["pos"][:L, e].tolist(), locked=d["locked"][:L, e].astype(int).tolist(),
                            lock_pat=d["lock_pat"][e].tolist(), T=T))
        Tm = min(ver[0]["T"], ver[1]["T"])
        same = (n["pos"][:Tm + 1, e, 1] == f["pos"][:Tm + 1, e, 1]).all(-1)
        td = int(np.argmin(same)) if not same.all() else Tm      # 2P 兩版第一個位置不同的步
        out.append(dict(round=int(e), pats=n["pats"][e].tolist(), ans=n["ans"][e].tolist(),
                        t0=int(t0[e]), td=td, versions=ver))
        print(e, "t0", int(t0[e]), "2P 開始不同", td, "T", ver[0]["T"], ver[1]["T"])
    (HERE / "replay_data.js").write_text("window.REPLAY=" + json.dumps(out, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()
