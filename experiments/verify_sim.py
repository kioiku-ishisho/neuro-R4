"""第 1 步：驗證模擬器。用紀錄裡的動作重播 play/ai1_ai1.npz（teacher forcing），
檢查 (a) 位置、看得到、站定、結束、結果與紀錄完全一致；(b) 網路算出的 h、logits、value 與紀錄的差距。
結果寫到 results/verify_sim.json。"""
import json
import numpy as np
from sim import Net, run, DATA

d = np.load(f'{DATA}/play/ai1_ai1.npz')
pats, ans = d['pats'], d['ans']
R = {k: d[k] for k in ('act', 'pos', 'vis', 'locked', 'alive', 'lock_pat', 'lock_step', 'T', 'outcome')}
alive = R['alive']
res = {'n_episodes': int(pats.shape[0]), 'n_alive_player_steps': int(alive.sum())}

# ---- (a) 規則：重播
net = Net(tf32=True)
o = run(net, pats, ans, np.swapaxes(R['pos'][0], 0, 1), mode='teacher', acts=R['act'], keep_net=True)
a = {}
a['alive_mismatch_cells'] = int((o['alive'] != alive).sum())
for k in ('pos', 'vis', 'locked'):
    diff = o[k] != R[k]
    if diff.ndim == 4:
        diff = diff.any(-1)
    a[f'{k}_mismatch_alive_steps'] = int((diff & alive).sum())
for k in ('lock_pat', 'lock_step'):
    a[f'{k}_mismatch_entries'] = int((o[k] != R[k]).sum())
for k in ('T', 'outcome'):
    a[f'{k}_mismatch_episodes'] = int((o[k] != R[k]).sum())
a['episodes_with_any_mismatch'] = int(((o['alive'] != alive).any((0, 1)) |
                                        ((o['pos'] != R['pos']).any(-1) & alive).any((0, 1)) |
                                        ((o['vis'] != R['vis']) & alive).any((0, 1)) |
                                        ((o['locked'] != R['locked']) & alive).any((0, 1)) |
                                        (o['lock_pat'] != R['lock_pat']).any(1) |
                                        (o['lock_step'] != R['lock_step']).any(1) |
                                        (o['T'] != R['T']) | (o['outcome'] != R['outcome'])).sum())
res['rules'] = a
print('rules', a)

# ---- (b) 網路
h_rec = d['h']
NET = {k: d[k] for k in ('logits', 'value')}
NET['h'] = h_rec


def errs(o, tag):
    e = {}
    for k in ('h', 'logits', 'value'):
        x = np.abs(o[k].astype(np.float64) - NET[k])
        if x.ndim == 4:
            x = x.max(-1)
        x = x[alive]
        e[k] = {'max_abs_err': float(x.max()), 'p99': float(np.percentile(x, 99)), 'median': float(np.median(x))}
    # 機率差距與「最大動作」是否一致
    def sm(z):
        z = z - z.max(-1, keepdims=True); p = np.exp(z); return p / p.sum(-1, keepdims=True)
    pa, pb = sm(o['logits'].astype(np.float64)), sm(NET['logits'].astype(np.float64))
    e['prob_max_abs_err'] = float(np.abs(pa - pb).max(-1)[alive].max())
    e['argmax_mismatch_alive_steps'] = int(((o['logits'].argmax(-1) != NET['logits'].argmax(-1)) & alive).sum())
    # 誤差隨步數
    x = np.abs(o['logits'] - NET['logits']).max(-1)
    e['logits_max_err_by_step'] = [float(x[t][alive[t]].max()) if alive[t].any() else None for t in range(50)]
    print(tag, {k: v for k, v in e.items() if k != 'logits_max_err_by_step'})
    return e


res['net_tf32_recurrent'] = errs(o, 'tf32 recurrent')
o1 = run(net, pats, ans, np.swapaxes(R['pos'][0], 0, 1), mode='teacher', acts=R['act'], keep_net=True, h_override=h_rec)
res['net_tf32_onestep'] = errs(o1, 'tf32 one-step (上一步 h 用紀錄值)')
del o1
o2 = run(Net(tf32=False), pats, ans, np.swapaxes(R['pos'][0], 0, 1), mode='teacher', acts=R['act'], keep_net=True)
res['net_fp32_recurrent'] = errs(o2, 'fp32 recurrent')

# ---- 其他對照：behavior/ 檔和 summary.csv
b = np.load(f'{DATA}/behavior/ai1_ai1.npz')
res['behavior_file_identical'] = {k: bool(np.array_equal(b[k], d[k])) for k in b.files if k in d.files}
oc = R['outcome']
res['recorded_rates'] = {'success': float((oc == 1).mean()), 'wrong': float((oc == 2).mean()),
                         'timeout': float((oc == 3).mean()), 'mean_steps': float(R['T'].mean())}
# 「沒有時間到」是否就是「兩人都站定」（含最後一步才站定 lock_step=50 的局）
both_locked = (R['lock_pat'] >= 0).all(1)
not_to = oc != 3
res['recorded_notimeout_vs_bothlocked'] = {
    'n_not_timeout': int(not_to.sum()), 'n_both_locked': int(both_locked.sum()),
    'n_differ': int((both_locked != not_to).sum()),
    'n_lockstep50_any': int((R['lock_step'] == 50).any(1).sum()),
    'n_lockstep50_and_not_timeout': int(((R['lock_step'] == 50).any(1) & not_to).sum())}
print(res['behavior_file_identical'], res['recorded_rates'], res['recorded_notimeout_vs_bothlocked'])
json.dump(res, open('results/verify_sim.json', 'w'), indent=1)
