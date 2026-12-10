"""第 2 步：實驗 A（不准在旁邊停）、實驗 B（不准逗留）與沒限制的基準，AI 1 × AI 1，兩人都受限制。

開局（圖案位置、寶藏、起點）與 play/ai1_ai1.npz 相同，2000 局。動作從 softmax(logits) 抽樣；
被禁止的動作機率設 0、其餘照比例重新正規化。每個條件跑 6 個亂數種子（0 為主要結果，1–5 看變異）。
規則細節（見 design.md 與 sim.py）：
- A：目前格子在任一圖案格的 8 鄰格內、本身不是圖案格 -> 禁止「停」。
- B：每圖案 k 的計數 c_k；每步選動作前：不在 3×3(k) 內 -> 0；在內且上一步選了移動卻留在原地（撞牆／被擋）-> 不變；
  否則 +1（第一步進來算 1，「停」也算）。c_k ≥ 3 -> 禁止所有「想去的格子」在 3×3(k) 內的動作。五個都禁 -> 這步不限制並記錄。
主要指標：成功率 = 成功 /（成功 + 選錯），也就是「沒有時間到」的局（=兩人都站定的局，程式會檢查）。

數值精度：網路用 TF32 模擬（Net(tf32=True)），與 verify_sim.py 驗證時最接近紀錄的模式相同。
統計：成功率 95% CI 為精確二項（Clopper–Pearson），與 1/6 比用精確二項檢定；時間到比例的差用 Wald 95% CI
與合併變異的雙樣本 z 檢定（同一種子的基準與 A/B 共用同一串亂數，兩組並非完全獨立，檢定只當參考）。
A 的「被擋掉的停」：用同一個亂數、照沒限制的機率本來會抽到「停」的次數（另附期望值 A_pstop_sum：被拿掉的「停」機率總和）。
B 的「五個全禁」：人站在計數 ≥3 的圖案格本身時，五個動作想去的格子都在九宮格內 -> 依規格這步不限制。
這種步也能站定，所以另外記錄 B_allforbid_onpat（全禁時人在圖案格上）與 B_allforbid_lock（在全禁的步站定）。

輸出：results/run_experiments_runs.csv（每條件×種子一列）、results/run_experiments_summary.json、
figures/run_experiments.png
"""
import csv
import json
import numpy as np
from scipy import stats
from sim import Net, run, load_openings, DATA

SEEDS = [0, 1, 2, 3, 4, 5]
CONDS = ['baseline', 'A', 'B']
P0 = 1 / 6


def cp_ci(k, n):
    if n == 0:
        return (float('nan'), float('nan'))
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def two_prop(k1, n1, k2, n2):
    """比例差 p2 - p1，Wald 95% CI 與合併變異的雙尾 z 檢定"""
    p1, p2 = k1 / n1, k2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    pp = (k1 + k2) / (n1 + n2)
    se0 = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    zz = (p2 - p1) / se0 if se0 > 0 else 0.0
    return {'diff': p2 - p1, 'ci95': [p2 - p1 - 1.96 * se, p2 - p1 + 1.96 * se],
            'z': float(zz), 'p_two_sided': float(2 * stats.norm.sf(abs(zz)))}


def per_episode(x):
    """(E,2) 每玩家計數 -> 每局（兩人合計）平均、至少一次的局比例"""
    s = x.sum(1)
    return float(s.mean()), float((s > 0).mean())


def metrics(o):
    oc, lp = o['outcome'], o['lock_pat']
    E = len(oc)
    ns, nw, nt = int((oc == 1).sum()), int((oc == 2).sum()), int((oc == 3).sum())
    nn = ns + nw
    both = (lp >= 0).all(1)
    st = o['stats']
    m = {'n': E, 'n_success': ns, 'n_wrong': nw, 'n_timeout': nt,
         'success': ns / E, 'wrong': nw / E, 'timeout': nt / E, 'mean_steps': float(o['T'].mean()),
         'n_not_timeout': nn, 'frac_both_locked': float(both.mean()),
         'n_notimeout_ne_bothlocked': int((both != (oc != 3)).sum()),
         'n_lockstep50_not_timeout': int(((o['lock_step'] == 50).any(1) & (oc != 3)).sum()),
         'succ_among_nontimeout': ns / nn if nn else float('nan')}
    m['succ_among_nontimeout_ci95'] = cp_ci(ns, nn)
    m['binom_p_vs_1/6'] = float(stats.binomtest(ns, nn, P0).pvalue) if nn else float('nan')
    m['timeout_ci95'] = cp_ci(nt, E)
    # 行為／限制統計（每局兩人合計）
    for k in ('beside_stop', 'B_violate', 'B_violate_restrictable', 'A_active', 'A_blocked_stop', 'B_trig', 'B_onset',
              'B_fallback', 'B_would_stay', 'B_allforbid', 'B_allforbid_onpat', 'B_allforbid_lock'):
        m[f'{k}_per_ep'], m[f'{k}_frac_ep'] = per_episode(st[k])
    m['A_pstop_sum_per_ep'] = float(st['A_pstop_sum'].sum(1).mean())
    m['frac_ep_linger_ge4'] = float((st['max_c'].max(1) >= 4).mean())   # 某玩家某九宮格計數曾到 4（連續逗留 ≥4 步）
    m['B_fallback_total'] = int(st['B_fallback'].sum())
    m['n_locks'] = int((lp >= 0).sum())                                  # 站定的人次（每局最多 2）
    m['B_allforbid_lock_total'] = int(st['B_allforbid_lock'].sum())     # 其中在「五個全禁」的步站定的人次
    return m


def main():
    net = Net(tf32=True)
    pats, ans, start = load_openings()
    out = {'notes': __doc__, 'numerics': 'TF32 emulation (sim.Net(tf32=True))'}

    # 紀錄（play/ai1_ai1，重播）也算一次同樣的行為統計，與自己跑的基準對照
    d = np.load(f'{DATA}/play/ai1_ai1.npz')
    o = run(net, pats, ans, start, mode='teacher', acts=d['act'], keep=())
    out['recorded'] = metrics(o)
    print('recorded', {k: out['recorded'][k] for k in ('success', 'wrong', 'timeout', 'succ_among_nontimeout')})

    rows = []
    for seed in SEEDS:
        for cond in CONDS:
            o = run(net, pats, ans, start, mode='sample', restrict=None if cond == 'baseline' else cond,
                    seed=seed, keep=())
            m = metrics(o)
            m.update(condition=cond, seed=seed)
            rows.append(m)
            print(cond, seed, {k: round(m[k], 4) for k in ('success', 'wrong', 'timeout', 'succ_among_nontimeout', 'mean_steps')})
    # 時間到比例：A、B 與同一種子的基準比
    for m in rows:
        if m['condition'] != 'baseline':
            b = next(r for r in rows if r['condition'] == 'baseline' and r['seed'] == m['seed'])
            m['timeout_vs_baseline'] = two_prop(b['n_timeout'], b['n'], m['n_timeout'], m['n'])
            m['succ_among_nontimeout_vs_baseline'] = two_prop(b['n_success'], b['n_not_timeout'],
                                                              m['n_success'], m['n_not_timeout'])
    # 基準（自己跑）與紀錄 play/ai1_ai1 比對（不同亂數，只看是否在抽樣誤差內）
    rec = out['recorded']
    out['baseline_vs_recorded'] = {}
    for m in rows:
        if m['condition'] == 'baseline':
            out['baseline_vs_recorded'][m['seed']] = {
                k: two_prop(rec[f'n_{k}'], rec['n'], m[f'n_{k}'], m['n']) for k in ('success', 'wrong', 'timeout')}
    out['runs'] = rows

    # 跨種子摘要（6 個種子的平均、標準差、最小、最大）
    summ = {}
    for cond in CONDS:
        R = [r for r in rows if r['condition'] == cond]
        summ[cond] = {k: {'mean': float(np.mean([r[k] for r in R])), 'sd': float(np.std([r[k] for r in R], ddof=1)),
                          'min': float(np.min([r[k] for r in R])), 'max': float(np.max([r[k] for r in R]))}
                      for k in ('succ_among_nontimeout', 'success', 'wrong', 'timeout', 'mean_steps', 'frac_both_locked')}
        # 6 個種子合併（12000 局）的成功率
        ns, nn = sum(r['n_success'] for r in R), sum(r['n_not_timeout'] for r in R)
        summ[cond]['pooled_succ_among_nontimeout'] = {'k': ns, 'n': nn, 'rate': ns / nn, 'ci95': cp_ci(ns, nn),
                                                      'binom_p_vs_1/6': float(stats.binomtest(ns, nn, P0).pvalue)}
    out['across_seeds'] = summ
    json.dump(out, open('results/run_experiments_summary.json', 'w'), indent=1, ensure_ascii=False)

    flat = [k for k in rows[0] if not isinstance(rows[0][k], (list, tuple, dict))]
    with open('results/run_experiments_runs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['condition', 'seed'] + [k for k in flat if k not in ('condition', 'seed')] +
                   ['succ_ci_lo', 'succ_ci_hi', 'timeout_diff_vs_base', 'timeout_diff_ci_lo', 'timeout_diff_ci_hi', 'timeout_p_vs_base'])
        for r in rows:
            tv = r.get('timeout_vs_baseline')
            w.writerow([r['condition'], r['seed']] + [r[k] for k in flat if k not in ('condition', 'seed')] +
                       list(r['succ_among_nontimeout_ci95']) +
                       ([tv['diff'], *tv['ci95'], tv['p_two_sided']] if tv else ['', '', '', '']))
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    BLUE, GREY, INK = '#257de0', '#666666', '#191919'
    labels = {'baseline': 'Baseline\n(no restriction)', 'A': 'A: no stop\nbeside patterns', 'B': 'B: no lingering\n(≥4 steps in 3×3)'}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, ci_key, title, ylab in [
            (axs[0], 'succ_among_nontimeout', 'succ_among_nontimeout_ci95',
             'Success among non-timeout episodes', 'success / (success + wrong)'),
            (axs[1], 'timeout', 'timeout_ci95', 'Timeout rate (all 2000 episodes)', 'timeout / 2000')]:
        for i, cond in enumerate(CONDS):
            r0 = next(r for r in rows if r['condition'] == cond and r['seed'] == 0)
            v, (lo, hi) = r0[key], r0[ci_key]
            ax.bar(i, v, width=0.55, color=BLUE, edgecolor='white', linewidth=2, zorder=2)
            ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=5, lw=1.2, zorder=3)
            ax.text(i, hi + 0.015, f'{v:.3f}', ha='center', va='bottom', fontsize=9, color=INK)
            others = [r[key] for r in rows if r['condition'] == cond and r['seed'] != 0]
            ax.scatter(np.full(len(others), i + 0.38), others, s=14, color=GREY, zorder=3,
                       label='seeds 1–5' if i == 0 else None)
        ax.set_xticks(range(3), [labels[c] for c in CONDS], fontsize=9)
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_ylabel(ylab, color=GREY)
        ax.grid(axis='y', color='#e5e5e5', zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].axhline(P0, ls='--', color=INK, lw=1, zorder=4)
    axs[0].text(2.45, P0 + 0.01, 'chance 1/6', ha='right', va='bottom', fontsize=9, color=INK)
    axs[0].set_ylim(0, 1.05)
    axs[1].set_ylim(0, max(r['timeout_ci95'][1] for r in rows) * 1.25)
    axs[0].legend(loc='upper right', fontsize=8, frameon=False)
    fig.suptitle('AI 1 × AI 1, 2000 episodes (openings of play/ai1_ai1). Bars: seed 0 with exact binomial 95% CI; dots: seeds 1–5',
                 fontsize=9, color=GREY)
    fig.tight_layout()
    fig.savefig('../figures/run_experiments.png', dpi=150)


if __name__ == '__main__':
    main()
