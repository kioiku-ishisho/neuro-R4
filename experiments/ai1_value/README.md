# AI 1 的預期得分分析（2026-12-17）

AI 1 對 AI 1 的模擬，看網路的「預期得分」（估分頭輸出）跟距離、視野、地形、結果的關係，以及幾乎必敗的開局。
這些分析當時在對話裡做、圖只畫在對話中；這個資料夾保存腳本與結果，讓之後可以重跑或接著做。

## 怎麼跑

- 需要 Node.js（測試用 v24）。不需要 Python 或任何套件。
- **在這個資料夾裡執行**（腳本用相對路徑讀寫 `data/`）。
- 模型檔參數一律給 `../../deliverable/2-viewer/models/six/m1.json`（AI 1），下面用 `$M` 代表。

```
M=../../deliverable/2-viewer/models/six/m1.json
node dist2.js $M normal 2000 data/d2_normal.json
```

## 共同設定

- 遊戲與網路：`core.js` 是 `deliverable/2-viewer/index.html` 第 236–397 行（`<script>` 裡的 Other Half 環境＋網路 JS 版）原封不動的複本，跟網頁檢視器完全同一份程式。檢視器若改了規則，要重新複製。
- 開局：`reset(seed)`，seed = 1…2000，跟檢視器輸入同一局號會得到同一個開局。**不是** `experiments/` 其他實驗用的 `play/ai1_ai1.npz` 那 2000 個開局（那份資料在實驗室 NAS，這台電腦沒有）。
- 動作：從動作機率抽樣，亂數 `hashU(seed, t, 玩家)`；同一個 seed 每次跑結果完全一樣。
- 「距離」：Chebyshev 距離（橫直斜都算一步，跟視野 7×7 的定義一致）；地形特徵用曼哈頓距離（= 走過去最少步數）。
- 結果代碼：1 成功、2 站錯、3 時間到。圖案格編號：0 紅圓、1 紅方、2 藍圓、3 藍方（顏色 = k>>1，形狀 = k&1）。

## 腳本一覽（依當時做的順序）

| 腳本 | 做什麼 | 輸出 | 用法 |
|---|---|---|---|
| `lockvalue.js` | 每人站定那一步的預期得分，依結果分 | `data/rows.json` | `node lockvalue.js $M 2000 data/rows.json` |
| `view.js` | 三種「對方位置」輸入：原規則／全視野／完全不輸入，比成功率 | `data/view_results.json` | `node view.js $M 2000 data/view_results.json` |
| `dist.js` | 每人每步：距離、看不看得到、預期得分（舊版，`dist2.js` 取代） | `data/dist_rows.json` | `node dist.js $M 2000 data/dist_rows.json` |
| `dist2.js` | 同上，另記兩人各靠近哪個圖案格；可選全視野 | `data/d2_normal.json`、`data/d2_full.json` | `node dist2.js $M normal 2000 data/d2_normal.json`（`full` 換全視野） |
| `tvalue.js` | 預期得分隨步數的分布（依結果分組的每步百分位） | `data/t_value.json` | `node tvalue.js`（需先有 `d2_normal.json`） |
| `t0feat.js` | 第 0 步預期得分 + 每人的地形／起點特徵 | `data/t0feat.json` | `node t0feat.js $M 2000 data/t0feat.json`（需先有 `d2_normal.json`，取結果） |
| `t0ana.js` | 特徵與第 0 步預期得分的相關、迴歸、分箱 | `data/t0ana.json` | `node t0ana.js` |
| `t0feat2.js` | 補整個地形的配對距離特徵 | `data/t0feat2.json` | `node t0feat2.js $M` |
| `heat.js` | 固定地形、把自己放到每一格，算第 0 步預期得分熱圖；起點 vs 地形的變異分解 | `data/heat.json` | `node heat.js $M 1510,859,1464 200 data/heat.json` |
| `step3.js` | 地形特徵與起始預期得分預測成功（邏輯斯迴歸、AUC、分箱） | `data/step3.json` | `node step3.js` |
| `step4.js` | 依起始預期得分十等分挑 50 個開局，每個固定開局重玩 200 次 | `data/step4.json` | `node step4.js $M 5 200 data/step4.json`（約 4 分鐘） |
| `vdiff.js` | 每局每步兩人的預期得分（含已站定的人） | `data/vdiff.json` | `node vdiff.js $M 2000 data/vdiff.json` |
| `vdiff_sum.js` | 兩人預期得分差的每步摘要 | `data/vdiff_sum.json` | `node vdiff_sum.js` |
| `fail.js` | 必敗開局拆解：原開局重玩、換起點、換答案 | `data/fail.json` | `node fail.js $M 1651,1639,1211 200 data/fail.json` |
| `trace.js` | 必敗開局逐步追蹤：同地形同起點、不同答案，同一串亂數 | `data/trace1651.json` | `node trace.js $M 1651 藍方,紅方,藍圓,紅圓 200 data/trace1651.json` |
| `trace_ana.js` | 上面的整理：往各格走的機率、預期得分、兩種答案下位置相同的比例 | `data/trace_ana.json` | `node trace_ana.js` |
| `baseline.js` | 每個 AI 自己配自己，seed 1…2000 的一般成功率（必敗開局的對照） | `data/baseline_ai1.json`…`baseline_ai6.json` | `node baseline.js ../../deliverable/2-viewer/models/six/m2.json 2000 data/baseline_ai2.json` |
| `fail.js`（AI 2～6） | 同一個必敗開局拆解，換成 AI 2～6 自己配自己 | `data/fail_ai2.json`…`fail_ai6.json`（AI 1 是 `data/fail.json`） | `node fail.js ../../deliverable/2-viewer/models/six/m2.json 1651,1639,1211 200 data/fail_ai2.json` |
| `compare.js` | 同地圖換答案：三個必敗開局 × 4 種答案 × 200 次（同一串亂數），比較先靠近哪格、站在哪、何時看到對方、旁邊停／逗留、誰先站；以及只差 1P 或只差 2P 線索時兩人路徑相同的比例 | `data/compare.json` | `node compare.js $M 1651,1639,1211 200 data/compare.json`（約 20 秒） |

依賴順序：`dist2.js normal` → `tvalue.js`、`t0feat.js` → `t0ana.js`、`t0feat2.js` → `step3.js`、`step4.js`；`vdiff.js` → `vdiff_sum.js`；`trace.js` → `trace_ana.js`。其餘各自獨立。

`data/` 裡較大的原始檔（`d2_normal.json`、`d2_full.json`、`dist_rows.json`、`trace1651.json`、`vdiff.json`，各 1.5–5 MB）都可以用上表的指令重新產生，結果一樣。

## 主要結果（數字見各 json）

- **站定時的預期得分**：成功局中位數 0.72，站錯局中位數 −0.15、平均 −0.03（站錯局有一群站定時網路以為會成功）。
- **對方位置輸入**：原規則成功 80.0%、全視野 77.3%、完全不輸入 29.0%（時間到 58%）。
- **距離與預期得分**：關係很弱；後段（第 20 步後）隊友越遠預期得分越高（0.44 → 0.60）。全視野下仍有此趨勢（0.44 → 0.54），所以不是「看不看得到」造成的。兩人在正確配對附近 0.58、在錯誤配對附近 0.11。
- **起始預期得分（第 0 步）**：只由地形＋自己起點＋自己線索決定（第 0 步隊友一定在視野外）。主要跟「同色兩格」「同形兩格」的距離有關（r ≈ 0.4）；起點幾乎沒影響（同地形換起點標準差 0.03，換地形或線索 0.15）。
- **預測成敗**：起始預期得分最低的 1/5 開局成功 52%、最高的 1/5 成功 92%；AUC：只用地形特徵 0.65、只用起始預期得分 0.74。固定開局重玩：大部分開局成功 90% 以上，少數幾乎必敗。
- **兩人預期得分差**：站錯局從第 1 步起兩人就明顯分歧（中位數 0.066，成功局 0.037）。
- **必敗開局**（seed 1651、1639、1211）：換起點救不回來，換答案才有差——每個開局都有一組「死配對」。開局 1651 逐步看：不管答案，1P 都站藍圓、2P 都站紅方；2P 的動作機率幾乎不受 1P 線索影響（1P 自己的預期得分有反應），資訊沒有從 1P 傳到 2P。
- **AI 2～6 玩 AI 1 的必敗開局**（2026-12-17；6 個模型的 `level_params` 相同，同一 seed 是同一個開局）：一般成功率 AI 1–6 為 80／73／76／74／78／67%。原開局成功率（各 200 次）：
  1651：0／2／96／89／94／98%；1639：0／98／0／86／80／18%；1211：13／95／83／98／89／98%。
  這三局大多只對 AI 1 必敗，但 AI 2（1651）、AI 3（1639）、AI 6（1639，多為時間到）也各自卡住。換答案看「死配對」：1651 的 AI 1、AI 2 與 1639 的 AI 1、AI 3 都是紅圓＋藍方那組失敗；1211 的 AI 1 失敗在紅方＋藍圓，AI 2 卻失敗在另一組紅圓＋藍方——同一地形、不同 AI 可能栽在不同配對（推測與各 AI 學到的慣例有關，未驗證）。
  注意：這三局是挑 AI 1 最差的，其他 AI 在這裡較好有一部分是選擇造成的；公平比較要替每個 AI 各挑自己的必敗開局。只測了自己配自己。

- **同地圖換答案的移動模式**（`compare.js`）：1P 拿顏色線索、2P 拿形狀線索，所以同形狀的兩個答案只差 1P 的線索，同顏色的只差 2P 的線索。用「最後站在哪格」的分布差異（總變異距離，200 次重玩的雜訊約 5–8%）看線索有沒有被用上：
  - 1651：只換 1P 線索，1P 自己站的位置只變 7–31%，2P 變 12–38%；只換 2P 線索，2P 變 58–77%，1P 也跟著變 57–67%。不管答案，兩人都被拉到紅方＋藍圓（2P 從藍方旁出發，卻在紅方 3×3 待 11–13 步）。失敗不只是「1P 的資訊沒傳到 2P」，而是**1P 自己幾乎沒用上它的顏色線索**；資訊有從 2P 流向 1P。
  - 1639：換誰的線索，兩人站的位置都只變 3–20%，接近雜訊。兩人幾乎都站藍圓／紅方，**線索在這張地圖上幾乎被忽略**，地形決定一切；答案剛好是紅方或藍圓那對才會成功（約 60%）。
  - 1211：線索兩邊都有作用（變 48–64%），資訊雙向流動。失敗答案（紅方、藍圓，在地圖兩端 (3,9)、(3,0)）時間到 48–58%，在圖案格旁邊按停的次數是成功答案的 1.5–2.5 倍（1P 6.0–8.6 對 2.9–3.7 次／局）——比較像「知道要去哪但走不到、在旁邊徘徊」。
  - 看到對方：三局都 98–100% 會看到對方，1211、1639 第 3–5 步、1651 第 10–13 步；成功和失敗答案之間差不多。

## 注意

- 除了 `baseline.js` 與 `fail_ai*.json`（AI 2～6 各自配自己），全部是 AI 1 × AI 1 的模擬；全視野、不輸入對方位置都是 AI 1 訓練時沒見過的輸入。
- 同一局內相鄰步彼此相關，沒有算 p 值。
- 「往某格走的機率」（`trace_ana.js`）= 會讓自己離那格更近的動作機率總和；同一動作可能同時靠近好幾格，所以加起來會超過 1。
