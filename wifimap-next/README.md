# WiFiMap Next：标准版与 Beta

本目录是**源码工程**。

- **公网 Beta**：https://trentlyu.github.io/rfmap-wifi-coverage/beta/
- **微信小程序源码下载**：https://trentlyu.github.io/rfmap-wifi-coverage/beta/downloads/wifimap-miniprogram.zip
- 离线使用：直接打开 [`../outputs/rfmap-next/app.html`](../outputs/rfmap-next/app.html)，无需服务器、后端或联网。

## 两个版本分开使用

| 版本 | 必需输入 | 模型 | 适用场景 |
|---|---|---|---|
| 标准版 | 户型图、实际宽深、AP 坐标；可选墙体/家具 | 仅由训练侧 172 点拟合的对数距离物理先验 + 几何遮挡 | 没有实测 RSSI，先估计覆盖；结果应先做现场抽查 |
| Beta | 复杂轮廓、AP、家具 + 至少 3 个 RSSI 点，建议分散 5–8 点 | 锚点内部留一法选距离指数 + 中位数截距 + 遮挡感知 IDW 残差 | 小样本校准、L 形户型、不同 AP 位置 |
| Beta 蒸馏实验 | 同 Beta，并显式打开开关 | 合成教师训练的线性残差修正 | 仅研究；本次真实/合成 MAE 均未优于默认 Beta，默认关闭 |

两个版本共用工程 JSON 和界面，但标准版推理不会读取 RSSI 锚点。模型公式分别由 `rfmap/next_model.py` 与 `model.js` 实现，并通过数值一致性检查。

## 操作步骤

1. 上传户型图，输入真实宽度、深度（米）。图片当前按户型外接框对齐。
2. 输入 AP 坐标，或选择“放置 AP”后在图上点击。
3. 拖画墙体；添加柜子、床、沙发、椅子、马桶等家具，再调整位置、尺寸、旋转和衰减。
4. Beta 可描绘多边形轮廓，也可先运行“识别墙体候选”，核对蓝色虚线后再采用。识别结果是候选，不是可靠的无监督图纸理解。
5. Beta 添加至少 3 个实测点，建议 5–8 个分散点。也可导入 `x,y,rssi` / `x_m,y_m,rssi_dbm` CSV。
6. 生成五档预测；可切换连续 RSSI、稀疏数字标注和风险提示，导出 PNG、CSV 或工程 JSON。

## 五档口径

| 档位 | RSSI / dBm |
|---|---|
| 1 · 很差 | < −80 |
| 2 · 较差 | −80 至 < −70 |
| 3 · 一般 | −70 至 < −60 |
| 4 · 好 | −60 至 < −50 |
| 5 · 非常好 | ≥ −50 |

RSSI 档位不等于网速。页面“风险提示”只是启发式相对指标，不是置信区间。

## 本次真实 70/30 结果

四批 247 点固定拆为 172 训练 / 75 测试：

- 标准版：MAE **3.493 dB**，RMSE **5.506 dB**。
- Beta 使用全部 70% 锚点：MAE **2.876 dB**，RMSE **4.755 dB**。
- Beta 仅 8 锚点、20 个种子：MAE **3.276 dB**，RMSE **5.054 dB**。
- 普通 IDW 仅 8 锚点：MAE **3.547 dB**，RMSE **5.854 dB**。

**75 个外测点全部是“非常好”**，所以准确率与多数类基线相同，不能据此宣称完整五档能力。完整分批数据、异常点敏感性和限制见 [`../outputs/rfmap-next/report.md`](../outputs/rfmap-next/report.md)。

## 从源码运行

可直接在目录内启动静态服务器：

```bash
cd wifimap-next
python -m http.server 8091
```

访问 `http://127.0.0.1:8091/`。也可以在项目根目录执行完整复现：

```bash
.venv/bin/python -m rfmap.next_distill --scenes 200
.venv/bin/python -m rfmap.next_evaluate
.venv/bin/python -m rfmap.next_selfcheck
.venv/bin/python -m rfmap.next_report
```

## 文件

- `index.html`、`styles.css`、`app.js`：编辑、图纸候选识别与导出界面。
- `model.js`：标准版 / Beta 浏览器推理。
- `standard_model.js`：由真实训练侧生成的标准模型，不由手写占位。
- `distilled_model.js`：合成蒸馏实验模型。
- `evaluation.js`：由真实固定 70/30 评估生成的网页指标。
- `sample_project.json` / `sample_project.js`：真实 L 形 room2 示例，8 个可见锚点，不作为外测结果。

公开参考和许可边界见 [`../docs/wifimap-next-references.md`](../docs/wifimap-next-references.md)。
