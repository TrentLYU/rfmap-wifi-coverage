# WiFiMap Static

纯浏览器版 RSSI 热力图：户型图 + AP + 少量实测点 → 整屋覆盖图。无需 Python 后端。

## 功能

- 上传户型图（PNG/JPG）；
- 上传 CSV（`x,y,rssi`，也识别 `x_m,y_m,rssi_dbm`）；
- 设置房间长/宽、AP 坐标、X 是否从右墙起算；
- **IDW** 插值（浏览器内计算）；
- **U-Net v2** 实验推理（ONNX Runtime Web，WASM）；
- 连续渐变热力图 + 五档图例刻度；
- 导出 PNG / CSV。

## 本地运行

不能直接双击 `index.html`（浏览器会阻止加载 ONNX/WASM）。在目录内起一个静态服务器：

```powershell
cd wifimap-static
python -m http.server 8088
```

打开：

```text
http://127.0.0.1:8088/
```

示例：

```text
http://127.0.0.1:8088/?sample=1&model=unet
```

## 部署到 GitHub Pages

把本目录内容放到 `gh-pages` 分支根目录，仓库 Settings → Pages → Source 选 `gh-pages`。

## 模型

- `models/v2_fusion.onnx`：v2_fusion，9 通道，物理底图 + 残差；
- SHA-256：见 `models/weights_sha256.json`；
- 输入：`[1, 9, 64, 64]`，输出：`[1, 1, 64, 64]`；
- PyTorch vs ONNX 验证：最大绝对差 `1.8e-7`（归一化），约 `1.5e-5 dB`。

## 限制

- U-Net 只在合成 + L 形、3–8 点场景训练，**跨房间/换 AP 未验证**；
- 静态版固定使用最多 **8 个输入点**（最远点采样），与训练预算一致；
- 户型图为自动铺满，未做精确框选标定；如需对齐，请在完整版里标定；
- 房间按矩形处理，L 形轮廓暂按外接矩形；
- 首次加载 U-Net 需下载约 8 MB 模型 + 14 MB WASM，之后浏览器缓存；
- 没有多人共享数据库，数据只在本机浏览器里处理。
