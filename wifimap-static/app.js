(() => {
  'use strict';

  const RSSI_MIN = -95;
  const RSSI_MAX = -10;
  const N = 64;
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const $ = (id) => document.getElementById(id);

  const state = {
    points: [],
    floorplan: null,
    floorplanName: '',
    grid: null,
    gridMeta: null,
    method: 'idw',
    session: null,
    busy: false
  };

  // ---------- RSSI gradient (same stops as the server UI) ----------
  const STOPS = [
    [0.0, [49, 54, 149]],
    [0.35, [116, 173, 209]],
    [0.6, [255, 255, 191]],
    [0.8, [244, 109, 67]],
    [1.0, [165, 0, 38]]
  ];
  function colorFor(value) {
    const magnitude = Math.min(55, Math.max(5, Math.abs(value)));
    const t = 1 - (magnitude - 5) / 50;
    let i = 0;
    while (i < STOPS.length - 2 && t > STOPS[i + 1][0]) i += 1;
    const [start, a] = STOPS[i];
    const [end, b] = STOPS[i + 1];
    const f = end === start ? 0 : Math.min(1, Math.max(0, (t - start) / (end - start)));
    const rgb = a.map((v, j) => Math.round(v + (b[j] - v) * f));
    return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
  }

  // ---------- CSV ----------
  function parseCsv(text) {
    const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/).filter((line) => line.trim());
    if (!lines.length) throw new Error('CSV 是空的');
    const delimiter = lines[0].includes('\t') ? '\t' : ',';
    const cells = (line) => line.split(delimiter).map((v) => v.trim());
    const header = cells(lines[0]).map((v) => v.toLowerCase());
    const find = (names) => header.findIndex((h) => names.includes(h));
    let xi = find(['x', 'x_m', 'x(m)', 'x坐标', 'x坐标(m)']);
    let yi = find(['y', 'y_m', 'y(m)', 'y坐标', 'y坐标(m)']);
    let ri = find(['rssi', 'rssi_dbm', 'rssi(dbm)', 'signal', 'signal_dbm', '信号强度', 'rssi值']);
    let start = 1;
    if (xi < 0 || yi < 0 || ri < 0) {
      const first = cells(lines[0]);
      if (first.length >= 3 && first.slice(0, 3).every((v) => Number.isFinite(Number(v)))) {
        xi = 0; yi = 1; ri = 2; start = 0;
      } else {
        throw new Error('找不到 x / y / rssi 列');
      }
    }
    const points = [];
    for (let i = start; i < lines.length; i += 1) {
      const row = cells(lines[i]);
      const x = Number(row[xi]);
      const y = Number(row[yi]);
      let rssi = Number(row[ri]);
      if (![x, y, rssi].every(Number.isFinite)) continue;
      if (rssi > 0) rssi = -Math.abs(rssi);
      points.push({ x, y, rssi });
    }
    if (!points.length) throw new Error('没有有效点');
    return points;
  }

  // ---------- geometry ----------
  const xFromRight = () => $('fromRight').checked;
  const width = () => Math.max(0.5, Number($('roomWidth').value) || 12.643);
  const depth = () => Math.max(0.5, Number($('roomDepth').value) || 11.737);
  const apRaw = () => ({ x: Number($('apX').value) || 0, y: Number($('apY').value) || 0 });

  function toCanvas(points, w, fromRight) {
    return points.map((p) => ({
      x: fromRight ? w - p.x : p.x,
      y: p.y,
      rssi: p.rssi
    }));
  }
  function pointsCanvas() { return toCanvas(state.points, width(), xFromRight()); }
  function apCanvas() {
    const a = apRaw();
    return { x: xFromRight() ? width() - a.x : a.x, y: a.y };
  }

  function idw(points, qx, qy, power = 2) {
    let num = 0, den = 0;
    for (const p of points) {
      const dx = qx - p.x, dy = qy - p.y;
      const d2 = dx * dx + dy * dy;
      if (d2 < 1e-12) return p.rssi;
      const w = 1 / Math.pow(d2, power / 2);
      num += w * p.rssi;
      den += w;
    }
    return den ? num / den : 0;
  }

  function gridPoints(w, d, cell) {
    const nx = Math.max(2, Math.ceil(w / cell));
    const ny = Math.max(2, Math.ceil(d / cell));
    const values = new Float32Array(nx * ny);
    const pts = pointsCanvas();
    for (let row = 0; row < ny; row += 1) {
      const y = (row + 0.5) / ny * d;
      for (let col = 0; col < nx; col += 1) {
        const x = (col + 0.5) / nx * w;
        values[row * nx + col] = idw(pts, x, y);
      }
    }
    return { nx, ny, values, cell };
  }

  function median(values) {
    const a = [...values].sort((x, y) => x - y);
    const mid = Math.floor(a.length / 2);
    return a.length % 2 ? a[mid] : (a[mid - 1] + a[mid]) / 2;
  }
  function h(distance) { return -20 * Math.log10(Math.max(distance, 1)); }

  function physicalGrid(points, ap, w, d, nx, ny) {
    const offsets = points.map((p) => p.rssi - h(Math.hypot(p.x - ap.x, p.y - ap.y)));
    const intercept = offsets.length ? median(offsets) : 0;
    const residuals = points.map((p) => ({
      x: p.x, y: p.y,
      rssi: p.rssi - (h(Math.hypot(p.x - ap.x, p.y - ap.y)) + intercept)
    }));
    const values = new Float32Array(nx * ny);
    for (let row = 0; row < ny; row += 1) {
      const y = (row + 0.5) / ny * d;
      for (let col = 0; col < nx; col += 1) {
        const x = (col + 0.5) / nx * w;
        const base = h(Math.hypot(x - ap.x, y - ap.y)) + intercept;
        values[row * nx + col] = base + idw(residuals, x, y);
      }
    }
    return values;
  }

  function selectPoints(points, limit = 8) {
    if (points.length <= limit) return points.slice();
    const selected = [points[0]];
    const remaining = points.slice(1);
    while (remaining.length && selected.length < limit) {
      let best = 0;
      let bestDistance = -1;
      for (let i = 0; i < remaining.length; i += 1) {
        let minDistance = Infinity;
        for (const chosen of selected) {
          const dx = remaining[i].x - chosen.x;
          const dy = remaining[i].y - chosen.y;
          minDistance = Math.min(minDistance, dx * dx + dy * dy);
        }
        if (minDistance > bestDistance) {
          bestDistance = minDistance;
          best = i;
        }
      }
      selected.push(remaining.splice(best, 1)[0]);
    }
    return selected;
  }

  function buildChannels(points, ap, w, d) {
    const data = new Float32Array(9 * N * N);
    const norm = (v) => (v - RSSI_MIN) / (RSSI_MAX - RSSI_MIN);
    const mask = new Float32Array(N * N).fill(1);
    const boundary = new Float32Array(N * N);
    for (let row = 0; row < N; row += 1) {
      for (let col = 0; col < N; col += 1) {
        const x = (col + 0.5) / N * w;
        const y = (row + 0.5) / N * d;
        const dist = Math.hypot(x - ap.x, y - ap.y);
        data[0 * N * N + row * N + col] = mask[row * N + col];
        if (row === 0 || row === N - 1 || col === 0 || col === N - 1) boundary[row * N + col] = 1;
        data[2 * N * N + row * N + col] = Math.exp(-(dist * dist) / (2 * 0.7 * 0.7));
        data[3 * N * N + row * N + col] = Math.min(1, dist / 15);
      }
    }
    data.set(boundary, 1 * N * N);

    const sparse = new Float32Array(N * N);
    const measure = new Float32Array(N * N);
    for (const p of points) {
      const col = Math.min(N - 1, Math.max(0, Math.floor(p.x / w * N)));
      const row = Math.min(N - 1, Math.max(0, Math.floor(p.y / d * N)));
      sparse[row * N + col] = norm(p.rssi);
      measure[row * N + col] = 1;
    }
    data.set(sparse, 4 * N * N);
    data.set(measure, 5 * N * N);
    // furniture channel stays zero

    const idwValues = new Float32Array(N * N);
    const physical = new Float32Array(N * N);
    const nx = N, ny = N;
    for (let row = 0; row < ny; row += 1) {
      const y = (row + 0.5) / ny * d;
      for (let col = 0; col < nx; col += 1) {
        const x = (col + 0.5) / nx * w;
        idwValues[row * nx + col] = idw(points, x, y);
      }
    }
    const physicalFull = physicalGrid(points, ap, w, d, nx, ny);
    for (let i = 0; i < N * N; i += 1) {
      data[7 * N * N + i] = norm(idwValues[i]);
      data[8 * N * N + i] = norm(physicalFull[i]);
    }
    return data;
  }

  function resize64(values, nx, ny) {
    const out = new Float32Array(nx * ny);
    for (let row = 0; row < ny; row += 1) {
      const sy = Math.min(N - 1, Math.max(0, (row + 0.5) / ny * N - 0.5));
      const y0 = Math.floor(sy), y1 = Math.min(N - 1, y0 + 1), fy = sy - y0;
      for (let col = 0; col < nx; col += 1) {
        const sx = Math.min(N - 1, Math.max(0, (col + 0.5) / nx * N - 0.5));
        const x0 = Math.floor(sx), x1 = Math.min(N - 1, x0 + 1), fx = sx - x0;
        const v00 = values[y0 * N + x0], v10 = values[y0 * N + x1];
        const v01 = values[y1 * N + x0], v11 = values[y1 * N + x1];
        out[row * nx + col] =
          v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy) +
          v01 * (1 - fx) * fy + v11 * fx * fy;
      }
    }
    return out;
  }

  // ---------- ONNX ----------
  async function ensureSession() {
    if (state.session) return state.session;
    if (!window.ort) throw new Error('onnxruntime-web 未加载');
    ort.env.wasm.wasmPaths = new URL('vendor/ort/', window.location.href).href;
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = 'error';
    setStatus('加载 U-Net 模型（约 8 MB）…');
    state.session = await ort.InferenceSession.create('models/v2_fusion.onnx', {
      executionProviders: ['wasm']
    });
    setStatus('U-Net 模型已加载。');
    return state.session;
  }

  async function unetGrid() {
    const session = await ensureSession();
    const selected = selectPoints(pointsCanvas(), 8);
    const channels = buildChannels(selected, apCanvas(), width(), depth());
    const tensor = new ort.Tensor('float32', channels, [1, 9, N, N]);
    const output = await session.run({ input: tensor });
    const key = session.outputNames[0];
    const normalized = output[key].data;
    const dbm = new Float32Array(N * N);
    for (let i = 0; i < N * N; i += 1) {
      dbm[i] = normalized[i] * (RSSI_MAX - RSSI_MIN) + RSSI_MIN;
    }
    const cell = Number($('gridSelect').value);
    const nx = Math.max(2, Math.ceil(width() / cell));
    const ny = Math.max(2, Math.ceil(depth() / cell));
    return { nx, ny, values: resize64(dbm, nx, ny), cell };
  }

  // ---------- render ----------
  function draw() {
    const w = width(), d = depth();
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, W, H);

    const margin = 56;
    const scale = Math.min((W - 2 * margin) / w, (H - 2 * margin) / d);
    const ox = (W - w * scale) / 2;
    const oy = (H - d * scale) / 2;

    ctx.save();
    ctx.strokeStyle = '#dfe9f1';
    ctx.fillStyle = '#f8fbfd';
    ctx.fillRect(ox, oy, w * scale, d * scale);
    ctx.strokeRect(ox, oy, w * scale, d * scale);

    if (state.floorplan) {
      ctx.save();
      if ($('mirrorImage').checked) {
        ctx.translate(ox + w * scale, oy);
        ctx.scale(-1, 1);
        ctx.drawImage(state.floorplan, 0, 0, w * scale, d * scale);
      } else {
        ctx.drawImage(state.floorplan, ox, oy, w * scale, d * scale);
      }
      ctx.restore();
    }

    if (state.grid && state.gridMeta) {
      const { nx, ny, values } = state.grid;
      const cw = w * scale / nx, ch = d * scale / ny;
      ctx.globalAlpha = 0.72;
      for (let row = 0; row < ny; row += 1) {
        for (let col = 0; col < nx; col += 1) {
          const value = values[row * nx + col];
          if (!Number.isFinite(value)) continue;
          ctx.fillStyle = colorFor(value);
          ctx.fillRect(ox + col * cw, oy + row * ch, cw + 0.5, ch + 0.5);
        }
      }
      ctx.globalAlpha = 1;
    }

    ctx.strokeStyle = '#25364a';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(ox, oy, w * scale, d * scale);

    const points = pointsCanvas();
    for (const p of points) {
      const x = ox + p.x * scale;
      const y = oy + (d - p.y) * scale;
      ctx.beginPath();
      ctx.arc(x, y, 4.2, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      ctx.strokeStyle = '#2f7fb5';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    const ap = apCanvas();
    const ax = ox + ap.x * scale;
    const ay = oy + (d - ap.y) * scale;
    ctx.beginPath();
    ctx.moveTo(ax, ay - 11);
    ctx.lineTo(ax - 8, ay + 7);
    ctx.lineTo(ax + 8, ay + 7);
    ctx.closePath();
    ctx.fillStyle = '#111827';
    ctx.fill();
    ctx.fillStyle = '#111827';
    ctx.font = '12px "Segoe UI", "Microsoft YaHei", sans-serif';
    ctx.fillText(`AP (${apRaw().x}, ${apRaw().y})`, ax + 12, ay + 4);

    ctx.fillStyle = '#6d8194';
    ctx.font = '11px "Segoe UI", "Microsoft YaHei", sans-serif';
    ctx.fillText(`${w.toFixed(2)} m`, ox + w * scale / 2 - 18, oy + d * scale + 20);
    ctx.save();
    ctx.translate(ox - 24, oy + d * scale / 2 + 20);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(`${d.toFixed(2)} m`, 0, 0);
    ctx.restore();
    ctx.restore();
  }

  function setStatus(text) { $('status').textContent = text; }
  function setDataHint(text) { $('dataHint').textContent = text; }

  async function render() {
    if (state.busy) return;
    state.busy = true;
    $('renderBtn').disabled = true;
    try {
      const method = $('modelSelect').value;
      state.method = method;
      $('methodLabel').textContent = method === 'unet' ? 'U-Net v2（实验）' : 'IDW（默认）';
      $('modelState').textContent = method === 'unet' ? 'U-Net 已加载' : 'IDW 就绪';
      if (!state.points.length) throw new Error('请先加载 CSV 实测点');
      if (method === 'unet') {
        state.grid = await unetGrid();
      } else {
        state.grid = gridPoints(state.points, width(), depth(), Number($('gridSelect').value));
      }
      state.gridMeta = { width: width(), depth: depth(), fromRight: xFromRight() };
      draw();
      setStatus(method === 'unet'
        ? 'U-Net 完成：9 通道，输入 8 个点（最远点采样），全部在浏览器内推理。'
        : `IDW 完成：${state.grid.nx}×${state.grid.ny} 网格。`);
    } catch (err) {
      console.error(err);
      setStatus(`失败：${err.message}`);
    } finally {
      state.busy = false;
      $('renderBtn').disabled = false;
    }
  }

  // ---------- files ----------
  $('floorplanInput').addEventListener('change', (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      state.floorplan = img;
      state.floorplanName = file.name;
      draw();
      setStatus(`户型图已加载：${file.name}（自动铺满，未做精确标定）`);
    };
    img.onerror = () => setStatus('户型图加载失败');
    img.src = url;
  });

  $('csvInput').addEventListener('change', async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    try {
      state.points = parseCsv(await file.text());
      setDataHint(`已加载 ${state.points.length} 个点：${file.name}`);
      setStatus('数据已加载，点“生成热力图”。');
      draw();
    } catch (err) {
      setStatus(`CSV 解析失败：${err.message}`);
    }
  });

  $('sampleBtn').addEventListener('click', async () => {
    try {
      const response = await fetch('data/sample/room1_batch1.csv');
      state.points = parseCsv(await response.text());
      $('roomWidth').value = '12.643';
      $('roomDepth').value = '11.737';
      $('apX').value = '0.9';
      $('apY').value = '6';
      $('fromRight').checked = true;
      setDataHint(`示例：${state.points.length} 个点（户型1 批次1）。`);
      setStatus('示例已载入，点“生成热力图”。');
      draw();
    } catch (err) {
      setStatus(`示例加载失败：${err.message}`);
    }
  });

  $('renderBtn').addEventListener('click', render);
  $('modelSelect').addEventListener('change', () => {
    if ($('modelSelect').value === 'unet') ensureSession().catch((err) => setStatus(`U-Net 加载失败：${err.message}`));
  });
  $('fromRight').addEventListener('change', () => { if (state.grid) render(); else draw(); });
  $('mirrorImage').addEventListener('change', draw);
  ['roomWidth', 'roomDepth', 'apX', 'apY'].forEach((id) => {
    $(id).addEventListener('change', () => { if (state.grid) render(); });
  });

  $('pngBtn').addEventListener('click', () => {
    if (!state.grid) return setStatus('先生成热力图');
    const a = document.createElement('a');
    a.download = `wifimap-${state.method}.png`;
    a.href = canvas.toDataURL('image/png');
    a.click();
  });

  $('csvBtn').addEventListener('click', () => {
    if (!state.grid) return setStatus('先生成热力图');
    const { nx, ny, values } = state.grid;
    const w = state.gridMeta.width, d = state.gridMeta.depth;
    const lines = ['x_m,y_m,rssi_dbm'];
    for (let row = 0; row < ny; row += 1) {
      for (let col = 0; col < nx; col += 1) {
        lines.push(`${((col + 0.5) / nx * w).toFixed(3)},${((row + 0.5) / ny * d).toFixed(3)},${values[row * nx + col].toFixed(2)}`);
      }
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const a = document.createElement('a');
    a.download = `wifimap-${state.method}.csv`;
    a.href = URL.createObjectURL(blob);
    a.click();
  });

  const params = new URLSearchParams(window.location.search);
  if (params.get('model') === 'unet') {
    $('modelSelect').value = 'unet';
  }
  if (params.get('sample') === '1') {
    setTimeout(() => $('sampleBtn').click(), 80);
    setTimeout(() => $('renderBtn').click(), 900);
  }

  draw();
  setStatus('可先点“载入示例”，再生成 IDW 或 U-Net。');
})();
