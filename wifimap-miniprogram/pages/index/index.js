const M = require('../../utils/model.js');
const {STANDARD_MODEL, SAMPLE} = require('../../utils/sample.js');

const clone = value => JSON.parse(JSON.stringify(value));
const TOOLS = [
  {id: 'select', label: '查看 / 拖动'},
  {id: 'ap', label: '放 AP'},
  {id: 'furniture', label: '添加家具'},
  {id: 'wall', label: '拖画墙体'},
  {id: 'measure', label: '加测点', beta: true},
  {id: 'outline', label: '轮廓点', beta: true}
];

Page({
  data: {
    mode: 'beta', tool: 'select', toolLabel: '查看 / 拖动', tools: TOOLS,
    roomW: 3.585, roomD: 4.825, apX: .5, apY: 4.96, rssiInput: -45,
    outlineKind: 'L', furnitureIndex: 0, furnitureOptions: [],
    grades: M.GRADE_NAMES.map((name, i) => ({grade: i + 1, name, color: M.GRADE_COLORS[i]})),
    mapStatus: '示例已就绪，点击“生成五档预测”。', working: false,
    objects: [], selected: false
  },

  onLoad() {
    this.project = clone(SAMPLE);
    this.pendingOutline = [];
    this.heat = null;
    this.image = null;
    this.selected = null;
    try {
      const saved = wx.getStorageSync('wifimap-next-project');
      if (saved && saved.room && saved.ap) this.project = saved;
    } catch (e) { /* 损坏缓存不阻断示例 */ }
    const options = Object.keys(M.FURNITURE).map(key => ({key, ...M.FURNITURE[key]}));
    this.setData({furnitureOptions: options}, () => this.syncData());
  },

  onReady() {
    wx.createSelectorQuery().in(this).select('#coverageCanvas').fields({node: true, size: true, rect: true}).exec(res => {
      if (!res || !res[0] || !res[0].node) return;
      const info = res[0];
      this.canvas = info.node;
      this.ctx = this.canvas.getContext('2d');
      this.rect = {left: info.left || 0, top: info.top || 0};
      this.size = {width: info.width, height: info.height};
      this.dpr = (wx.getWindowInfo ? wx.getWindowInfo() : wx.getSystemInfoSync()).pixelRatio || 1;
      this.canvas.width = info.width * this.dpr;
      this.canvas.height = info.height * this.dpr;
      this.render();
    });
  },

  onHide() { this.persist(); },
  onUnload() { this.persist(); },
  onShareAppMessage() { return {title: 'WiFiMap：在手机上预测五档 Wi-Fi 覆盖', path: '/pages/index/index'}; },

  persist() {
    try { wx.setStorageSync('wifimap-next-project', this.project); } catch (e) { /* 存储失败不影响预测 */ }
  },

  syncData() {
    const p = this.project;
    const objects = [];
    p.walls.forEach((o, index) => objects.push({key: `w${index}`, kind: 'walls', index, label: `墙体 ${index + 1} · (${o.x.toFixed(2)},${o.y.toFixed(2)}) · ${o.loss_db}dB`}));
    p.furniture.forEach((o, index) => objects.push({key: `f${index}`, kind: 'furniture', index, label: `${o.name} · (${o.x.toFixed(2)},${o.y.toFixed(2)}) · ${o.loss_db}dB`}));
    p.points.forEach((o, index) => objects.push({key: `p${index}`, kind: 'points', index, label: `测点 ${index + 1} · (${o.x.toFixed(2)},${o.y.toFixed(2)}) · ${o.rssi_dbm}dBm`}));
    this.setData({roomW: p.room.width_m, roomD: p.room.depth_m, apX: p.ap.x, apY: p.ap.y,
      objects, selected: !!this.selected, toolLabel: (TOOLS.find(t => t.id === this.data.tool) || TOOLS[0]).label});
  },

  changed(message = '参数已修改，请重新生成预测。') {
    this.heat = null;
    this.setData({mapStatus: message});
    this.syncData();
    this.persist();
    this.render();
  },

  basicOutline(kind) {
    const w = Number(this.project.room.width_m), d = Number(this.project.room.depth_m);
    if (kind === 'L') return [[0, 0], [w, 0], [w, d * .25], [w * .83, d * .25], [w * .83, d], [0, d]];
    return [[0, 0], [w, 0], [w, d], [0, d]];
  },

  switchMode(e) {
    const mode = e.currentTarget.dataset.mode;
    const tool = mode === 'standard' && ['measure', 'outline'].includes(this.data.tool) ? 'select' : this.data.tool;
    this.setData({mode, tool}, () => this.syncData());
    this.changed(mode === 'standard' ? '标准版不会读取 RSSI 测点。' : 'Beta 至少需要 3 个分散测点。');
  },

  onInput(e) {
    const field = e.currentTarget.dataset.field, raw = e.detail.value;
    this.setData({[field]: raw});
    if (field === 'rssiInput') return;
    const value = Number(raw);
    if (!Number.isFinite(value)) return;
    if (field === 'roomW' || field === 'roomD') {
      if (value <= 0) return;
      this.project.room[field === 'roomW' ? 'width_m' : 'depth_m'] = value;
      if (this.data.outlineKind !== 'custom') this.project.room.outline = this.basicOutline(this.data.outlineKind);
    } else {
      this.project.ap[field === 'apX' ? 'x' : 'y'] = value;
    }
    this.changed();
  },

  setShape(e) {
    const kind = e.currentTarget.dataset.shape;
    this.project.room.outline = this.basicOutline(kind);
    this.pendingOutline = [];
    this.setData({outlineKind: kind});
    this.changed();
  },

  resetOutline() {
    const kind = this.data.outlineKind === 'L' ? 'L' : 'rect';
    this.project.room.outline = this.basicOutline(kind);
    this.pendingOutline = [];
    this.setData({outlineKind: kind});
    this.changed();
  },

  chooseImage() {
    if (!this.canvas) return wx.showToast({title: '画布尚未就绪', icon: 'none'});
    wx.chooseMedia({count: 1, mediaType: ['image'], sourceType: ['album', 'camera'], success: res => {
      const path = res.tempFiles[0].tempFilePath;
      const image = this.canvas.createImage();
      image.onload = () => { this.image = image; this.render(); wx.showToast({title: '户型图已载入', icon: 'none'}); };
      image.onerror = () => wx.showToast({title: '图片读取失败', icon: 'none'});
      image.src = path;
    }});
  },

  clearImage() { this.image = null; this.render(); },

  loadSample() {
    this.project = clone(SAMPLE);
    this.pendingOutline = [];
    this.selected = null;
    this.image = null;
    this.setData({mode: 'beta', tool: 'select', outlineKind: 'L', rssiInput: -45});
    this.changed('L 形示例已载入，含 8 个锚点。');
  },

  selectTool(e) {
    const tool = e.currentTarget.dataset.tool;
    if (this.data.mode === 'standard' && ['measure', 'outline'].includes(tool)) return;
    this.selected = null;
    this.setData({tool}, () => this.syncData());
  },

  furnitureChange(e) {
    this.setData({furnitureIndex: Number(e.detail.value), tool: 'furniture'}, () => this.syncData());
  },

  finishOutline() {
    if (this.pendingOutline.length < 3) return wx.showToast({title: '至少需要 3 个轮廓点', icon: 'none'});
    if (Math.abs(M.polygonArea(this.pendingOutline)) < .01) return wx.showToast({title: '轮廓面积过小', icon: 'none'});
    this.project.room.outline = clone(this.pendingOutline);
    this.pendingOutline = [];
    this.setData({outlineKind: 'custom', tool: 'select'});
    this.changed('自定义轮廓已闭合，请检查遮挡范围。');
  },

  undoOutline() { this.pendingOutline.pop(); this.render(); },

  clearPoints() {
    wx.showModal({title: '清空测点', content: '只删除当前项目中的 RSSI 点，户型与家具保留。', success: res => {
      if (res.confirm) { this.project.points = []; this.selected = null; this.changed(); }
    }});
  },

  eventPosition(touch) {
    const clientX = touch.clientX !== undefined ? touch.clientX : touch.x + this.rect.left;
    const clientY = touch.clientY !== undefined ? touch.clientY : touch.y + this.rect.top;
    const px = clientX - this.rect.left, py = clientY - this.rect.top;
    return {x: px / this.size.width * this.project.room.width_m,
      y: (1 - py / this.size.height) * this.project.room.depth_m};
  },

  clampPosition(pos) {
    return {x: Math.max(0, Math.min(this.project.room.width_m, pos.x)),
      y: Math.max(0, Math.min(this.project.room.depth_m, pos.y))};
  },

  findObject(pos) {
    const candidates = [{kind: 'ap', x: this.project.ap.x, y: this.project.ap.y, label: 'AP'}];
    this.project.walls.forEach((o, index) => candidates.push({kind: 'walls', index, x: o.x, y: o.y, label: '墙体'}));
    this.project.furniture.forEach((o, index) => candidates.push({kind: 'furniture', index, x: o.x, y: o.y, label: o.name}));
    this.project.points.forEach((o, index) => candidates.push({kind: 'points', index, x: o.x, y: o.y, label: `测点 ${index + 1}`}));
    candidates.forEach(o => o.distance = Math.hypot(pos.x - o.x, pos.y - o.y));
    candidates.sort((a, b) => a.distance - b.distance);
    const radius = Math.max(.25, 22 / (this.size.width / this.project.room.width_m));
    return candidates[0] && candidates[0].distance <= radius ? candidates[0] : null;
  },

  onTouchStart(e) {
    if (!this.canvas || !e.touches.length) return;
    const pos = this.eventPosition(e.touches[0]);
    this.touchStart = pos;
    if (this.data.tool === 'select') {
      this.drag = this.findObject(pos);
      this.selected = this.drag;
      this.setData({selected: !!this.selected});
    }
  },

  onTouchMove(e) {
    if (!this.drag || this.data.tool !== 'select' || !e.touches.length) return;
    const pos = this.clampPosition(this.eventPosition(e.touches[0]));
    if (this.drag.kind === 'ap') this.project.ap = pos;
    else {
      const target = this.project[this.drag.kind][this.drag.index];
      if (target) { target.x = pos.x; target.y = pos.y; }
    }
    this.heat = null;
    this.render();
  },

  onTouchEnd(e) {
    if (!this.canvas) return;
    if (this.drag) {
      this.drag = null;
      this.changed('位置已调整，请重新生成预测。');
      return;
    }
    const touch = e.changedTouches && e.changedTouches[0];
    if (!touch || !this.touchStart) return;
    const pos = this.clampPosition(this.eventPosition(touch));
    if (this.data.tool === 'ap') {
      this.project.ap = pos;
      this.changed('AP 已移动。');
    } else if (this.data.tool === 'furniture') {
      const option = this.data.furnitureOptions[this.data.furnitureIndex];
      this.project.furniture.push({kind: option.key, name: option.label, x: pos.x, y: pos.y,
        w: option.w, h: option.h, angle_deg: 0, shape: 'rect', loss_db: option.loss_db});
      this.changed(`${option.label}已添加，可切换查看模式拖动。`);
    } else if (this.data.tool === 'wall') {
      const start = this.touchStart, dx = pos.x - start.x, dy = pos.y - start.y;
      if (Math.hypot(dx, dy) < .15) return wx.showToast({title: '请按住并拖出墙体', icon: 'none'});
      this.project.walls.push({kind: 'wall', name: '墙体', x: (start.x + pos.x) / 2, y: (start.y + pos.y) / 2,
        w: Math.hypot(dx, dy), h: .12, angle_deg: Math.atan2(dy, dx) * 180 / Math.PI,
        shape: 'rect', loss_db: 8});
      this.changed('墙体已添加，默认衰减 8 dB。');
    } else if (this.data.tool === 'measure') {
      let rssi = Number(this.data.rssiInput);
      if (!Number.isFinite(rssi)) return wx.showToast({title: '请输入有效 RSSI', icon: 'none'});
      if (rssi > 0) rssi = -rssi;
      if (rssi < -120 || rssi > 0) return wx.showToast({title: 'RSSI 应在 −120 至 0', icon: 'none'});
      this.project.points.push({x: pos.x, y: pos.y, rssi_dbm: rssi});
      this.changed(`已添加 ${rssi} dBm 测点。`);
    } else if (this.data.tool === 'outline') {
      this.pendingOutline.push(pos);
      this.setData({mapStatus: `已有 ${this.pendingOutline.length} 个轮廓点，至少 3 点后闭合。`});
      this.render();
    }
    this.touchStart = null;
  },

  deleteSelected() {
    if (!this.selected) return;
    this.deleteTarget(this.selected.kind, this.selected.index);
  },

  deleteObject(e) { this.deleteTarget(e.currentTarget.dataset.kind, Number(e.currentTarget.dataset.index)); },

  deleteTarget(kind, index) {
    if (kind === 'ap') return wx.showToast({title: 'AP 请移动，不能删除', icon: 'none'});
    if (!this.project[kind] || !this.project[kind][index]) return;
    this.project[kind].splice(index, 1);
    this.selected = null;
    this.changed('对象已删除。');
  },

  generate() {
    if (this.data.working) return;
    this.setData({working: true, mapStatus: '正在本机计算五档覆盖…'});
    setTimeout(() => {
      try {
        const heat = M.predictGrid(this.project, this.data.mode, STANDARD_MODEL, 40);
        const counts = [0, 0, 0, 0, 0];
        let valid = 0;
        heat.grade.forEach(g => { if (g) { counts[g - 1]++; valid++; } });
        this.heat = heat;
        this.setData({mapStatus: `${valid} 个有效网格；1–5 档数量：${counts.join(' / ')}。`, working: false});
        this.render();
      } catch (error) {
        this.setData({working: false, mapStatus: error.message || '预测失败'});
        wx.showToast({title: error.message || '预测失败', icon: 'none'});
      }
    }, 40);
  },

  saveHeatmap() {
    if (!this.heat || !this.canvas) return wx.showToast({title: '请先生成预测', icon: 'none'});
    this.render();
    wx.canvasToTempFilePath({canvas: this.canvas, success: res => {
      wx.saveImageToPhotosAlbum({filePath: res.tempFilePath,
        success: () => wx.showToast({title: '已保存到相册', icon: 'none'}),
        fail: () => wx.showModal({title: '未保存', content: '请在微信设置中允许保存到相册后重试。', showCancel: false})});
    }, fail: () => wx.showToast({title: '图片导出失败', icon: 'none'})});
  },

  exportCsv() {
    if (!this.heat) return wx.showToast({title: '请先生成预测', icon: 'none'});
    const h = this.heat, lines = ['x_m,y_m,rssi_dbm,grade,grade_name'];
    for (let j = 0; j < h.ny; j++) for (let i = 0; i < h.nx; i++) {
      const k = j * h.nx + i;
      if (!h.inside_room[k]) continue;
      const g = h.grade[k];
      lines.push(`${h.xs[i].toFixed(4)},${h.ys[j].toFixed(4)},${h.rssi_dbm[k].toFixed(4)},${g},${M.GRADE_NAMES[g - 1]}`);
    }
    const filePath = `${wx.env.USER_DATA_PATH}/wifimap-grid.csv`;
    wx.getFileSystemManager().writeFile({filePath, data: lines.join('\n'), encoding: 'utf8', success: () => {
      if (wx.shareFileMessage) wx.shareFileMessage({filePath, fail: () => wx.showToast({title: '已保存，可从会话文件发送', icon: 'none'})});
      else wx.showModal({title: 'CSV 已保存', content: filePath, showCancel: false});
    }, fail: () => wx.showToast({title: 'CSV 导出失败', icon: 'none'})});
  },

  render() {
    if (!this.ctx || !this.project) return;
    const ctx = this.ctx, w = this.size.width, h = this.size.height, room = this.project.room;
    const sx = x => x / room.width_m * w, sy = y => h - y / room.depth_m * h;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#f7f8f4'; ctx.fillRect(0, 0, w, h);
    if (this.image) ctx.drawImage(this.image, 0, 0, w, h);
    if (this.heat) {
      const heat = this.heat;
      ctx.globalAlpha = .62;
      for (let j = 0; j < heat.ny; j++) for (let i = 0; i < heat.nx; i++) {
        const k = j * heat.nx + i;
        if (!heat.inside_room[k]) continue;
        ctx.fillStyle = M.GRADE_COLORS[heat.grade[k] - 1];
        ctx.fillRect(sx(i * room.width_m / heat.nx), sy((j + 1) * room.depth_m / heat.ny),
          w / heat.nx + .5, h / heat.ny + .5);
      }
      ctx.globalAlpha = 1;
    }
    const polygon = (points, close = true) => {
      if (!points.length) return;
      ctx.beginPath(); points.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(p[1])) : ctx.moveTo(sx(p[0]), sy(p[1])));
      if (close) ctx.closePath(); ctx.stroke();
    };
    ctx.strokeStyle = '#183b3b'; ctx.lineWidth = 2; polygon(room.outline);
    const drawObject = (o, furniture) => {
      ctx.save(); ctx.translate(sx(o.x), sy(o.y)); ctx.rotate(-(o.angle_deg || 0) * Math.PI / 180);
      const ow = o.w / room.width_m * w, oh = o.h / room.depth_m * h;
      ctx.fillStyle = furniture ? 'rgba(221,172,94,.28)' : '#354b4a';
      ctx.strokeStyle = furniture ? '#ac7d35' : '#243b3a'; ctx.lineWidth = furniture ? 1.5 : 1;
      ctx.beginPath(); ctx.rect(-ow / 2, -oh / 2, ow, oh); ctx.fill(); ctx.stroke();
      ctx.restore();
      if (furniture) {ctx.fillStyle = '#795b31'; ctx.font = '11px sans-serif'; ctx.textAlign = 'center'; ctx.fillText(o.name, sx(o.x), sy(o.y) + 4);}
    };
    this.project.walls.forEach(o => drawObject(o, false));
    this.project.furniture.forEach(o => drawObject(o, true));
    ctx.fillStyle = '#c85c45'; ctx.beginPath(); ctx.arc(sx(this.project.ap.x), sy(this.project.ap.y), 8, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#a54534'; ctx.font = 'bold 13px sans-serif'; ctx.textAlign = 'center'; ctx.fillText('AP', sx(this.project.ap.x), sy(this.project.ap.y) - 13);
    this.project.points.forEach((p, i) => {
      ctx.fillStyle = '#fff'; ctx.strokeStyle = '#287ec1'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), 6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      if (this.project.points.length <= 12) {ctx.fillStyle = '#24526b'; ctx.font = '10px sans-serif'; ctx.fillText(String(p.rssi_dbm), sx(p.x), sy(p.y) - 10);}
    });
    if (this.pendingOutline.length) {
      ctx.strokeStyle = '#c25d45'; ctx.lineWidth = 2; polygon(this.pendingOutline, false);
      this.pendingOutline.forEach(p => {ctx.fillStyle = '#c25d45'; ctx.beginPath(); ctx.arc(sx(p[0]), sy(p[1]), 4, 0, Math.PI * 2); ctx.fill();});
    }
  }
});
