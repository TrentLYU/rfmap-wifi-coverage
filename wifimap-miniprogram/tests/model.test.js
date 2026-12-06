const assert = require('assert');
const mini = require('../utils/model.js');
const web = require('../../wifimap-next/model.js');
const {SAMPLE, STANDARD_MODEL} = require('../utils/sample.js');

const checks = [];
function check(name, fn) { fn(); checks.push({name, passed: true}); }
function closeArray(actual, expected, tolerance = 1e-9) {
  const a = Array.from(actual), b = Array.from(expected);
  assert.strictEqual(a.length, b.length);
  a.forEach((value, i) => {
    if (Number.isNaN(value) && Number.isNaN(b[i])) return;
    assert.ok(Math.abs(value - b[i]) <= tolerance, `index ${i}: ${value} != ${b[i]}`);
  });
}

check('五档阈值与网页一致', () => assert.deepStrictEqual(mini.THRESHOLDS, web.THRESHOLDS));
check('标准模型常数与最终 JSON 完全一致', () => assert.deepStrictEqual(STANDARD_MODEL, require('../../outputs/rfmap-next/standard_model.json')));
check('示例几何和测点与最终 JSON 完全一致', () => assert.deepStrictEqual(SAMPLE, require('../../wifimap-next/sample_project.json')));
check('常见家具类型完整', () => ['cabinet', 'bed', 'sofa', 'chair', 'toilet', 'fridge', 'wardrobe'].forEach(k => assert.ok(mini.FURNITURE[k])));
check('标准版不读取 RSSI 校准', () => {
  const changed = JSON.parse(JSON.stringify(SAMPLE));
  changed.points = changed.points.map(p => ({...p, rssi_dbm: -5}));
  const a = mini.normalizeScene(SAMPLE, 'standard'), b = mini.normalizeScene(changed, 'standard');
  assert.strictEqual(mini.standardPredict(a, 1, 2, STANDARD_MODEL), mini.standardPredict(b, 1, 2, STANDARD_MODEL));
});
check('Beta 少于三点会阻止预测', () => {
  const p = JSON.parse(JSON.stringify(SAMPLE)); p.points = p.points.slice(0, 2);
  assert.throws(() => mini.predictGrid(p, 'beta', STANDARD_MODEL, 16));
});
check('L 形切除区域不生成覆盖', () => {
  const heat = mini.predictGrid(SAMPLE, 'beta', STANDARD_MODEL, 24);
  assert.ok(Array.from(heat.inside_room).some(v => !v));
});
check('家具可添加并参与预测', () => {
  const p = JSON.parse(JSON.stringify(SAMPLE));
  p.furniture.push({kind: 'cabinet', name: '柜子', x: 1.5, y: 2, w: 1.2, h: .6, angle_deg: 0, shape: 'rect', loss_db: 4});
  const heat = mini.predictGrid(p, 'beta', STANDARD_MODEL, 16);
  assert.strictEqual(heat.nx, 16); heat.rssi_dbm.forEach((v, i) => {if (heat.inside_room[i]) assert.ok(Number.isFinite(v));});
});
check('小程序与网页标准版逐格一致', () => {
  const a = mini.predictGrid(SAMPLE, 'standard', STANDARD_MODEL, 24);
  const b = web.predictGrid(SAMPLE, 'standard', STANDARD_MODEL, 24);
  closeArray(a.rssi_dbm, b.rssi_dbm); closeArray(a.grade, b.grade);
});
check('小程序与网页 Beta 逐格一致', () => {
  const a = mini.predictGrid(SAMPLE, 'beta', STANDARD_MODEL, 24);
  const b = web.predictGrid(SAMPLE, 'beta', STANDARD_MODEL, 24);
  closeArray(a.rssi_dbm, b.rssi_dbm); closeArray(a.grade, b.grade);
});
check('可见锚点能被 Beta 复原', () => {
  const scene = mini.normalizeScene(SAMPLE, 'beta');
  scene.points.forEach(p => assert.ok(Math.abs(mini.betaPredict(scene, p.x, p.y) - p.rssi_dbm) < 1e-8));
});

console.log(JSON.stringify({schema: 'wifimap-miniprogram-checks-v1', passed: true, count: checks.length, checks}, null, 2));
