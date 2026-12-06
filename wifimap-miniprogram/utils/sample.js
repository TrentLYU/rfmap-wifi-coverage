const STANDARD_MODEL = {
  schema: 'wifimap-next-standard-v1',
  rssi_1m_dbm: -33.45451898913673,
  path_loss_exponent: 0.829603480534335,
  trained_point_count: 172,
  grade_thresholds_dbm: [-80, -70, -60, -50]
};

const SAMPLE = {
  schema: 'wifimap-next-v1',
  room: {
    width_m: 3.61,
    depth_m: 5.74,
    outline: [[0, 0], [3.61, 0], [3.61, 4.02], [3.28, 4.02], [3.28, 5.74], [2.13, 5.74], [2.13, 5.06], [0, 5.06]]
  },
  ap: {x: 0.5, y: 4.96},
  walls: [],
  furniture: [],
  points: [
    {x: 0, y: 0, rssi_dbm: -49},
    {x: 3.61, y: 1, rssi_dbm: -45},
    {x: 1, y: 3, rssi_dbm: -26},
    {x: 3, y: 5.74, rssi_dbm: -46},
    {x: 1, y: 5, rssi_dbm: -28},
    {x: 3, y: 0, rssi_dbm: -37},
    {x: 0, y: 2, rssi_dbm: -31},
    {x: 2, y: 4, rssi_dbm: -36}
  ]
};

module.exports = {STANDARD_MODEL, SAMPLE};
