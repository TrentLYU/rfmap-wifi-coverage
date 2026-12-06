// 自动同步最终标准模型与真实 L 形示例；请勿单独修改。
const STANDARD_MODEL = {
  "schema": "wifimap-standard-v1",
  "rssi_1m_dbm": -33.540082,
  "path_loss_exponent": 0.83,
  "training_mae_db": 2.972751,
  "training_points": 172,
  "training_batches": 4,
  "fit_rule": "n grid 0.5..4.0 step .01; median intercept; minimum training MAE",
  "furniture_losses": "engineering defaults; not fitted or validated per material"
};

const SAMPLE = {
  "schema": "wifimap-next-v1",
  "name": "户型2 · L 形示例（23 点中抽取 8 个 Beta 锚点）",
  "room": {
    "width_m": 3.61,
    "depth_m": 5.74,
    "outline": [
      [
        0,
        0
      ],
      [
        3.61,
        0
      ],
      [
        3.61,
        4.02
      ],
      [
        3.28,
        4.02
      ],
      [
        3.28,
        5.74
      ],
      [
        2.13,
        5.74
      ],
      [
        2.13,
        5.06
      ],
      [
        0,
        5.06
      ]
    ]
  },
  "ap": {
    "x": 0.5,
    "y": 4.96
  },
  "walls": [],
  "furniture": [],
  "points": [
    {
      "x": 0,
      "y": 0,
      "rssi_dbm": -49
    },
    {
      "x": 3.61,
      "y": 1,
      "rssi_dbm": -45
    },
    {
      "x": 1,
      "y": 3,
      "rssi_dbm": -26
    },
    {
      "x": 3,
      "y": 5.74,
      "rssi_dbm": -46
    },
    {
      "x": 1,
      "y": 5,
      "rssi_dbm": -28
    },
    {
      "x": 3,
      "y": 0,
      "rssi_dbm": -37
    },
    {
      "x": 0,
      "y": 2,
      "rssi_dbm": -31
    },
    {
      "x": 2,
      "y": 4,
      "rssi_dbm": -36
    }
  ],
  "provenance": {
    "source": "real-self / 工作簿1.xlsx / room2_batch1",
    "note": "仅作交互示例，不是当前 70/30 外测结果；第二个 AP 坐标备注没有对应第二组 RSSI 矩阵。",
    "furniture_geometry": "未核验，默认留空；请在画布上手动添加。"
  }
};

module.exports = {STANDARD_MODEL, SAMPLE};
