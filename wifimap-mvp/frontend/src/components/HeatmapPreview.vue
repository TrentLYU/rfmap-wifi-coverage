<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'

type Measurement = {
  id: string
  file_name: string
  ap_x: number
  ap_y: number
  frequency_ghz: number
  point_count: number
  rssi_min: number
  rssi_max: number
  source_format: string
  created_at: string
}

const props = defineProps<{
  projectId: string
  measurements: Measurement[]
  apiBase: string
}>()

const selectedId = ref('')
const cellSize = ref(0.1)
const power = ref(4)
const modelMode = ref<'idw' | 'unet'>(
  new URLSearchParams(window.location.search).get('model') === 'unet' ? 'unet' : 'idw'
)
const mirrorX = ref(false)
const loading = ref(false)
const error = ref('')
const preview = ref<any>(null)
const canvasRef = ref<HTMLCanvasElement | null>(null)
const wrapRef = ref<HTMLDivElement | null>(null)
const floorplan = ref<HTMLImageElement | null>(null)
const hover = ref<{ left: number; top: number; text: string } | null>(null)

let observer: ResizeObserver | null = null
let requestToken = 0
let hitView: any = null

const hasMeasurements = computed(() => props.measurements.length > 0)

const BIN_EDGES = [-45, -35, -25, -15]
const BIN_LABELS = ['≥45 dB', '35–45', '25–35', '15–25', '0–15 dB']
const GRADIENT_STOPS: Array<[number, [number, number, number]]> = [
  [0.0, [49, 54, 149]],
  [0.35, [116, 173, 209]],
  [0.6, [255, 255, 191]],
  [0.8, [244, 109, 67]],
  [1.0, [165, 0, 38]]
]

function colorFor(value: number, _min: number, _max: number): string {
  const magnitude = Math.min(55, Math.max(5, Math.abs(value)))
  const t = 1 - (magnitude - 5) / 50
  let index = 0
  while (index < GRADIENT_STOPS.length - 2 && t > GRADIENT_STOPS[index + 1][0]) {
    index += 1
  }
  const [start, first] = GRADIENT_STOPS[index]
  const [end, second] = GRADIENT_STOPS[index + 1]
  const fraction = end === start ? 0 : (t - start) / (end - start)
  const rgb = first.map((channel, channelIndex) =>
    Math.round(channel + (second[channelIndex] - channel) * Math.min(1, Math.max(0, fraction)))
  )
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`
}

function binLabelFor(value: number): string {
  let index = 0
  while (index < BIN_EDGES.length && value >= BIN_EDGES[index]) {
    index += 1
  }
  return BIN_LABELS[index]
}

function onHover(event: MouseEvent) {
  const canvas = canvasRef.value
  if (!canvas || !hitView) return
  const rect = canvas.getBoundingClientRect()
  const px = event.clientX - rect.left
  const py = event.clientY - rect.top
  const { originX, originY, scale, xMin, xMax, yMax, fromRight, cell, nx, ny, values, mask } = hitView
  if (scale <= 0) return
  const x = fromRight ? xMax - (px - originX) / scale : xMin + (px - originX) / scale
  const y = yMax - (py - originY) / scale
  const col = Math.floor(x / cell)
  const row = Math.floor(y / cell)
  if (col < 0 || col >= nx || row < 0 || row >= ny || !mask?.[row]?.[col]) {
    hover.value = null
    return
  }
  const value = values[row][col]
  hover.value = {
    left: px + 14,
    top: py + 14,
    text: value === null ? '无数据（未覆盖）' : `${Number(value).toFixed(1)} dBm · ${binLabelFor(value)}`
  }
}

function syncSelection() {
  if (!props.measurements.length) {
    selectedId.value = ''
    preview.value = null
    return
  }
  if (!props.measurements.some((item) => item.id === selectedId.value)) {
    selectedId.value = props.measurements[0].id
  }
}

async function loadFloorplan(url: string | null) {
  if (!url) {
    floorplan.value = null
    return
  }
  const absolute = `${props.apiBase}${url}`
  if (floorplan.value && floorplan.value.src === absolute && floorplan.value.complete) {
    return
  }
  await new Promise<void>((resolve) => {
    const image = new Image()
    image.onload = () => {
      floorplan.value = image
      resolve()
    }
    image.onerror = () => {
      floorplan.value = null
      resolve()
    }
    image.src = absolute
  })
}

async function load() {
  if (!props.projectId || !selectedId.value) {
    preview.value = null
    render()
    return
  }
  const token = ++requestToken
  loading.value = true
  error.value = ''
  try {
    const query = new URLSearchParams({
      cell_size: String(cellSize.value),
      power: String(power.value),
      model: modelMode.value
    })
    const response = await fetch(
      `${props.apiBase}/api/projects/${props.projectId}/measurements/${selectedId.value}/preview?${query.toString()}`
    )
    const data = await response.json().catch(() => ({}))
    if (!response.ok) {
      throw new Error(data.detail || `请求失败：${response.status}`)
    }
    if (token !== requestToken) return
    preview.value = data
    await loadFloorplan(data.image?.url ?? null)
    await nextTick()
    render()
  } catch (err) {
    if (token !== requestToken) return
    preview.value = null
    error.value = err instanceof Error ? err.message : String(err)
    render()
  } finally {
    if (token === requestToken) loading.value = false
  }
}

function drawEmpty(ctx: CanvasRenderingContext2D, width: number, height: number, message: string) {
  ctx.fillStyle = '#9aa8b6'
  ctx.font = '12px "DM Sans", "Noto Sans SC", sans-serif'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(message, width / 2, height / 2)
}

function render() {
  const canvas = canvasRef.value
  const wrap = wrapRef.value
  if (!canvas || !wrap) return
  const dpr = window.devicePixelRatio || 1
  const width = Math.max(320, wrap.clientWidth)
  const height = width < 720 ? 430 : Math.min(720, Math.max(540, Math.round(width * 0.52)))
  canvas.width = Math.round(width * dpr)
  canvas.height = Math.round(height * dpr)
  canvas.style.height = `${height}px`
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, width, height)
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, width, height)

  const data = preview.value
  if (!data) {
    hitView = null
    drawEmpty(ctx, width, height, error.value || '选择批次后生成插值预览')
    return
  }

  const room = data.room
  const roomWidth: number = room.width_m
  const roomDepth: number = room.depth_m
  const pad = room.id === 'room1' ? 0.6 : 0.45
  const xMin = -pad
  const xMax = roomWidth + pad
  const yMin = -pad
  const yMax = roomDepth + pad

  const margin = { left: 58, right: 18, top: 16, bottom: 48 }
  const plotWidth = width - margin.left - margin.right
  const plotHeight = height - margin.top - margin.bottom
  const scale = Math.min(plotWidth / (xMax - xMin), plotHeight / (yMax - yMin))
  const originX = margin.left + (plotWidth - (xMax - xMin) * scale) / 2
  const originY = margin.top + (plotHeight - (yMax - yMin) * scale) / 2

  const fromRight = (room.x_from_right ?? true) !== mirrorX.value
  const sx = (x: number) => (fromRight ? originX + (xMax - x) * scale : originX + (x - xMin) * scale)
  const sy = (y: number) => originY + (yMax - y) * scale

  const roomLeft = Math.min(sx(0), sx(roomWidth))
  const roomRight = Math.max(sx(0), sx(roomWidth))
  const roomTop = Math.min(sy(0), sy(roomDepth))
  const roomBottom = Math.max(sy(0), sy(roomDepth))

  // Floor plan underneath the heat map, clipped to the room plus a small
  // margin so the drawing's dimension lines do not clutter the axes.
  const image = data.image
  if (image && floorplan.value) {
    const inner = image.inner
    const scaleX = (roomRight - roomLeft) / Math.max(1, inner.right - inner.left)
    const scaleY = (roomBottom - roomTop) / Math.max(1, inner.bottom - inner.top)
    const imageLeft = roomLeft - inner.left * scaleX
    const imageTop = roomTop - inner.top * scaleY
    const clip = 0.30 * scale
    ctx.save()
    ctx.beginPath()
    ctx.rect(roomLeft - clip, roomTop - clip, roomRight - roomLeft + clip * 2, roomBottom - roomTop + clip * 2)
    ctx.clip()
    ctx.globalAlpha = 0.92
    ctx.drawImage(
      floorplan.value,
      imageLeft,
      imageTop,
      image.image_width * scaleX,
      image.image_height * scaleY
    )
    ctx.restore()
    ctx.globalAlpha = 1
  }

  // Heat map cells (outside the room mask stays transparent).
  const grid = data.grid
  const cell: number = grid.cell_size_m
  hitView = {
    originX,
    originY,
    scale,
    xMin,
    xMax,
    yMin,
    yMax,
    fromRight,
    cell,
    nx: grid.nx,
    ny: grid.ny,
    values: grid.values,
    mask: grid.mask
  }
  const colorMin: number = data.color_scale.min_dbm
  const colorMax: number = data.color_scale.max_dbm
  ctx.globalAlpha = 0.72
  for (let row = 0; row < grid.ny; row += 1) {
    const values: Array<number | null> = grid.values[row]
    for (let col = 0; col < grid.nx; col += 1) {
      const value = values[col]
      if (value === null) continue
      const x0 = col * cell
      const x1 = x0 + cell
      const y0 = row * cell
      const y1 = y0 + cell
      const left = Math.min(sx(x0), sx(x1))
      const top = Math.min(sy(y0), sy(y1))
      ctx.fillStyle = colorFor(value, colorMin, colorMax)
      ctx.fillRect(left, top, Math.abs(sx(x1) - sx(x0)) + 0.6, Math.abs(sy(y1) - sy(y0)) + 0.6)
    }
  }
  ctx.globalAlpha = 1

  // Room outline.
  const outline: number[][] = room.outline
  ctx.beginPath()
  outline.forEach((point, index) => {
    const px = sx(point[0])
    const py = sy(point[1])
    if (index === 0) ctx.moveTo(px, py)
    else ctx.lineTo(px, py)
  })
  ctx.closePath()
  ctx.strokeStyle = '#25364a'
  ctx.lineWidth = 1.6
  ctx.stroke()

  // Axes and ticks.
  ctx.font = '10px "DM Sans", "Noto Sans SC", sans-serif'
  ctx.fillStyle = '#6b7d90'
  ctx.strokeStyle = '#c9d4de'
  ctx.lineWidth = 1
  const tickStep = roomWidth > 6 ? 2 : 1
  ctx.textAlign = 'center'
  ctx.textBaseline = 'top'
  for (let value = 0; value <= roomWidth + 0.001; value += tickStep) {
    const px = sx(value)
    ctx.beginPath()
    ctx.moveTo(px, roomBottom)
    ctx.lineTo(px, roomBottom + 6)
    ctx.stroke()
    ctx.fillText(String(value), px, roomBottom + 10)
  }
  ctx.textAlign = 'right'
  ctx.textBaseline = 'middle'
  for (let value = 0; value <= roomDepth + 0.001; value += tickStep) {
    const py = sy(value)
    ctx.beginPath()
    ctx.moveTo(roomLeft, py)
    ctx.lineTo(roomLeft - 6, py)
    ctx.stroke()
    ctx.fillText(String(value), roomLeft - 9, py)
  }

  ctx.fillStyle = '#4b6074'
  ctx.font = '11px "DM Sans", "Noto Sans SC", sans-serif'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'top'
  ctx.fillText(`X（m）· ${fromRight ? '自右墙起算（原点右下角）' : '自左墙起算'}`, (roomLeft + roomRight) / 2, roomBottom + 28)
  ctx.save()
  ctx.translate(Math.max(16, roomLeft - 42), (roomTop + roomBottom) / 2)
  ctx.rotate(-Math.PI / 2)
  ctx.textBaseline = 'middle'
  ctx.fillText('Y（m）· 自南墙起算', 0, 0)
  ctx.restore()

  // Measured points.
  const points: Array<{ x: number; y: number; rssi_dbm: number }> = data.points ?? []
  for (const point of points) {
    const px = sx(point.x)
    const py = sy(point.y)
    if (px < -20 || px > width + 20 || py < -20 || py > height + 20) continue
    ctx.beginPath()
    ctx.arc(px, py, 4.2, 0, Math.PI * 2)
    ctx.fillStyle = colorFor(point.rssi_dbm, colorMin, colorMax)
    ctx.fill()
    ctx.strokeStyle = '#ffffff'
    ctx.lineWidth = 1.2
    ctx.stroke()
  }

  // AP marker.
  const ap = data.measurement.ap
  const apX = sx(ap.x)
  const apY = sy(ap.y)
  ctx.beginPath()
  ctx.moveTo(apX, apY - 9)
  ctx.lineTo(apX + 8, apY + 6)
  ctx.lineTo(apX - 8, apY + 6)
  ctx.closePath()
  ctx.fillStyle = '#111827'
  ctx.fill()
  ctx.strokeStyle = '#ffffff'
  ctx.lineWidth = 1.4
  ctx.stroke()
  ctx.font = '600 11px "DM Sans", "Noto Sans SC", sans-serif'
  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'
  const apLabel = `AP (${ap.x}, ${ap.y})`
  ctx.lineWidth = 3
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)'
  ctx.strokeText(apLabel, apX + 12, apY + 2)
  ctx.fillStyle = '#111827'
  ctx.fillText(apLabel, apX + 12, apY + 2)
}

function requestRender() {
  window.requestAnimationFrame(() => render())
}

watch(
  () => props.projectId,
  () => {
    preview.value = null
    selectedId.value = ''
    syncSelection()
    if (!selectedId.value) render()
  }
)

watch(
  () => props.measurements,
  () => syncSelection()
)

watch([selectedId, cellSize, power, modelMode], () => load())
watch(mirrorX, () => requestRender())

onMounted(() => {
  syncSelection()
  if (wrapRef.value) {
    observer = new ResizeObserver(() => requestRender())
    observer.observe(wrapRef.value)
  }
  if (selectedId.value) load()
  else render()
})

onBeforeUnmount(() => {
  observer?.disconnect()
  observer = null
})
</script>

<template>
  <div class="heatmap">
    <div class="heatmap-controls">
      <div class="hm-field">
        <label>测量批次</label>
        <select v-model="selectedId" :disabled="!hasMeasurements">
          <option value="" disabled>{{ hasMeasurements ? '请选择批次' : '当前项目没有批次' }}</option>
          <option v-for="item in measurements" :key="item.id" :value="item.id">
            {{ item.file_name }} · {{ item.point_count }} 点
          </option>
        </select>
      </div>
      <div class="hm-field">
        <label>预测方式</label>
        <select v-model="modelMode">
          <option value="idw">IDW 插值（默认）</option>
          <option value="unet">U-Net 实验（跨房间未验证）</option>
        </select>
      </div>
      <div class="hm-field">
        <label>网格</label>
        <select v-model.number="cellSize">
          <option :value="0.2">0.2 m</option>
          <option :value="0.1">0.1 m</option>
          <option :value="0.05">0.05 m</option>
        </select>
      </div>
      <div class="hm-field">
        <label>IDW 幂</label>
        <select v-model.number="power" :disabled="modelMode === 'unet'">
          <option :value="2">2</option>
          <option :value="3">3</option>
          <option :value="4">4</option>
        </select>
      </div>
      <label class="hm-check">
        <input v-model="mirrorX" type="checkbox" />
        X 轴镜像（核对左右方向）
      </label>
    </div>

    <div ref="wrapRef" class="heatmap-canvas-wrap">
      <canvas ref="canvasRef" @mousemove="onHover" @mouseleave="hover = null"></canvas>
      <div v-if="hover" class="hm-tooltip" :style="{ left: `${hover.left}px`, top: `${hover.top}px` }">
        {{ hover.text }}
      </div>
      <div v-if="loading" class="hm-overlay">生成插值预览…</div>
      <div v-else-if="error" class="hm-overlay hm-error">{{ error }}</div>
      <div v-else-if="!preview" class="hm-overlay">选择批次后生成插值预览</div>
    </div>

    <div class="heatmap-legend">
      <span class="hm-legend-title">RSSI（|dBm| 渐变）</span>
      <span class="hm-gradient-wrap">
        <span class="hm-gradient"></span>
        <span class="hm-gradient-labels">
          <i v-for="(label, index) in BIN_LABELS" :key="label">{{ label }}</i>
        </span>
      </span>
      <span class="hm-key"><i class="dot"></i>实测点</span>
      <span class="hm-key"><i class="tri"></i>AP</span>
      <span class="hm-key"><i class="line"></i>房间边界（外不着色）</span>
      <span v-if="preview" class="hm-method">{{ preview.room.name }} · {{ preview.method_label }}</span>
    </div>

    <p class="heatmap-note">
      <strong>{{ preview?.is_model_prediction ? 'U-Net 实验预测' : 'IDW 插值预览' }}</strong>
      {{ preview?.is_model_prediction
        ? '模型只在合成 + L 形、3–8 点场景上训练，跨房间/换 AP 未验证；仅作实验对照。'
        : '使用当前批次全部实测点做反距离加权插值，仅用于检查坐标、AP 与数据分布；房间外不着色。' }}
      <template v-if="preview?.model_input">
        （本次输入 {{ preview.model_input.used }}/{{ preview.model_input.max_points }} 个点）
      </template>
      <template v-if="preview?.image?.confidence?.startsWith('auto fallback')">
        <br />当前底图为“自动铺满”，未精确标定；请到 06 面板框选房间，热力图才会与户型图对齐。
      </template>
      颜色按 |RSSI| 连续渐变，五档仅作图例刻度；0–15 dB 最强，≥45 dB 最弱；格子与实测点的连续 dBm 仍保留，悬停可查看。
      若热力图与户型图左右相反，请勾选「X 轴镜像」。
    </p>
  </div>
</template>
