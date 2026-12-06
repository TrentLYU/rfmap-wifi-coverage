<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { ElMessageBox } from 'element-plus'

type ImageBox = { left: number; top: number; right: number; bottom: number }
type Point = [number, number]

const props = defineProps<{
  projectId: string
  floorplanUrl: string
  apiBase: string
  roomPreset?: string
}>()

const emit = defineEmits<{ (e: 'saved'): void }>()

const presetName = computed(() => (props.roomPreset === 'room2' ? '户型2' : '户型1'))
const presetLabel = computed(() =>
  props.roomPreset === 'room2' ? '户型2（长 3.61 × 宽 5.74 m）' : '户型1（长 12.643 × 宽 11.737 m）'
)

const width = ref<number | null>(null)
const depth = ref<number | null>(null)
const fromRight = ref(true)
const configured = ref(false)
const savedConfig = ref<any>(null)
const selecting = ref(false)
const saving = ref(false)
const status = ref('')
const error = ref('')
const canvasRef = ref<HTMLCanvasElement | null>(null)
const wrapRef = ref<HTMLDivElement | null>(null)
const image = ref<HTMLImageElement | null>(null)
const pointA = ref<Point | null>(null)
const pointB = ref<Point | null>(null)
const cssWidth = ref(900)
const CANVAS_HEIGHT = 430
let view = { scale: 1, offsetX: 0, offsetY: 0 }

const box = computed<ImageBox | null>(() => {
  const a = pointA.value
  const b = pointB.value
  if (!a || !b) return null
  const left = Math.min(a[0], b[0])
  const right = Math.max(a[0], b[0])
  const top = Math.min(a[1], b[1])
  const bottom = Math.max(a[1], b[1])
  if (right - left < 20 || bottom - top < 20) return null
  return {
    left: Math.round(left * 100) / 100,
    top: Math.round(top * 100) / 100,
    right: Math.round(right * 100) / 100,
    bottom: Math.round(bottom * 100) / 100
  }
})

async function loadConfig() {
  error.value = ''
  status.value = ''
  if (!props.projectId) {
    configured.value = false
    savedConfig.value = null
    width.value = null
    depth.value = null
    return
  }
  try {
    const response = await fetch(`${props.apiBase}/api/projects/${props.projectId}/room`)
    if (!response.ok) throw new Error(`读取标定失败：${response.status}`)
    const data = await response.json()
    if (data.configured && data.config) {
      configured.value = true
      savedConfig.value = data.config
      width.value = Number(data.config.width_m)
      depth.value = Number(data.config.depth_m)
      fromRight.value = Boolean(data.config.x_from_right)
      const imageBox = data.config.image_box
      if (imageBox) {
        pointA.value = [imageBox.left, imageBox.top]
        pointB.value = [imageBox.right, imageBox.bottom]
      } else {
        pointA.value = null
        pointB.value = null
      }
    } else {
      configured.value = false
      savedConfig.value = null
      width.value = null
      depth.value = null
      pointA.value = null
      pointB.value = null
    }
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
}

async function loadImage() {
  if (!props.floorplanUrl) {
    image.value = null
    return
  }
  if (image.value && image.value.src === props.floorplanUrl && image.value.complete) {
    return
  }
  await new Promise<void>((resolve) => {
    const element = new Image()
    element.onload = () => {
      image.value = element
      resolve()
    }
    element.onerror = () => {
      image.value = null
      resolve()
    }
    element.src = props.floorplanUrl
  })
}

function draw() {
  const canvas = canvasRef.value
  const wrap = wrapRef.value
  if (!canvas || !wrap) return
  const dpr = window.devicePixelRatio || 1
  const cssW = Math.max(360, wrap.clientWidth)
  const cssH = CANVAS_HEIGHT
  cssWidth.value = cssW
  canvas.width = Math.round(cssW * dpr)
  canvas.height = Math.round(cssH * dpr)
  canvas.style.height = `${cssH}px`
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, cssW, cssH)
  ctx.fillStyle = '#f8fafc'
  ctx.fillRect(0, 0, cssW, cssH)

  const source = image.value
  if (!source) {
    ctx.fillStyle = '#9aa8b6'
    ctx.font = '12px "DM Sans", "Noto Sans SC", sans-serif'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText('请先上传户型图', cssW / 2, cssH / 2)
    return
  }

  const scale = Math.min((cssW - 40) / source.width, (cssH - 40) / source.height)
  const drawW = source.width * scale
  const drawH = source.height * scale
  const offsetX = (cssW - drawW) / 2
  const offsetY = (cssH - drawH) / 2
  view = { scale, offsetX, offsetY }
  ctx.drawImage(source, offsetX, offsetY, drawW, drawH)

  const a = pointA.value
  const b = pointB.value
  if (a && b) {
    const left = Math.min(a[0], b[0])
    const right = Math.max(a[0], b[0])
    const top = Math.min(a[1], b[1])
    const bottom = Math.max(a[1], b[1])
    const sx = offsetX + left * scale
    const sy = offsetY + top * scale
    const sw = (right - left) * scale
    const sh = (bottom - top) * scale
    ctx.fillStyle = 'rgba(35, 97, 138, 0.14)'
    ctx.fillRect(sx, sy, sw, sh)
    ctx.strokeStyle = '#23618a'
    ctx.lineWidth = 2
    ctx.strokeRect(sx, sy, sw, sh)
  }

  for (const point of [a, b]) {
    if (!point) continue
    const px = offsetX + point[0] * scale
    const py = offsetY + point[1] * scale
    ctx.beginPath()
    ctx.arc(px, py, 5, 0, Math.PI * 2)
    ctx.fillStyle = '#e4572e'
    ctx.fill()
    ctx.strokeStyle = '#ffffff'
    ctx.lineWidth = 2
    ctx.stroke()
  }

  ctx.fillStyle = '#50677d'
  ctx.font = '11px "DM Sans", "Noto Sans SC", sans-serif'
  ctx.textAlign = 'left'
  ctx.textBaseline = 'top'
  ctx.fillText(
    pointA.value && pointB.value ? '已框选：可继续点击重新选择' : '请在图上点击房间的两个对角内角',
    12,
    12
  )
}

async function openCanvas() {
  if (!props.floorplanUrl) {
    error.value = '请先上传户型图，再进行框选。'
    return
  }
  error.value = ''
  status.value = ''
  selecting.value = true
  await nextTick()
  await loadImage()
  draw()
}

function handleClick(event: MouseEvent) {
  const canvas = canvasRef.value
  if (!canvas || !image.value) return
  const rect = canvas.getBoundingClientRect()
  const cssX = ((event.clientX - rect.left) / rect.width) * cssWidth.value
  const cssY = ((event.clientY - rect.top) / rect.height) * CANVAS_HEIGHT
  const px = (cssX - view.offsetX) / view.scale
  const py = (cssY - view.offsetY) / view.scale
  const clampedX = Math.max(0, Math.min(image.value.width, px))
  const clampedY = Math.max(0, Math.min(image.value.height, py))
  if (pointA.value && pointB.value) {
    pointA.value = [clampedX, clampedY]
    pointB.value = null
  } else if (!pointA.value) {
    pointA.value = [clampedX, clampedY]
  } else {
    pointB.value = [clampedX, clampedY]
  }
  draw()
}

async function save() {
  error.value = ''
  status.value = ''
  if (!props.projectId) {
    error.value = '请先选择项目。'
    return
  }
  if (!width.value || !depth.value) {
    error.value = '请先填写房间的长和宽（米）。'
    return
  }
  if (width.value < 0.5 || width.value > 100 || depth.value < 0.5 || depth.value > 100) {
    error.value = '房间长、宽必须在 0.5–100 m 之间。'
    return
  }
  if (selecting.value && pointA.value && !pointB.value) {
    error.value = '已点一个角，请再点对角；或清除后保存不带底图的标定。'
    return
  }
  saving.value = true
  try {
    const payload = {
      width_m: width.value,
      depth_m: depth.value,
      x_from_right: fromRight.value,
      image_box: box.value
    }
    const response = await fetch(`${props.apiBase}/api/projects/${props.projectId}/room`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    })
    const data = await response.json().catch(() => ({}))
    if (!response.ok) throw new Error(data.detail || `保存失败：${response.status}`)
    configured.value = true
    savedConfig.value = data.config
    selecting.value = false
    status.value = box.value
      ? '标定已保存，热力图会按这个框叠加到户型图上。'
      : '标定已保存（未框选图片，热力图只显示几何网格）。'
    emit('saved')
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    saving.value = false
  }
}

async function clearCalibration() {
  if (!props.projectId) return
  try {
    await ElMessageBox.confirm(
      `清除后，这个项目的预览会回退到内置${presetLabel.value}。确定继续吗？`,
      '清除房间标定',
      { type: 'warning', confirmButtonText: '清除', cancelButtonText: '取消', confirmButtonClass: 'el-button--danger' }
    )
  } catch {
    return
  }
  try {
    const response = await fetch(`${props.apiBase}/api/projects/${props.projectId}/room`, {
      method: 'DELETE'
    })
    const data = await response.json().catch(() => ({}))
    if (!response.ok) throw new Error(data.detail || `清除失败：${response.status}`)
    configured.value = false
    savedConfig.value = null
    width.value = null
    depth.value = null
    pointA.value = null
    pointB.value = null
    selecting.value = false
    error.value = ''
    status.value = `标定已清除，预览回退到内置${presetLabel.value}。`
    emit('saved')
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
}

function onResize() {
  if (selecting.value) draw()
}

watch(() => props.projectId, () => {
  selecting.value = false
  loadConfig()
})

watch(() => props.floorplanUrl, () => {
  image.value = null
  pointA.value = null
  pointB.value = null
  if (selecting.value) {
    nextTick(() => openCanvas())
  }
})

onMounted(() => {
  loadConfig()
  window.addEventListener('resize', onResize)
})

onBeforeUnmount(() => {
  window.removeEventListener('resize', onResize)
})
</script>

<template>
  <div class="calibration">
    <div class="calibration-fields">
      <div class="hm-field">
        <label title="长 = 图上左右方向的墙内净尺寸">房间长（m，左右方向）</label>
        <input v-model.number="width" type="number" step="0.01" min="0.5" placeholder="图上左右方向的净尺寸" />
      </div>
      <div class="hm-field">
        <label title="宽 = 图上上下方向的墙内净尺寸">房间宽（m，上下方向）</label>
        <input v-model.number="depth" type="number" step="0.01" min="0.5" placeholder="图上上下方向的净尺寸" />
      </div>
      <div class="hm-field">
        <label>X 轴方向</label>
        <select v-model="fromRight" title="X 从哪面墙开始量；Y 始终从下（南）墙向上">
          <option :value="true">自右墙起算（原点右下角）</option>
          <option :value="false">自左墙起算（原点左下角）</option>
        </select>
      </div>
    </div>

    <div class="calibration-actions">
      <button class="secondary-btn" :disabled="!floorplanUrl" @click="openCanvas">
        {{ selecting ? '重新框选' : '在户型图上框选房间' }}
      </button>
      <button class="primary-btn" :disabled="saving" @click="save">
        {{ saving ? '保存中…' : '保存标定' }}
      </button>
      <button v-if="configured" class="danger-btn" @click="clearCalibration">清除标定</button>
      <span v-if="!floorplanUrl" class="calibration-hint">请先在「户型图片」里上传图片</span>
    </div>

    <div v-if="selecting" ref="wrapRef" class="calibration-canvas-wrap">
      <canvas ref="canvasRef" @click="handleClick"></canvas>
    </div>

    <p class="calibration-hint">
      在图上依次点击房间的<b>两个对角内角</b>（左上 + 右下），框内区域会映射到
      {{ width || '长' }} × {{ depth || '宽' }} m；长、宽都填墙内净尺寸（不含墙厚）。不框选也能保存，但不会叠加底图。
    </p>

    <div v-if="configured && savedConfig" class="calibration-current">
      已标定：<b>长 {{ savedConfig.width_m }} × 宽 {{ savedConfig.depth_m }} m</b>
      · X {{ savedConfig.x_from_right ? '自右墙' : '自左墙' }}
      <span v-if="savedConfig.image_box">
        · 图片框 ({{ savedConfig.image_box.left }}, {{ savedConfig.image_box.top }})–({{ savedConfig.image_box.right }}, {{ savedConfig.image_box.bottom }})
      </span>
      <span v-else>· 未框选图片（不叠加底图）</span>
    </div>
    <div v-else class="calibration-current muted">
      尚未标定：热力图当前使用内置{{ presetLabel }}。换新户型图后请在这里填写尺寸并框选。
    </div>

    <div v-if="error" class="error-note">{{ error }}</div>
    <div v-if="status" class="file-note">{{ status }}</div>
  </div>
</template>
