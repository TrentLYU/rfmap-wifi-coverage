<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { api } from './api'
import HeatmapPreview from './components/HeatmapPreview.vue'
import RoomCalibration from './components/RoomCalibration.vue'

type Project = {
  id: string
  name: string
  created_at: string
  floorplan_path?: string | null
  measurement_count?: number
  room_id?: string
}

type RssiPoint = { x: number; y: number; rssi_dbm: number }

const apiOnline = ref(false)
const projects = ref<Project[]>([])
const projectName = ref('户型1实验')
const newProjectRoom = ref('room1')
const currentProjectId = ref('')
const floorplanUrl = ref('')
const floorplanName = ref('')
const rssiFile = ref<File | null>(null)
const floorplanFile = ref<File | null>(null)
const apX = ref(0.9)
const apY = ref(6)
const frequency = ref(2.4)
const creating = ref(false)
const uploadingFloorplan = ref(false)
const uploadingRssi = ref(false)
const latestResult = ref<any>(null)
const points = ref<RssiPoint[]>([])
const history = ref<any[]>([])
const errorMessage = ref('')
const configVersion = ref(0)

const currentProject = computed(() =>
  projects.value.find(p => p.id === currentProjectId.value)
)

async function refresh() {
  try {
    const [health, list] = await Promise.all([api.health(), api.projects()])
    apiOnline.value = health.status === 'ok'
    projects.value = list
    if (!currentProjectId.value && list.length) {
      selectProject(list[0].id)
    }
  } catch {
    apiOnline.value = false
  }
}

async function createProject() {
  if (!projectName.value.trim()) {
    ElMessage.warning('请先输入项目名称')
    return
  }
  creating.value = true
  try {
    const result = await api.createProject(projectName.value.trim(), newProjectRoom.value)
    await refresh()
    selectProject(result.id)
    ElMessage.success('项目创建成功')
  } catch (error: any) {
    ElMessage.error(error.message)
  } finally {
    creating.value = false
  }
}

async function selectProject(id: string) {
  currentProjectId.value = id
  latestResult.value = null
  points.value = []
  const project = projects.value.find(p => p.id === id)
  floorplanUrl.value = project?.floorplan_path ? `${api.base}${project.floorplan_path}` : ''
  floorplanName.value = ''
  try {
    history.value = await api.measurements(id)
  } catch {
    history.value = []
  }
}

function onFloorplanChange(event: Event) {
  const target = event.target as HTMLInputElement
  floorplanFile.value = target.files?.[0] || null
}

function onRssiChange(event: Event) {
  const target = event.target as HTMLInputElement
  rssiFile.value = target.files?.[0] || null
}

async function uploadFloorplan() {
  if (!currentProjectId.value) {
    ElMessage.warning('请先创建或选择项目')
    return
  }
  if (!floorplanFile.value) {
    ElMessage.warning('请选择户型图片')
    return
  }
  uploadingFloorplan.value = true
  try {
    const result = await api.uploadFloorplan(currentProjectId.value, floorplanFile.value)
    floorplanUrl.value = `${api.base}${result.floorplan_url}`
    floorplanName.value = result.file_name
    await refresh()
    configVersion.value += 1
    ElMessage.success('户型图片上传成功')
  } catch (error: any) {
    ElMessage.error(error.message)
  } finally {
    uploadingFloorplan.value = false
  }
}

async function uploadRssi() {
  if (!currentProjectId.value) {
    ElMessage.warning('请先创建或选择项目')
    return
  }
  if (!rssiFile.value) {
    ElMessage.warning('请选择 RSSI CSV 或 Excel 文件')
    return
  }
  uploadingRssi.value = true
  errorMessage.value = ''
  try {
    const result = await api.uploadMeasurement(
      currentProjectId.value,
      rssiFile.value,
      apX.value,
      apY.value,
      frequency.value
    )
    latestResult.value = result
    points.value = result.preview
    history.value = await api.measurements(currentProjectId.value)
    await refresh()
    ElMessage.success(`成功导入 ${result.point_count} 个 RSSI 测量点`)
  } catch (error: any) {
    errorMessage.value = error.message
    ElMessage.error(error.message)
  } finally {
    uploadingRssi.value = false
  }
}

async function deleteMeasurement(item: any) {
  if (!currentProjectId.value) return
  try {
    await ElMessageBox.confirm(
      `确定删除批次「${item.file_name}」吗？该批次的 ${item.point_count ?? ''} 个测量点和原始文件会一起删除，且不可恢复。`,
      '删除测量批次',
      { type: 'warning', confirmButtonText: '删除', cancelButtonText: '取消', confirmButtonClass: 'el-button--danger' }
    )
  } catch {
    return
  }
  try {
    await api.deleteMeasurement(currentProjectId.value, item.id)
    if (latestResult.value?.measurement_id === item.id) {
      latestResult.value = null
      points.value = []
    }
    history.value = await api.measurements(currentProjectId.value)
    await refresh()
    ElMessage.success('批次已删除')
  } catch (error: any) {
    ElMessage.error(error.message)
  }
}

async function deleteCurrentProject() {
  if (!currentProjectId.value) return
  const name = currentProject.value?.name ?? ''
  try {
    await ElMessageBox.confirm(
      `确定删除项目「${name}」吗？项目下的所有测量批次、上传文件都会一起删除，且不可恢复。`,
      '删除实验项目',
      { type: 'warning', confirmButtonText: '删除', cancelButtonText: '取消', confirmButtonClass: 'el-button--danger' }
    )
  } catch {
    return
  }
  try {
    await api.deleteProject(currentProjectId.value)
    ElMessage.success('项目已删除')
    currentProjectId.value = ''
    floorplanUrl.value = ''
    floorplanName.value = ''
    history.value = []
    latestResult.value = null
    points.value = []
    errorMessage.value = ''
    await refresh()
  } catch (error: any) {
    ElMessage.error(error.message)
  }
}

function openUnetPreview() {
  if (!currentProjectId.value) {
    ElMessage.warning('请先选择项目')
    return
  }
  const url = new URL(window.location.href)
  url.searchParams.set('model', 'unet')
  url.hash = 'heatmap-panel'
  window.location.href = url.toString()
}

onMounted(refresh)
</script>

<template>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-icon">⌁</div>
        <div>
          <strong>WiFiMap</strong>
          <span>RESEARCH EDITION</span>
        </div>
      </div>

      <div class="nav-label">工作空间</div>
      <div class="nav-item active"><span>▦</span> 实验工作台</div>
      <div class="nav-item"><span>⌂</span> 户型与测量</div>
      <div class="nav-item"><span>◈</span> 热力图分析 <small>待接入</small></div>
      <div class="nav-item"><span>▤</span> 模型与实验 <small>待接入</small></div>

      <div class="sidebar-bottom">
        <div class="api-status">
          <i :class="{ online: apiOnline }"></i>
          <span>{{ apiOnline ? 'API 服务已连接' : 'API 服务未连接' }}</span>
        </div>
        <span class="version">WiFiMap MVP · v0.1.0</span>
      </div>
    </aside>

    <main class="main">
      <header class="topbar">
        <div>
          <div class="eyebrow">INDOOR SIGNAL RESEARCH PLATFORM</div>
          <h1>实验工作台</h1>
          <p>管理户型、AP 位置与 RSSI 测量数据，为 U-Net 推理准备输入。</p>
        </div>
        <div class="top-status"><span></span> Research Workspace</div>
      </header>

      <section class="stats-grid">
        <div class="stat-card">
          <span>实验项目</span>
          <strong>{{ projects.length }}</strong>
          <small>已保存项目</small>
        </div>
        <div class="stat-card">
          <span>测量批次</span>
          <strong>{{ history.length }}</strong>
          <small>当前项目</small>
        </div>
        <div class="stat-card">
          <span>RSSI 有效点</span>
          <strong>{{ latestResult?.point_count ?? '—' }}</strong>
          <small>最近一次导入</small>
        </div>
        <div class="stat-card model-card">
          <span>U-Net 模型</span>
          <strong>已接入（实验）</strong>
          <small>v2_fusion · 可选模式</small>
        </div>
      </section>

      <section class="content-grid">
        <div class="panel project-panel">
          <div class="panel-heading">
            <div>
              <div class="section-kicker">01 / PROJECT</div>
              <h2>实验项目</h2>
            </div>
            <span class="pill">{{ projects.length }} PROJECTS</span>
          </div>

          <label class="field-label">新建项目名称</label>
          <div class="inline-form">
            <input v-model="projectName" placeholder="例如：户型1 - AP测试" />
            <select v-model="newProjectRoom" title="项目使用的户型">
              <option value="room1">户型1</option>
              <option value="room2">户型2</option>
            </select>
            <button class="primary-btn" :disabled="creating" @click="createProject">
              {{ creating ? '创建中…' : '＋ 创建项目' }}
            </button>
          </div>

          <label class="field-label">选择当前项目</label>
          <select :value="currentProjectId" @change="selectProject(($event.target as HTMLSelectElement).value)">
            <option value="" disabled>请选择项目</option>
            <option v-for="project in projects" :key="project.id" :value="project.id">
              {{ project.name }}
            </option>
          </select>

          <div v-if="currentProject" class="selected-project">
            <div class="project-avatar">⌂</div>
            <div>
              <strong>{{ currentProject.name }}</strong>
              <small>ID: {{ currentProject.id }}</small>
            </div>
            <span class="project-state">已保存</span>
            <button class="project-delete" title="删除当前项目" @click="deleteCurrentProject">删除项目</button>
          </div>
          <div v-else class="empty-state">还没有项目，请先创建一个实验项目。</div>
        </div>

        <div class="panel floorplan-panel">
          <div class="panel-heading">
            <div>
              <div class="section-kicker">02 / FLOOR PLAN</div>
              <h2>户型图片</h2>
            </div>
            <span class="pill">PNG / JPG / WEBP</span>
          </div>
          <div class="floorplan-preview" :class="{ 'has-image': floorplanUrl }">
            <img v-if="floorplanUrl" :src="floorplanUrl" alt="户型预览" />
            <div v-else class="upload-placeholder">
              <div class="upload-symbol">＋</div>
              <strong>上传户型图</strong>
              <span>选择房间平面图作为实验参考</span>
            </div>
          </div>
          <div class="upload-row">
            <input type="file" accept=".png,.jpg,.jpeg,.webp" @change="onFloorplanChange" />
            <button class="secondary-btn" :disabled="uploadingFloorplan" @click="uploadFloorplan">
              {{ uploadingFloorplan ? '上传中…' : '上传户型图' }}
            </button>
          </div>
          <div v-if="floorplanName" class="file-note">已上传：{{ floorplanName }}</div>
        </div>
      </section>

      <section class="panel data-panel">
        <div class="panel-heading">
          <div>
            <div class="section-kicker">03 / RSSI MEASUREMENTS</div>
            <h2>导入 RSSI 测量数据</h2>
            <p>支持 Excel 矩阵格式和 x_m、y_m、rssi_dbm 长表格式。</p>
          </div>
          <span class="pill blue-pill">2.4 GHz READY</span>
        </div>

        <div class="measurement-form">
          <div class="form-field">
            <label>AP X 坐标（m）</label>
            <input v-model.number="apX" type="number" step="0.01" />
          </div>
          <div class="form-field">
            <label>AP Y 坐标（m）</label>
            <input v-model.number="apY" type="number" step="0.01" />
          </div>
          <div class="form-field">
            <label>频率（GHz）</label>
            <input v-model.number="frequency" type="number" step="0.1" />
          </div>
        </div>

        <div class="file-import">
          <div class="file-info">
            <div class="file-icon">XLS</div>
            <div>
              <strong>{{ rssiFile?.name || '选择 RSSI 数据文件' }}</strong>
              <small>CSV、XLSX、XLS · 正数自动转负，空白保留为空</small>
            </div>
          </div>
          <div class="file-actions">
            <input type="file" accept=".csv,.xlsx,.xls,.xlsm" @change="onRssiChange" />
            <button class="primary-btn" :disabled="uploadingRssi" @click="uploadRssi">
              {{ uploadingRssi ? '解析中…' : '导入并解析' }}
            </button>
          </div>
        </div>

        <div v-if="errorMessage" class="error-note">{{ errorMessage }}</div>

        <div v-if="latestResult" class="result-summary">
          <div><span>有效测量点</span><strong>{{ latestResult.point_count }}</strong></div>
          <div><span>RSSI 最小值</span><strong>{{ latestResult.rssi_min }} dBm</strong></div>
          <div><span>RSSI 最大值</span><strong>{{ latestResult.rssi_max }} dBm</strong></div>
          <div><span>数据格式</span><strong>{{ latestResult.source_format }}</strong></div>
        </div>

        <div v-if="points.length" class="table-wrap">
          <div class="table-title">测量点预览 <span>最多显示前 100 个有效点</span></div>
          <table>
            <thead><tr><th>#</th><th>X (m)</th><th>Y (m)</th><th>RSSI (dBm)</th></tr></thead>
            <tbody>
              <tr v-for="(point, index) in points" :key="index">
                <td>{{ index + 1 }}</td>
                <td>{{ point.x }}</td>
                <td>{{ point.y }}</td>
                <td class="rssi-value">{{ point.rssi_dbm }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="bottom-grid">
        <div class="panel history-panel">
          <div class="panel-heading">
            <div>
              <div class="section-kicker">04 / HISTORY</div>
              <h2>测量批次</h2>
            </div>
          </div>
          <div v-if="history.length" class="history-list">
            <div v-for="item in history" :key="item.id" class="history-item">
              <div class="history-dot"></div>
              <div class="history-main">
                <strong>{{ item.file_name }}</strong>
                <small>AP ({{ item.ap_x }}, {{ item.ap_y }}) · {{ item.frequency_ghz }} GHz</small>
              </div>
              <div class="history-count">{{ item.point_count }} 点</div>
              <button class="history-delete" title="删除该批次" @click="deleteMeasurement(item)">×</button>
            </div>
          </div>
          <div v-else class="empty-state">当前项目还没有导入测量数据。</div>
        </div>

        <div class="panel model-panel">
          <div class="panel-heading">
            <div>
              <div class="section-kicker">05 / MODEL INFERENCE</div>
              <h2>U-Net 实验推理</h2>
            </div>
            <span class="pill blue-pill">MODEL ONLINE · EXPERIMENT</span>
          </div>
          <p>U-Net v2 已接入热力图预览：在 07 面板选择“U-Net 实验”即可。默认仍是 IDW；跨房间/换 AP 未验证。</p>
          <div class="model-placeholder">
            <div class="model-icon">◈</div>
            <strong>U-Net v2 已接入（实验）</strong>
            <span>9 通道 · 最多 8 个输入点 · 跨房间未验证</span>
          </div>
          <button class="primary-btn full-btn" :disabled="!currentProjectId" @click="openUnetPreview">
            打开 U-Net 实验预览
          </button>
        </div>
      </section>

      <section class="panel calibration-panel">
        <div class="panel-heading">
          <div>
            <div class="section-kicker">06 / ROOM CALIBRATION</div>
            <h2>房间与坐标标定</h2>
            <p>填写图上标注的长、宽（左右为长、上下为宽），框选房间的两个对角内角，建立“图片像素 ↔ 米”的对应关系。</p>
          </div>
          <span class="pill blue-pill">每个项目独立</span>
        </div>
        <RoomCalibration
          :project-id="currentProjectId"
          :floorplan-url="floorplanUrl"
          :api-base="api.base"
          :room-preset="currentProject?.room_id ?? 'room1'"
          @saved="configVersion += 1"
        />
      </section>

      <section class="panel heatmap-panel" id="heatmap-panel">
        <div class="panel-heading">
          <div>
            <div class="section-kicker">07 / HEATMAP PREVIEW</div>
            <h2>RSSI 热力图</h2>
            <p>默认 IDW 插值；可切换 U-Net 实验预测。两者都叠加到户型图，用于核对坐标、AP 与数据分布。</p>
          </div>
          <span class="pill blue-pill">IDW / U-Net 实验</span>
        </div>
        <HeatmapPreview
          :key="`${currentProjectId}-${configVersion}`"
          :project-id="currentProjectId"
          :measurements="history"
          :api-base="api.base"
        />
      </section>

      <footer>WiFiMap Research Edition · RSSI data preparation MVP</footer>
    </main>
  </div>
</template>
