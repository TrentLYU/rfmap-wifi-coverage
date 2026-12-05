const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

async function request(path: string, options: RequestInit = {}) {
  const response = await fetch(`${API_BASE}${path}`, options)
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(data.detail || `请求失败：${response.status}`)
  }
  return data
}

export const api = {
  base: API_BASE,
  health: () => request('/api/health'),
  projects: () => request('/api/projects'),
  createProject: (name: string, roomId: string = 'room1') =>
    request('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, room_id: roomId })
    }),
  uploadFloorplan: (projectId: string, file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request(`/api/projects/${projectId}/floorplan`, {
      method: 'POST',
      body: form
    })
  },
  uploadMeasurement: (
    projectId: string,
    file: File,
    apX: number,
    apY: number,
    frequency: number
  ) => {
    const form = new FormData()
    form.append('file', file)
    form.append('ap_x', String(apX))
    form.append('ap_y', String(apY))
    form.append('frequency_ghz', String(frequency))
    return request(`/api/projects/${projectId}/measurements`, {
      method: 'POST',
      body: form
    })
  },
  measurements: (projectId: string) =>
    request(`/api/projects/${projectId}/measurements`),
  deleteProject: (projectId: string) =>
    request(`/api/projects/${projectId}`, { method: 'DELETE' }),
  deleteMeasurement: (projectId: string, measurementId: string) =>
    request(`/api/projects/${projectId}/measurements/${measurementId}`, { method: 'DELETE' }),
  predict: (projectId: string) =>
    request(`/api/projects/${projectId}/predict`, { method: 'POST' })
}
