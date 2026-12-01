
import React, { useEffect, useMemo, useRef, useState } from 'react'
import axios from 'axios'
import {
  Stage,
  Layer,
  Group,
  Image as KonvaImage,
  Rect,
  Text,
  Line,
  Circle
} from 'react-konva'
import {
  Upload,
  Plus,
  Sparkles,
  MousePointer2,
  Square,
  Pentagon,
  Undo2,
  Redo2,
  ZoomIn,
  ZoomOut,
  Download,
  BarChart3,
  Trash2,
  Check,
  X,
  Hand,
  Clock
} from 'lucide-react'
import './App.css'

const API = 'http://127.0.0.1:8001'
const api = axios.create({ baseURL: API })


// --------------------------------------------------
// HELPERS
// --------------------------------------------------

function formatDuration(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0))
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const secs = total % 60

  if (hours > 0) {
    return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
  }

  return `${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
}


function getPolygonPoints(annotation) {
  return Array.isArray(annotation.points) ? annotation.points : []
}


function normalizeAnnotation(row, labels) {
  let points = row.points

  if (typeof points === 'string') {
    try {
      points = JSON.parse(points)
    } catch {
      points = []
    }
  }

  const polygon = Array.isArray(points) && points.length >= 3
  const label = labels.find(item => item.name === row.label_name)

  return {
    ...row,
    label_id: label?.id ?? null,
    annotation_type: polygon ? 'polygon' : 'bbox',
    coordinates: polygon
      ? { points }
      : {
          x: Number(row.x || 0),
          y: Number(row.y || 0),
          width: Number(row.width || 0),
          height: Number(row.height || 0)
        },
    status: row.status || 'accepted',
    confidence: row.confidence ?? null
  }
}


function annotationToBackend(annotation, labels) {
  const label = labels.find(item => item.id === annotation.label_id)
  const coordinates = annotation.coordinates || {}

  if (annotation.annotation_type === 'polygon') {
    const points = coordinates.points || []

    const xs = points.map(point => Number(point[0]))
    const ys = points.map(point => Number(point[1]))

    return {
      label_name: label?.name || annotation.label_name || 'Object',
      x: Math.min(...xs),
      y: Math.min(...ys),
      width: Math.max(...xs) - Math.min(...xs),
      height: Math.max(...ys) - Math.min(...ys),
      points,
      source: annotation.source || 'manual',
      annotation_mode: annotation.annotation_mode || 'manual',
      confidence: annotation.confidence ?? null
    }
  }

  return {
    label_name: label?.name || annotation.label_name || 'Object',
    x: Number(coordinates.x || 0),
    y: Number(coordinates.y || 0),
    width: Number(coordinates.width || 0),
    height: Number(coordinates.height || 0),
    points: null,
    source: annotation.source || 'manual',
    annotation_mode: annotation.annotation_mode || 'manual',
    confidence: annotation.confidence ?? null
  }
}


// --------------------------------------------------
// IMAGE LOADING
// --------------------------------------------------

function useLoadedImage(url) {
  const [loadedImage, setLoadedImage] = useState(null)

  useEffect(() => {
    if (!url) {
      setLoadedImage(null)
      return
    }

    let objectUrl = null
    let cancelled = false

    fetch(url)
      .then(response => {
        if (!response.ok) throw new Error('Could not load image')
        return response.blob()
      })
      .then(blob => {
        if (cancelled) return

        objectUrl = URL.createObjectURL(blob)
        const img = new window.Image()

        img.onload = () => {
          if (!cancelled) setLoadedImage(img)
        }

        img.onerror = () => {
          if (!cancelled) setLoadedImage(null)
        }

        img.src = objectUrl
      })
      .catch(error => {
        console.error('Image loading error:', error)
        if (!cancelled) setLoadedImage(null)
      })

    return () => {
      cancelled = true
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [url])

  return loadedImage
}


function ImageLayer({ url, width, height }) {
  const loadedImage = useLoadedImage(url)

  if (!loadedImage) return null

  return (
    <KonvaImage
      image={loadedImage}
      width={width}
      height={height}
      listening={false}
    />
  )
}


// --------------------------------------------------
// COMPARISON CARD
// --------------------------------------------------

function ComparisonCard({ title, data = {} }) {
  return (
    <div
      style={{
        border: '1px solid var(--border, #333)',
        borderRadius: 12,
        padding: 16,
        minWidth: 0
      }}
    >
      <h3 style={{ marginTop: 0 }}>{title}</h3>

      <div className="metric-grid">
        <div>
          <b>{formatDuration(data.total_seconds)}</b>
          <small>Total time</small>
        </div>

        <div>
          <b>{formatDuration(data.average_seconds_per_image)}</b>
          <small>Average per image</small>
        </div>

        <div>
          <b>{data.image_count || 0}</b>
          <small>Images annotated</small>
        </div>

        <div>
          <b>{data.annotation_count || 0}</b>
          <small>Annotations created</small>
        </div>

        <div>
          <b>{data.session_count || 0}</b>
          <small>Completed sessions</small>
        </div>
      </div>
    </div>
  )
}


// --------------------------------------------------
// MAIN APP
// --------------------------------------------------

export default function App() {
  const [projects, setProjects] = useState([])
  const [project, setProject] = useState(null)
  const [labels, setLabels] = useState([])
  const [images, setImages] = useState([])
  const [image, setImage] = useState(null)
  const [annotations, setAnnotations] = useState([])

  const [projectName, setProjectName] = useState('')
  const [labelName, setLabelName] = useState('')
  const [labelColor, setLabelColor] = useState('#7c8cff')
  const [selectedLabel, setSelectedLabel] = useState(null)

  const [mode, setMode] = useState('select')
  const [workflowMode, setWorkflowMode] = useState('manual')
  const [draftBox, setDraftBox] = useState(null)
  const [positivePoints, setPositivePoints] = useState([])
  const [negativePoints, setNegativePoints] = useState([])

  const [threshold, setThreshold] = useState(0.15)
  const [zoom, setZoom] = useState(1)
  const [offset, setOffset] = useState({ x: 0, y: 0 })

  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const [history, setHistory] = useState([])
  const [future, setFuture] = useState([])

  const [stats, setStats] = useState(null)
  const [evaluation, setEvaluation] = useState(null)
  const [comparison, setComparison] = useState(null)

  const [timerSession, setTimerSession] = useState(null)
  const [timerStartedAt, setTimerStartedAt] = useState(null)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)

  const groupRef = useRef(null)
  const panStartRef = useRef(null)
  const timerRef = useRef(null)

  const activeLabel = useMemo(
    () => labels.find(label => label.id === selectedLabel),
    [labels, selectedLabel]
  )

  const imageWidth = image?.width || 800
  const imageHeight = image?.height || 500

  const fitScale = image
    ? Math.min(850 / imageWidth, 570 / imageHeight, 1)
    : 1

  const canvasWidth = 850
  const canvasHeight = 570

  const imageUrl = image && project
    ? `${API}/projects/${project.id}/images/${image.id}/file`
    : null


  // --------------------------------------------------
  // NOTICES
  // --------------------------------------------------

  const showError = error => {
    console.error(error)
    setNotice(
      error.response?.data?.detail ||
      error.message ||
      'Something went wrong.'
    )
  }


  // --------------------------------------------------
  // TIMER
  // --------------------------------------------------

  const updateTimerReference = (
    sessionId,
    projectId,
    imageId,
    startedAt,
    sessionMode
  ) => {
    timerRef.current = sessionId
      ? {
          sessionId,
          projectId,
          imageId,
          startedAt,
          mode: sessionMode
        }
      : null
  }


  const stopTimer = async () => {
    const current = timerRef.current

    if (!current) {
      setTimerSession(null)
      setTimerStartedAt(null)
      setElapsedSeconds(0)
      return
    }

    updateTimerReference(null)
    setTimerSession(null)
    setTimerStartedAt(null)
    setElapsedSeconds(0)

    try {
      await api.post(
        `/projects/${current.projectId}/images/${current.imageId}/time/stop`,
        { session_id: current.sessionId }
      )
    } catch (error) {
      console.error('Could not stop timer:', error)
    }
  }


  const startTimer = async (
    projectId,
    imageId,
    sessionMode = workflowMode
  ) => {
    const response = await api.post(
      `/projects/${projectId}/images/${imageId}/time/start`,
      { mode: sessionMode }
    )

    const sessionId = response.data.session_id
    const startedAt = response.data.started_at || Date.now() / 1000

    updateTimerReference(
      sessionId,
      projectId,
      imageId,
      startedAt,
      sessionMode
    )

    setTimerSession(sessionId)
    setTimerStartedAt(startedAt)
    setElapsedSeconds(
      Math.max(0, Math.floor(Date.now() / 1000 - startedAt))
    )
  }


  const changeWorkflowMode = async nextMode => {
    if (!['manual', 'ai_assisted'].includes(nextMode)) return
    if (nextMode === workflowMode) return

    try {
      await stopTimer()
      setWorkflowMode(nextMode)

      if (project && image) {
        await startTimer(project.id, image.id, nextMode)
      }

      setNotice(
        nextMode === 'manual'
          ? 'Manual annotation mode started.'
          : 'AI-assisted annotation mode started.'
      )
    } catch (error) {
      showError(error)
    }
  }


  const ensureAiMode = async () => {
    if (workflowMode !== 'ai_assisted') {
      await changeWorkflowMode('ai_assisted')
    }
  }


  useEffect(() => {
    if (!timerStartedAt) return

    const update = () => {
      setElapsedSeconds(
        Math.max(0, Math.floor(Date.now() / 1000 - timerStartedAt))
      )
    }

    update()
    const interval = window.setInterval(update, 1000)

    return () => window.clearInterval(interval)
  }, [timerStartedAt])


  // --------------------------------------------------
  // PROJECT LOADING
  // --------------------------------------------------

  const refreshProjects = async () => {
    const response = await api.get('/projects')
    setProjects(Array.isArray(response.data) ? response.data : [])
  }


  const loadProject = async projectId => {
    try {
      await stopTimer()

      const [
        projectResponse,
        labelsResponse,
        imagesResponse
      ] = await Promise.all([
        api.get(`/projects/${projectId}`),
        api.get(`/projects/${projectId}/labels`),
        api.get(`/projects/${projectId}/images`)
      ])

      const projectData = projectResponse.data
      const labelsData = Array.isArray(labelsResponse.data)
        ? labelsResponse.data
        : []
      const imagesData = Array.isArray(imagesResponse.data)
        ? imagesResponse.data
        : []

      setProject(projectData)
      setLabels(labelsData)
      setImages(imagesData)
      setImage(null)
      setAnnotations([])
      setSelectedLabel(labelsData[0]?.id ?? null)
      setHistory([])
      setFuture([])
      setStats(null)
      setEvaluation(null)
      setComparison(null)
      setDraftBox(null)
      setPositivePoints([])
      setNegativePoints([])
      setZoom(1)
      setOffset({ x: 0, y: 0 })
      setMode('select')
      setNotice('')
    } catch (error) {
      showError(error)
    }
  }


  useEffect(() => {
    refreshProjects().catch(showError)
  }, [])


  // --------------------------------------------------
  // PROJECT AND LABEL CREATION
  // --------------------------------------------------

  const createProject = async () => {
    if (!projectName.trim()) return

    try {
      const response = await api.post('/projects', {
        name: projectName.trim(),
        description: ''
      })

      setProjectName('')
      await refreshProjects()
      await loadProject(response.data.id)
      setNotice('Project created.')
    } catch (error) {
      showError(error)
    }
  }


  const createLabel = async () => {
    if (!project || !labelName.trim()) return

    try {
      const response = await api.post(
        `/projects/${project.id}/labels`,
        {
          name: labelName.trim(),
          color: labelColor
        }
      )

      const newLabel = response.data

      setLabels(old => [...old, newLabel])
      setSelectedLabel(newLabel.id)
      setLabelName('')
      setNotice('Label created.')
    } catch (error) {
      showError(error)
    }
  }


  // --------------------------------------------------
  // IMAGE UPLOAD AND SELECTION
  // --------------------------------------------------

  const uploadImages = async event => {
    if (!project) return

    const files = Array.from(event.target.files || [])
    if (!files.length) return

    try {
      setBusy(true)

      const formData = new FormData()

      files.forEach(file => {
        formData.append('files', file)
      })

      await api.post(
        `/projects/${project.id}/images`,
        formData
      )

      const response = await api.get(`/projects/${project.id}/images`)
      setImages(Array.isArray(response.data) ? response.data : [])
      setNotice(`${files.length} image(s) uploaded.`)
    } catch (error) {
      showError(error)
    } finally {
      setBusy(false)
      event.target.value = ''
    }
  }


  const loadAnnotations = async selectedImage => {
    const response = await api.get(
      `/projects/${project.id}/images/${selectedImage.id}/annotations`
    )

    const rows = Array.isArray(response.data) ? response.data : []

    setAnnotations(
      rows.map(row => normalizeAnnotation(row, labels))
    )

    setHistory([])
    setFuture([])
  }


  const chooseImage = async selectedImage => {
    try {
      await stopTimer()

      setImage(selectedImage)
      setDraftBox(null)
      setPositivePoints([])
      setNegativePoints([])
      setZoom(1)
      setOffset({ x: 0, y: 0 })
      setMode('select')

      await loadAnnotations(selectedImage)
      await startTimer(project.id, selectedImage.id, workflowMode)
    } catch (error) {
      showError(error)
    }
  }


  // --------------------------------------------------
  // ANNOTATION OPERATIONS
  // --------------------------------------------------

  const saveAnnotation = async annotation => {
    if (!image) return

    const payload = annotationToBackend(
      {
        ...annotation,
        annotation_mode: workflowMode
      },
      labels
    )

    const response = await api.post(
      `/projects/${project.id}/images/${image.id}/annotations`,
      payload
    )

    const saved = normalizeAnnotation(response.data, labels)

    setHistory(old => [...old, annotations])
    setFuture([])
    setAnnotations(old => [...old, saved])

    return saved
  }


  const updateAnnotation = async (id, patch) => {
    const existing = annotations.find(item => item.id === id)
    if (!existing) return

    const merged = {
      ...existing,
      ...patch,
      coordinates: {
        ...(existing.coordinates || {}),
        ...(patch.coordinates || {})
      }
    }

    const payload = annotationToBackend(merged, labels)

    const response = await api.put(
      `/projects/${project.id}/images/${image.id}/annotations/${id}`,
      payload
    )

    const updated = normalizeAnnotation(response.data, labels)

    setHistory(old => [...old, annotations])
    setFuture([])

    setAnnotations(old =>
      old.map(item => item.id === id ? updated : item)
    )

    return updated
  }


  const deleteAnnotation = async id => {
    await api.delete(
      `/projects/${project.id}/images/${image.id}/annotations/${id}`
    )

    setHistory(old => [...old, annotations])
    setFuture([])

    setAnnotations(old =>
      old.filter(item => item.id !== id)
    )
  }


  // --------------------------------------------------
  // OWLv2
  // --------------------------------------------------

  const detectWithOwl = async () => {
    if (!image) return

    if (!labels.length) {
      setNotice('Create at least one label first.')
      return
    }

    try {
      setBusy(true)
      await ensureAiMode()

      const response = await api.post(
        `/projects/${project.id}/images/${image.id}/detect`,
        {
          labels: labels.map(label => label.name),
          confidence_threshold: threshold
        }
      )

      const predictions = Array.isArray(response.data.predictions)
        ? response.data.predictions
        : []

      const normalized = predictions.map(row =>
        normalizeAnnotation(row, labels)
      )

      setHistory(old => [...old, annotations])
      setFuture([])
      setAnnotations(old => [...old, ...normalized])

      setNotice(
        `${response.data.count ?? normalized.length} AI proposal(s) generated. Review them.`
      )
    } catch (error) {
      showError(error)
    } finally {
      setBusy(false)
    }
  }


  // --------------------------------------------------
  // SAM 2
  // --------------------------------------------------

  const runSam = async () => {
    if (!image || positivePoints.length === 0) return

    if (!activeLabel) {
      setNotice('Select a label before generating a SAM2 mask.')
      return
    }

    try {
      setBusy(true)
      await ensureAiMode()

      const points = [
        ...positivePoints,
        ...negativePoints
      ]

      const pointLabels = [
        ...positivePoints.map(() => 1),
        ...negativePoints.map(() => 0)
      ]

      const response = await api.post(
        `/projects/${project.id}/images/${image.id}/segment`,
        {
          points,
          point_labels: pointLabels,
          label_name: activeLabel.name
        }
      )

      const saved = normalizeAnnotation(
        response.data.annotation,
        labels
      )

      setHistory(old => [...old, annotations])
      setFuture([])
      setAnnotations(old => [...old, saved])

      setPositivePoints([])
      setNegativePoints([])
      setMode('select')

      setNotice('SAM2 proposal generated.')
    } catch (error) {
      showError(error)
    } finally {
      setBusy(false)
    }
  }


  // --------------------------------------------------
  // UNDO AND REDO
  // --------------------------------------------------

  const undo = () => {
    if (!history.length) return

    setFuture(old => [annotations, ...old])
    setAnnotations(history[history.length - 1])
    setHistory(old => old.slice(0, -1))

    setNotice(
      'Undo changed the editor state. The saved database annotations are unchanged.'
    )
  }


  const redo = () => {
    if (!future.length) return

    setHistory(old => [...old, annotations])
    setAnnotations(future[0])
    setFuture(old => old.slice(1))

    setNotice(
      'Redo changed the editor state. The saved database annotations are unchanged.'
    )
  }


  // --------------------------------------------------
  // REVIEW AND GROUND TRUTH
  // --------------------------------------------------

  const acceptAnnotation = annotation => {
    setAnnotations(old =>
      old.map(item =>
        item.id === annotation.id
          ? { ...item, status: 'accepted' }
          : item
      )
    )

    setNotice('Proposal accepted in the current editor view.')
  }


  const rejectAnnotation = annotation => {
    setAnnotations(old =>
      old.map(item =>
        item.id === annotation.id
          ? { ...item, status: 'rejected' }
          : item
      )
    )

    setNotice('Proposal rejected in the current editor view.')
  }


  const markGroundTruth = async annotation => {
    if (annotation.source !== 'manual') {
      setNotice(
        'Only independently created manual annotations can be ground truth.'
      )
      return
    }

    try {
      await updateAnnotation(annotation.id, {
        source: 'ground_truth'
      })

      setNotice('Manual annotation marked as ground truth.')
    } catch (error) {
      showError(error)
    }
  }


  // --------------------------------------------------
  // ANALYTICS
  // --------------------------------------------------

  const loadAnalytics = async () => {
    if (!project) return

    try {
      const [
        statisticsResponse,
        evaluationResponse,
        comparisonResponse
      ] = await Promise.all([
        api.get(`/projects/${project.id}/stats`),
        api.get(`/projects/${project.id}/evaluation`),
        api.get(`/projects/${project.id}/comparison`)
      ])

      const raw = statisticsResponse.data || {}

      setStats({
        time_seconds: raw.total_time_seconds || 0,
        average_seconds_per_annotated_image: 0,
        active_sessions: 0,
        annotated_images: raw.image_count || 0,
        images: raw.image_count || 0,
        annotations: raw.annotation_count || 0,
        labels: raw.label_count || 0,
        unannotated_images: Math.max(
          0,
          (raw.image_count || 0) - (raw.annotation_count > 0 ? 1 : 0)
        ),
        by_label: {},
        by_source: {
          manual: raw.manual_annotation_count || 0,
          ai_assisted: raw.ai_assisted_annotation_count || 0
        },
        by_type: {},
        by_status: {}
      })

      setEvaluation(evaluationResponse.data)
      setComparison(comparisonResponse.data)
    } catch (error) {
      showError(error)
    }
  }


  const exportProject = format => {
    if (!project) return

    window.location.assign(
      `${API}/projects/${project.id}/export/${format}`
    )
  }


  // --------------------------------------------------
  // CANVAS INTERACTION
  // --------------------------------------------------

  const getImageCoordinates = () => {
    if (!groupRef.current) return null
    return groupRef.current.getRelativePointerPosition()
  }


  const handleMouseDown = event => {
    if (!image || !groupRef.current) return

    if (mode === 'pan') {
      const stage = event.target.getStage()
      const pointer = stage.getPointerPosition()

      panStartRef.current = {
        pointerX: pointer.x,
        pointerY: pointer.y,
        offsetX: offset.x,
        offsetY: offset.y
      }

      return
    }

    const position = getImageCoordinates()
    if (!position) return

    if (mode === 'bbox') {
      setDraftBox({
        x: position.x,
        y: position.y,
        width: 0,
        height: 0
      })
    } else if (mode === 'polygon') {
      setPositivePoints(old => [
        ...old,
        [position.x, position.y]
      ])
    } else if (mode === 'sam') {
      if (event.evt.button === 2) {
        setNegativePoints(old => [
          ...old,
          [position.x, position.y]
        ])
      } else {
        setPositivePoints(old => [
          ...old,
          [position.x, position.y]
        ])
      }
    }
  }


  const handleMouseMove = event => {
    if (mode === 'pan' && panStartRef.current) {
      const stage = event.target.getStage()
      const pointer = stage.getPointerPosition()

      setOffset({
        x: panStartRef.current.offsetX +
          pointer.x - panStartRef.current.pointerX,
        y: panStartRef.current.offsetY +
          pointer.y - panStartRef.current.pointerY
      })

      return
    }

    if (!draftBox) return

    const position = getImageCoordinates()
    if (!position) return

    setDraftBox(old => ({
      ...old,
      width: position.x - old.x,
      height: position.y - old.y
    }))
  }


  const handleMouseUp = async () => {
    if (mode === 'pan') {
      panStartRef.current = null
      return
    }

    if (!draftBox) return

    const coordinates = {
      x: Math.min(draftBox.x, draftBox.x + draftBox.width),
      y: Math.min(draftBox.y, draftBox.y + draftBox.height),
      width: Math.abs(draftBox.width),
      height: Math.abs(draftBox.height)
    }

    setDraftBox(null)

    if (coordinates.width < 3 || coordinates.height < 3) return

    if (!activeLabel) {
      setNotice('Create and select a label before drawing.')
      return
    }

    try {
      await saveAnnotation({
        label_id: selectedLabel,
        annotation_type: 'bbox',
        coordinates,
        source: 'manual'
      })
    } catch (error) {
      showError(error)
    }
  }


  const finishPolygon = async () => {
    if (positivePoints.length < 3) {
      setNotice('A polygon needs at least three points.')
      return
    }

    if (!activeLabel) {
      setNotice('Create and select a label before drawing.')
      return
    }

    try {
      await saveAnnotation({
        label_id: selectedLabel,
        annotation_type: 'polygon',
        coordinates: { points: positivePoints },
        source: 'manual'
      })

      setPositivePoints([])
      setMode('select')
    } catch (error) {
      showError(error)
    }
  }


  const resetView = () => {
    setZoom(1)
    setOffset({ x: 0, y: 0 })
  }


  const setTool = nextMode => {
    setMode(nextMode)
    setDraftBox(null)
    setPositivePoints([])
    setNegativePoints([])
    panStartRef.current = null
  }


  const visibleAnnotations = annotations.filter(
    annotation => annotation.status !== 'rejected'
  )


  // --------------------------------------------------
  // USER INTERFACE
  // --------------------------------------------------

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">LM</div>
          <div>
            <b>LabelMind</b>
            <small>AI-assisted image annotation</small>
          </div>
        </div>

        <div className="header-actions">
          {project && (
            <>
              <span className="project-pill">{project.name}</span>

              {image && (
                <span className="timer-pill">
                  <Clock size={15} />
                  {formatDuration(elapsedSeconds)}
                  <small style={{ marginLeft: 5 }}>
                    {workflowMode === 'manual' ? 'Manual' : 'AI-assisted'}
                  </small>
                </span>
              )}

              <button onClick={loadAnalytics}>
                <BarChart3 size={16} />
                Analytics
              </button>

              <button onClick={() => exportProject('coco')}>
                <Download size={15} />
                COCO
              </button>

              <button onClick={() => exportProject('yolo')}>
                YOLO
              </button>

              <button onClick={() => exportProject('voc')}>
                VOC
              </button>
            </>
          )}
        </div>
      </header>


      <div className="layout">
        <aside className="sidebar">
          <section>
            <h3>Projects</h3>

            <div className="inline">
              <input
                value={projectName}
                onChange={event => setProjectName(event.target.value)}
                placeholder="New project name"
              />

              <button onClick={createProject}>
                <Plus size={17} />
              </button>
            </div>

            <div className="item-list">
              {projects.map(item => (
                <button
                  key={item.id}
                  className={project?.id === item.id ? 'active' : ''}
                  onClick={() => loadProject(item.id)}
                >
                  {item.name}
                </button>
              ))}
            </div>
          </section>


          {project && (
            <>
              <section>
                <h3>Custom labels</h3>

                <div className="inline">
                  <input
                    value={labelName}
                    onChange={event => setLabelName(event.target.value)}
                    placeholder="Label name"
                  />

                  <input
                    type="color"
                    value={labelColor}
                    onChange={event => setLabelColor(event.target.value)}
                  />

                  <button onClick={createLabel}>
                    <Plus size={17} />
                  </button>
                </div>

                <div className="item-list">
                  {labels.map(label => (
                    <button
                      key={label.id}
                      className={selectedLabel === label.id ? 'active' : ''}
                      onClick={() => setSelectedLabel(label.id)}
                    >
                      <i
                        className="color-dot"
                        style={{ background: label.color }}
                      />
                      {label.name}
                    </button>
                  ))}
                </div>
              </section>


              <section>
                <h3>Images</h3>

                <label className="upload-button">
                  <Upload size={17} />
                  {busy ? 'Please wait...' : 'Upload images'}

                  <input
                    type="file"
                    accept="image/*"
                    multiple
                    disabled={busy}
                    onChange={uploadImages}
                  />
                </label>

                <div className="item-list">
                  {images.map(item => (
                    <button
                      key={item.id}
                      className={image?.id === item.id ? 'active' : ''}
                      onClick={() => chooseImage(item)}
                    >
                      {item.filename}
                    </button>
                  ))}
                </div>
              </section>
            </>
          )}
        </aside>


        <main className="workspace">
          {!project ? (
            <div className="empty">
              <h1>Welcome to LabelMind</h1>
              <p>Create a project to begin annotating images.</p>
            </div>
          ) : !image ? (
            <div className="empty">
              <h2>{project.name}</h2>
              <p>Upload an image or select an existing image to start annotating.</p>
            </div>
          ) : (
            <>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                  flexWrap: 'wrap',
                  marginBottom: 12
                }}
              >
                <b style={{ marginRight: 8 }}>Workflow mode:</b>

                <button
                  className={workflowMode === 'manual' ? 'selected' : ''}
                  onClick={() => changeWorkflowMode('manual')}
                >
                  Manual annotation
                </button>

                <button
                  className={workflowMode === 'ai_assisted' ? 'selected' : ''}
                  onClick={() => changeWorkflowMode('ai_assisted')}
                >
                  <Sparkles size={15} />
                  AI-assisted annotation
                </button>
              </div>


              <div className="toolbar">
                <button
                  className={mode === 'select' ? 'selected' : ''}
                  onClick={() => setTool('select')}
                >
                  <MousePointer2 size={16} />
                  Select
                </button>

                <button
                  className={mode === 'bbox' ? 'selected' : ''}
                  onClick={() => setTool('bbox')}
                >
                  <Square size={16} />
                  Box
                </button>

                <button
                  className={mode === 'polygon' ? 'selected' : ''}
                  onClick={() => setTool('polygon')}
                >
                  <Pentagon size={16} />
                  Polygon
                </button>

                <button
                  className={mode === 'sam' ? 'selected' : ''}
                  onClick={() => setTool('sam')}
                >
                  <Sparkles size={16} />
                  SAM points
                </button>

                <button
                  className={mode === 'pan' ? 'selected' : ''}
                  onClick={() => setTool('pan')}
                >
                  <Hand size={16} />
                  Pan
                </button>

                <button
                  disabled={mode !== 'polygon' || positivePoints.length < 3}
                  onClick={finishPolygon}
                >
                  Finish polygon
                </button>

                <span className="toolbar-spacer" />

                <button onClick={undo} disabled={!history.length}>
                  <Undo2 size={16} />
                </button>

                <button onClick={redo} disabled={!future.length}>
                  <Redo2 size={16} />
                </button>

                <button onClick={() => setZoom(value => Math.min(4, value * 1.2))}>
                  <ZoomIn size={16} />
                </button>

                <button onClick={() => setZoom(value => Math.max(0.2, value / 1.2))}>
                  <ZoomOut size={16} />
                </button>

                <button onClick={resetView}>Reset</button>
              </div>


              <div className="ai-toolbar">
                <label>
                  Confidence

                  <input
                    type="range"
                    min="0.05"
                    max="0.8"
                    step="0.05"
                    value={threshold}
                    onChange={event => setThreshold(Number(event.target.value))}
                  />

                  {threshold.toFixed(2)}
                </label>

                <button disabled={busy} onClick={detectWithOwl}>
                  <Sparkles size={16} />
                  OWLv2 detect
                </button>

                <button
                  disabled={busy || mode !== 'sam' || positivePoints.length === 0}
                  onClick={runSam}
                >
                  <Sparkles size={16} />
                  Generate SAM2 mask
                </button>
              </div>


              <div className="canvas-wrap">
                <Stage
                  width={canvasWidth}
                  height={canvasHeight}
                  onMouseDown={handleMouseDown}
                  onMouseMove={handleMouseMove}
                  onMouseUp={handleMouseUp}
                  onMouseLeave={handleMouseUp}
                  onContextMenu={event => event.evt.preventDefault()}
                >
                  <Layer>
                    <Group
                      ref={groupRef}
                      x={offset.x}
                      y={offset.y}
                      scaleX={fitScale * zoom}
                      scaleY={fitScale * zoom}
                    >
                      <ImageLayer
                        url={imageUrl}
                        width={imageWidth}
                        height={imageHeight}
                      />

                      {visibleAnnotations.map(annotation => {
                        const label = labels.find(
                          item => item.id === annotation.label_id
                        )

                        const color = label?.color || '#f5b942'

                        if (annotation.annotation_type === 'polygon') {
                          const flat = getPolygonPoints(annotation).flat()

                          return (
                            <Line
                              key={annotation.id}
                              points={flat}
                              closed
                              stroke={color}
                              strokeWidth={2 / (fitScale * zoom)}
                              fill={`${color}33`}
                            />
                          )
                        }

                        const coordinates = annotation.coordinates || {}

                        return (
                          <React.Fragment key={annotation.id}>
                            <Rect
                              x={coordinates.x || 0}
                              y={coordinates.y || 0}
                              width={coordinates.width || 0}
                              height={coordinates.height || 0}
                              stroke={color}
                              strokeWidth={2 / (fitScale * zoom)}
                              draggable={mode === 'select'}
                              onDragEnd={event => {
                                updateAnnotation(annotation.id, {
                                  coordinates: {
                                    ...coordinates,
                                    x: event.target.x(),
                                    y: event.target.y()
                                  }
                                }).catch(showError)
                              }}
                            />

                            <Text
                              x={coordinates.x || 0}
                              y={(coordinates.y || 0) - 18 / (fitScale * zoom)}
                              text={label?.name || annotation.label_name || 'Unlabelled'}
                              fill={color}
                              fontSize={14 / (fitScale * zoom)}
                            />
                          </React.Fragment>
                        )
                      })}


                      {draftBox && (
                        <Rect
                          x={draftBox.x}
                          y={draftBox.y}
                          width={draftBox.width}
                          height={draftBox.height}
                          stroke="#ffffff"
                          dash={[5, 4]}
                          strokeWidth={2 / (fitScale * zoom)}
                        />
                      )}


                      {positivePoints.length > 0 && (
                        <>
                          {positivePoints.length > 1 && (
                            <Line
                              points={positivePoints.flat()}
                              stroke="#f59e0b"
                              strokeWidth={2 / (fitScale * zoom)}
                            />
                          )}

                          {positivePoints.map((point, index) => (
                            <Circle
                              key={`positive-${index}`}
                              x={point[0]}
                              y={point[1]}
                              radius={5 / (fitScale * zoom)}
                              fill="#16c784"
                            />
                          ))}
                        </>
                      )}


                      {negativePoints.map((point, index) => (
                        <Circle
                          key={`negative-${index}`}
                          x={point[0]}
                          y={point[1]}
                          radius={5 / (fitScale * zoom)}
                          fill="#ef4444"
                        />
                      ))}
                    </Group>
                  </Layer>
                </Stage>
              </div>


              <p className="hint">
                {mode === 'bbox'
                  ? 'Drag on the image to draw a bounding box.'
                  : mode === 'polygon'
                    ? 'Click polygon points, then click Finish polygon.'
                    : mode === 'sam'
                      ? 'Left-click positive points. Right-click negative points. Then generate a mask.'
                      : mode === 'pan'
                        ? 'Drag the image area to move the canvas.'
                        : 'Select an annotation or choose a drawing tool.'}
              </p>

              <p className="hint">
                Selected label: {activeLabel?.name || 'None'}
              </p>
            </>
          )}
        </main>


        <aside className="review-panel">
          <h3>
            Annotations <span>{annotations.length}</span>
          </h3>

          {annotations.map(annotation => {
            const label = labels.find(
              item => item.id === annotation.label_id
            )

            return (
              <div className="annotation-card" key={annotation.id}>
                <div className="annotation-heading">
                  <i
                    className="color-dot"
                    style={{ background: label?.color || '#888' }}
                  />

                  <b>{label?.name || annotation.label_name || 'Unlabelled'}</b>

                  <small>
                    {annotation.source} · {annotation.annotation_type}
                  </small>
                </div>

                {annotation.confidence != null && (
                  <small>
                    Confidence: {(annotation.confidence * 100).toFixed(1)}%
                  </small>
                )}

                <div className="annotation-actions">
                  {annotation.source !== 'manual' &&
                    annotation.source !== 'ground_truth' &&
                    annotation.status !== 'accepted' && (
                      <>
                        <button onClick={() => acceptAnnotation(annotation)}>
                          <Check size={14} />
                          Accept
                        </button>

                        <button onClick={() => rejectAnnotation(annotation)}>
                          <X size={14} />
                          Reject
                        </button>
                      </>
                    )}

                  {annotation.source === 'manual' && (
                    <button onClick={() => markGroundTruth(annotation)}>
                      Mark ground truth
                    </button>
                  )}

                  {annotation.source === 'ground_truth' && (
                    <small>Ground truth reference</small>
                  )}

                  <button
                    className="danger"
                    onClick={() => deleteAnnotation(annotation.id)}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            )
          })}
        </aside>
      </div>


      {notice && (
        <div className="toast" onClick={() => setNotice('')}>
          {notice}
          <X size={14} />
        </div>
      )}


      {stats && (
        <div
          className="modal-backdrop"
          onClick={() => {
            setStats(null)
            setEvaluation(null)
            setComparison(null)
          }}
        >
          <div
            className="modal"
            onClick={event => event.stopPropagation()}
          >
            <button
              className="close"
              onClick={() => {
                setStats(null)
                setEvaluation(null)
                setComparison(null)
              }}
            >
              ×
            </button>

            <h2>Project analytics</h2>

            <h3>Manual vs AI-assisted comparison</h3>

            {comparison && (
              <>
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))',
                    gap: 12,
                    marginBottom: 16
                  }}
                >
                  <ComparisonCard
                    title="Manual workflow"
                    data={comparison.manual}
                  />

                  <ComparisonCard
                    title="AI-assisted workflow"
                    data={comparison.ai_assisted}
                  />
                </div>

                <div className="metric-grid">
                  <div>
                    <b>
                      {comparison.time_saved_percent == null
                        ? '—'
                        : `${Number(comparison.time_saved_percent).toFixed(1)}%`}
                    </b>
                    <small>Time saved (positive means AI was faster)</small>
                  </div>

                  <div>
                    <b>
                      {formatDuration(
                        Math.abs(comparison.time_saved_seconds || 0)
                      )}
                    </b>
                    <small>
                      {(comparison.time_saved_seconds || 0) >= 0
                        ? 'Time saved'
                        : 'Additional time with AI'}
                    </small>
                  </div>
                </div>

                <p className="muted">
                  {comparison.comparison_note}
                </p>

                <p className="muted">
                  For a fair experiment, annotate the same images in both
                  modes. Switch workflow mode using the selector above the
                  canvas. The timer stops the previous mode and starts the
                  selected one.
                </p>
              </>
            )}


            <h3>Overall time tracking</h3>

            <div className="metric-grid">
              <div>
                <b>{formatDuration(stats.time_seconds)}</b>
                <small>Total annotation time</small>
              </div>

              <div>
                <b>{formatDuration(stats.average_seconds_per_annotated_image)}</b>
                <small>Average time per annotated image</small>
              </div>

              <div>
                <b>{stats.active_sessions}</b>
                <small>Active timer sessions</small>
              </div>

              <div>
                <b>{stats.annotated_images}</b>
                <small>Images annotated</small>
              </div>
            </div>


            <h3>Project overview</h3>

            <div className="metric-grid">
              <div>
                <b>{stats.images}</b>
                <small>Total images</small>
              </div>

              <div>
                <b>{stats.annotations}</b>
                <small>Total annotations</small>
              </div>

              <div>
                <b>{stats.labels}</b>
                <small>Custom labels</small>
              </div>

              <div>
                <b>{stats.unannotated_images}</b>
                <small>Unannotated images</small>
              </div>
            </div>


            <h3>Annotation sources</h3>
            <pre>{JSON.stringify(stats.by_source, null, 2)}</pre>


            <h3>AI evaluation</h3>
            <pre>{JSON.stringify(evaluation, null, 2)}</pre>

            <p className="muted">
              Evaluation compares OWLv2 and SAM2 predictions against
              independent manual reference annotations. The current backend
              evaluation uses bounding-box IoU, including for polygon
              annotations.
            </p>

            <p className="muted">
              Accept and reject choices in this version are editor-view
              decisions and are not saved as persistent review status.
            </p>
          </div>
        </div>
      )}
    </div>
  )
}
