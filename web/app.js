import { RubiksCube3D, invertMove } from './cube3d.js';

const SOLVED_STATE = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';
const FACE_ORDER = ['U', 'R', 'F', 'D', 'L', 'B'];
const COLOR_TO_FACE = {
  white: 'U',
  red: 'R',
  green: 'F',
  yellow: 'D',
  orange: 'L',
  blue: 'B',
};
const FACE_META = {
  U: { name: '白色', faceLabel: '白面 (U)', css: '#f8fafc' },
  R: { name: '红色', faceLabel: '红面 (R)', css: '#dc2626' },
  F: { name: '绿色', faceLabel: '绿面 (F)', css: '#16a34a' },
  D: { name: '黄色', faceLabel: '黄面 (D)', css: '#facc15' },
  L: { name: '橙色', faceLabel: '橙面 (L)', css: '#f97316' },
  B: { name: '蓝色', faceLabel: '蓝面 (B)', css: '#2563eb' },
  '?': { name: '未扫描', faceLabel: '未扫描', css: '#919CA3' },
};
const CAL_NAME_ZH = {
  green: '绿色',
  red: '红色',
  blue: '蓝色',
  orange: '橙色',
  white: '白色',
  yellow: '黄色',
};
const MANUAL_MOVES = ['U', "U'", 'D', "D'", 'R', "R'", 'L', "L'", 'F', "F'", 'B', "B'"];

const ICON_PAUSE = '<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>';
const ICON_PLAY = '<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg>';
const ICON_CTRL_PAUSE = '<svg class="ico ico-ctrl" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>';
const ICON_CTRL_PLAY = '<svg class="ico ico-ctrl" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg>';
const ICON_CTRL_SOLVE = '<svg class="ico ico-ctrl" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>';
const ICON_EYE = '<svg class="ico ico-xs" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>';
const ICON_CW = '<svg class="ico ico-xs" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><polyline points="21 3 21 8 16 8"/></svg>';
const ICON_CCW = '<svg class="ico ico-xs" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><polyline points="3 3 3 8 8 8"/></svg>';
const ICON_180 = '<svg class="ico ico-xs" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/></svg>';
const ICON_CHECK = '<svg class="ico ico-xs" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>';

const FACE_SHORT_ZH = {
  U: '顶面',
  D: '底面',
  R: '右面',
  L: '左面',
  F: '正面',
  B: '背面',
};

// Build an empty unscanned cube where the 6 fixed center stickers already have their colors
function createEmptyState() {
  const arr = new Array(54).fill('?');
  const centers = { 4: 'U', 13: 'R', 22: 'F', 31: 'D', 40: 'L', 49: 'B' };
  for (const [idx, ch] of Object.entries(centers)) {
    arr[Number(idx)] = ch;
  }
  return arr.join('');
}

// Application state
let cubeState = createEmptyState();
let scannedFaces = new Set();
let selectedBrush = null; // null = view/orbit only, or 'U'|'R'|'F'|'D'|'L'|'B'

// Solver playback state
let solverMethod = 'lbl'; // 'lbl' (层先法) | 'kociemba' (最短解)
let solutionBaseState = null;
let solutionSteps = [];
let solutionStages = [];
let currentStepIndex = 0;
let isPlaying = false;
let playTimer = null;

// Live camera & CV flagship telemetry state
let latestCamStatus = null;
let lastProcessedAutoSeq = null; // initialized from first /api/status so fresh tabs don't replay stale events
let togglingAutoscan = false;
let lastWarpedRefreshTs = 0;
let lastSyncedTexVersion = -1;
let textureModeEnabled = false;
let cvInspectEnabled = false;
let lastUncertainty54 = null;
let lastEccRescuedSlots = new Set();
let lastGainStats = null;
let arCoachActive = false;
let lastProcessedCoachSeq = null;

// Blind 3D Picture Supercube simulation state
let pictureModeActive = false;
let pictureScrambleMoves = [];
let pictureHasScramble = false;
let pictureSession = null;
let pictureGeneration = 0;

// DOM elements
const el = {
  camBadge: document.getElementById('cam-badge'),
  btnCamToggle: document.getElementById('btn-cam-toggle'),
  btnCamResume: document.getElementById('btn-cam-resume'),
  videoFeed: document.getElementById('video-feed'),
  videoPlaceholder: document.getElementById('video-placeholder'),
  videoPlaceholderText: document.getElementById('video-placeholder-text'),
  logoHint: document.getElementById('logo-hint'),
  warpedFeed: document.getElementById('warped-feed'),
  btnAutoscan: document.getElementById('btn-autoscan'),
  btnDetectorMode: document.getElementById('btn-detector-mode'),
  detectorModeLabel: document.getElementById('detector-mode-label'),
  poseText: document.getElementById('pose-text'),
  stabilityBarFill: document.getElementById('stability-bar-fill'),
  calibratePanel: document.getElementById('calibrate-panel'),
  calibratePrompt: document.getElementById('calibrate-prompt'),
  calibrateProgress: document.getElementById('calibrate-progress'),
  calibrateChips: document.getElementById('calibrate-chips'),
  scanControls: document.getElementById('scan-controls'),
  livePreviewGrid: document.getElementById('live-preview-grid'),
  btnCapture: document.getElementById('btn-capture'),
  btnCalStart: document.getElementById('btn-cal-start'),
  btnCalSample: document.getElementById('btn-cal-sample'),
  btnCalCancel: document.getElementById('btn-cal-cancel'),
  btnCalReset: document.getElementById('btn-cal-reset'),
  colorCountBar: document.getElementById('color-count-bar'),
  net2d: document.getElementById('net-2d'),
  ttaBadge: document.getElementById('tta-badge'),
  btnCvInspect: document.getElementById('btn-cv-inspect'),
  cvInspectDrawer: document.getElementById('cv-inspect-drawer'),
  cvInspectMeta: document.getElementById('cv-inspect-meta'),
  rpcaPreview: document.getElementById('rpca-preview'),
  cubeContainer: document.getElementById('cube-3d-container'),
  brushPalette: document.getElementById('brush-palette'),
  btnTextureMode: document.getElementById('btn-texture-mode'),
  btnViewFront: document.getElementById('btn-view-front'),
  btnViewBottom: document.getElementById('btn-view-bottom'),
  btnViewBack: document.getElementById('btn-view-back'),
  btnScramble: document.getElementById('btn-scramble'),
  btnPictureMode: document.getElementById('btn-picture-mode'),
  pictureLabCard: document.getElementById('picture-lab-card'),
  btnPicExit: document.getElementById('btn-pic-exit'),
  picDataset: document.getElementById('pic-dataset'),
  picRegime: document.getElementById('pic-regime'),
  picMode: document.getElementById('pic-mode'),
  btnPicScramble: document.getElementById('btn-pic-scramble'),
  btnPicSolve: document.getElementById('btn-pic-solve'),
  picMetrics: document.getElementById('pic-metrics'),
  picGallery: document.getElementById('pic-gallery'),
  picGridInput: document.getElementById('pic-grid-input'),
  picGridRecon: document.getElementById('pic-grid-recon'),
  btnResetEmpty: document.getElementById('btn-reset-empty'),
  btnResetSolved: document.getElementById('btn-reset-solved'),
  btnArCoach: document.getElementById('btn-ar-coach'),
  btnMethodToggle: document.getElementById('btn-method-toggle'),
  methodToggleLabel: document.getElementById('method-toggle-label'),
  solverAlert: document.getElementById('solver-alert'),
  stageBar: document.getElementById('stage-bar'),
  stepSpotlight: document.getElementById('step-spotlight'),
  stepNotation: document.getElementById('step-notation'),
  stepDirIcon: document.getElementById('step-dir-icon'),
  stepFaceShort: document.getElementById('step-face-short'),
  stepProgress: document.getElementById('step-progress'),
  playerControls: document.getElementById('player-controls'),
  btnStepStart: document.getElementById('btn-step-start'),
  btnStepPrev: document.getElementById('btn-step-prev'),
  btnPlayPause: document.getElementById('btn-play-pause'),
  playPauseIcon: document.getElementById('play-pause-icon'),
  playPauseLabel: document.getElementById('play-pause-label'),
  btnStepNext: document.getElementById('btn-step-next'),
  btnStepEnd: document.getElementById('btn-step-end'),
  speedSlider: document.getElementById('speed-slider'),
  speedLabel: document.getElementById('speed-label'),
  movePills: document.getElementById('move-pills'),
  manualTurnButtons: document.getElementById('manual-turn-buttons'),
  toast: document.getElementById('toast'),
};

let toastTimer = null;
function showToast(msg) {
  if (!msg) return;
  el.toast.textContent = msg;
  el.toast.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.add('hidden'), 2400);
}

async function apiPost(url, body = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return res.json();
}

// Initialize 3D Cube
const cube3d = new RubiksCube3D(el.cubeContainer, {
  onStickerClick(slotIdx, isCenter) {
    if (!selectedBrush) {
      showToast('先选择下方色点再点击贴纸修色');
      return;
    }
    if (isCenter) {
      showToast('中心块颜色固定');
      return;
    }
    paintSticker(slotIdx, selectedBrush);
  },
});

function paintSticker(slotIdx, faceChar) {
  stopPlayback();
  clearSolutionUI();
  const arr = cubeState.split('');
  arr[slotIdx] = faceChar;
  cubeState = arr.join('');
  const faceIdx = Math.floor(slotIdx / 9);
  const faceCharKey = FACE_ORDER[faceIdx];
  const slice = cubeState.slice(faceIdx * 9, faceIdx * 9 + 9);
  if (!slice.includes('?')) {
    scannedFaces.add(faceCharKey);
  }
  syncCubeViews();
}

function setFullCubeState(newState, { markAllScanned = true } = {}) {
  stopPlayback();
  clearSolutionUI();
  cubeState = newState;
  scannedFaces = markAllScanned ? new Set(FACE_ORDER) : new Set();
  syncCubeViews();
}

function syncCubeViews() {
  cube3d.setState(cubeState);
  render2DNet();
  renderColorCounts();
}

// Build static UI pieces
function initLivePreviewGrid() {
  el.livePreviewGrid.innerHTML = '';
  for (let i = 0; i < 9; i++) {
    const cell = document.createElement('div');
    cell.className = 'mini-cell';
    cell.style.background = FACE_META['?'].css;
    el.livePreviewGrid.appendChild(cell);
  }
}

function initBrushPalette() {
  el.brushPalette.innerHTML = '';

  const viewBtn = document.createElement('button');
  viewBtn.className = 'brush-btn active';
  viewBtn.dataset.brush = '';
  viewBtn.title = '仅浏览视角';
  viewBtn.setAttribute('aria-label', '仅浏览视角');
  viewBtn.innerHTML = ICON_EYE;
  viewBtn.addEventListener('click', () => selectBrush(null));
  el.brushPalette.appendChild(viewBtn);

  for (const f of FACE_ORDER) {
    const btn = document.createElement('button');
    btn.className = 'brush-btn';
    btn.dataset.brush = f;
    btn.title = FACE_META[f].name;
    btn.setAttribute('aria-label', FACE_META[f].name);
    btn.innerHTML = `<span class="dot" style="background:${FACE_META[f].css}"></span>`;
    btn.addEventListener('click', () => selectBrush(f));
    el.brushPalette.appendChild(btn);
  }
}

function selectBrush(faceChar) {
  selectedBrush = faceChar;
  el.cubeContainer.classList.toggle('painting', Boolean(faceChar));
  for (const btn of el.brushPalette.querySelectorAll('.brush-btn')) {
    const val = btn.dataset.brush || null;
    btn.classList.toggle('active', val === selectedBrush);
  }
}

function initManualTurnButtons() {
  el.manualTurnButtons.innerHTML = '';
  for (const mv of MANUAL_MOVES) {
    const btn = document.createElement('button');
    btn.className = 'turn-btn';
    btn.textContent = mv;
    btn.addEventListener('click', () => handleManualTurn(mv));
    el.manualTurnButtons.appendChild(btn);
  }
}

async function handleManualTurn(notation) {
  if (cube3d.isAnimating) return;
  stopPlayback();
  clearSolutionUI();
  await cube3d.animateMove(notation);
  cubeState = cube3d.getState();
  render2DNet();
  renderColorCounts();
}

function renderColorCounts() {
  const counts = {};
  for (const f of FACE_ORDER) counts[f] = 0;
  for (const ch of cubeState) {
    if (ch in counts) counts[ch] += 1;
  }
  const hasAnyUnscanned = cubeState.includes('?');

  el.colorCountBar.innerHTML = '';
  for (const f of FACE_ORDER) {
    const chip = document.createElement('div');
    const c = counts[f];
    let cls = 'count-chip';
    if (c === 9) cls += ' exact';
    else if (!hasAnyUnscanned || c > 9) cls += ' mismatch';
    chip.className = cls;
    chip.title = `${FACE_META[f].name} ${c}/9`;
    chip.innerHTML = `
      <span class="swatch" style="background:${FACE_META[f].css}"></span>
      <span>${c}/9</span>
    `;
    el.colorCountBar.appendChild(chip);
  }
}

function render2DNet() {
  const layout = [
    { face: 'U', col: 2, row: 1 },
    { face: 'L', col: 1, row: 2 },
    { face: 'F', col: 2, row: 2 },
    { face: 'R', col: 3, row: 2 },
    { face: 'B', col: 4, row: 2 },
    { face: 'D', col: 2, row: 3 },
  ];

  el.net2d.innerHTML = '';
  for (const item of layout) {
    const faceIdx = FACE_ORDER.indexOf(item.face);
    const faceBox = document.createElement('div');
    faceBox.className = 'net-face';
    faceBox.style.gridColumn = String(item.col);
    faceBox.style.gridRow = String(item.row);

    for (let i = 0; i < 9; i++) {
      const slot = faceIdx * 9 + i;
      const ch = cubeState[slot] || '?';
      const cell = document.createElement('div');
      const isCenter = i === 4;
      cell.className = 'net-sticker' + (isCenter ? ' center-fixed' : '');
      cell.style.background = (FACE_META[ch] || FACE_META['?']).css;
      if (isCenter) {
        cell.textContent = item.face;
        cell.style.color = item.face === 'B' || item.face === 'R' ? 'rgba(255,255,255,0.88)' : 'rgba(0,0,0,0.6)';
      } else if (cvInspectEnabled) {
        if (lastEccRescuedSlots.has(slot)) {
          cell.classList.add('ecc-rescued');
          cell.textContent = 'E';
          cell.title = '群论 ECC 自动纠错贴纸';
        } else if (lastUncertainty54 && typeof lastUncertainty54[slot] === 'number') {
          const u = lastUncertainty54[slot];
          if (u >= 0.18) {
            cell.classList.add('high-uncertainty');
            cell.title = `网络不确定度熵 H=${u.toFixed(2)}`;
          }
        }
      }
      cell.addEventListener('click', () => {
        if (isCenter) {
          showToast('中心块固定');
          return;
        }
        if (selectedBrush) {
          paintSticker(slot, selectedBrush);
        } else {
          const nextIdx = (FACE_ORDER.indexOf(ch) + 1) % FACE_ORDER.length;
          paintSticker(slot, FACE_ORDER[nextIdx]);
        }
      });
      faceBox.appendChild(cell);
    }
    el.net2d.appendChild(faceBox);
  }
}

// Camera status polling (skips when tab is hidden & prevents overlapping requests from starving HTTP pool)
let statusInFlight = false;
let globalOptInFlight = false;
async function pollStatus() {
  if (document.hidden) return;
  if (statusInFlight) return;
  statusInFlight = true;
  try {
    const res = await fetch('/api/status');
    const status = await res.json();
    latestCamStatus = status;
    renderCameraStatus(status);
    // Refresh tiny warped preview ONLY when cube is detected (avoid needless HTTP churn while idle)
    const now = Date.now();
    if (status.camera_running && status.camera_ok && status.detected && now - lastWarpedRefreshTs >= 360) {
      lastWarpedRefreshTs = now;
      el.warpedFeed.src = `/api/warped_latest.jpg?t=${now}`;
    }
  } catch {
    el.camBadge.className = 'badge badge-err';
    el.camBadge.textContent = '离线';
  } finally {
    statusInFlight = false;
  }
}

function renderCameraStatus(s) {
  if (!s.camera_running) {
    el.camBadge.className = 'badge badge-muted';
    el.camBadge.textContent = '已暂停';
    el.btnCamToggle.innerHTML = ICON_PLAY;
    el.btnCamToggle.title = '开启摄像头';
    el.videoPlaceholder.classList.remove('hidden');
    el.videoPlaceholderText.textContent = s.camera_error || '摄像头已暂停';
    el.btnCapture.disabled = true;
    return;
  }

  if (!s.camera_ok) {
    el.camBadge.className = 'badge badge-err';
    el.camBadge.textContent = '未就绪';
    el.btnCamToggle.innerHTML = ICON_PLAY;
    el.btnCamToggle.title = '重试开启摄像头';
    el.videoPlaceholder.classList.remove('hidden');
    el.videoPlaceholderText.textContent = s.camera_error || '正在初始化摄像头';
    el.btnCapture.disabled = true;
    return;
  }

  el.videoPlaceholder.classList.add('hidden');
  el.btnCamToggle.innerHTML = ICON_PAUSE;
  el.btnCamToggle.title = '暂停摄像头';

  if (s.detected) {
    el.camBadge.className = 'badge badge-ok';
    if (s.detector_mode === 'triface') {
      el.camBadge.textContent = `3D ${Math.round((s.yolo_conf || 0) * 100)}% · ${s.detect_latency_ms}ms`;
    } else if (s.detector_mode === 'yolo') {
      el.camBadge.textContent = `YOLO ${Math.round((s.yolo_conf || 0) * 100)}% · ${s.detect_latency_ms}ms`;
    } else {
      el.camBadge.textContent = `CV · ${s.detect_latency_ms}ms`;
    }
  } else {
    el.camBadge.className = 'badge badge-warn';
    el.camBadge.textContent = '等待入镜';
  }

  el.logoHint.classList.toggle('hidden', !(s.detected && s.reconstructed_center));

  // Detector Mode Chip
  el.btnDetectorMode.classList.remove('opencv', 'triface');
  if (s.detector_mode === 'triface') {
    el.btnDetectorMode.classList.add('triface');
    el.detectorModeLabel.textContent = '3D三面';
  } else if (s.detector_mode === 'yolo') {
    el.detectorModeLabel.textContent = 'YOLO';
  } else {
    el.btnDetectorMode.classList.add('opencv');
    el.detectorModeLabel.textContent = 'OpenCV';
  }
  el.btnDetectorMode.disabled = !(s.yolo_available || s.triface_available);

  if (!togglingAutoscan) {
    const on = Boolean(s.auto_scan_mode);
    el.btnAutoscan.classList.toggle('active', on);
    el.btnAutoscan.querySelector('span').textContent = on ? '自动录入' : '手动录入';
  }

  if (s.pose) {
    const [p, y, r] = s.pose.euler_deg;
    const ptTag = s.pose.num_points >= 16 ? '16pt · ' : '';
    el.poseText.textContent = `${s.pose.distance_cm}cm · ${ptTag}${p}°/${y}°/${r}°`;
  } else {
    el.poseText.textContent = '--';
  }

  // Sync Group-Theory TTA badge
  if (el.ttaBadge) {
    if (s.tta_active && s.tta_adapted_cubes > 0) {
      el.ttaBadge.textContent = `TTA ×${s.tta_adapted_cubes}`;
      el.ttaBadge.classList.remove('hidden');
    } else {
      el.ttaBadge.classList.add('hidden');
    }
  }

  // Sync RPCA Albedo UV textures ONLY when texture mode or CV inspector is enabled (avoid 6x JPEG storm on every capture!)
  if (typeof s.texture_version === 'number' && s.texture_version !== lastSyncedTexVersion) {
    lastSyncedTexVersion = s.texture_version;
    const texFaces = Array.isArray(s.captured_textures) ? s.captured_textures : [];
    if (textureModeEnabled) {
      for (const fc of texFaces) {
        cube3d.setFaceTexture(fc, `/api/textures/${fc}.jpg?v=${s.texture_version}`);
      }
    }
    if (el.btnTextureMode) {
      el.btnTextureMode.disabled = texFaces.length === 0;
      if (texFaces.length === 0 && textureModeEnabled) {
        textureModeEnabled = false;
        cube3d.setTextureMode(false);
        el.btnTextureMode.classList.remove('active');
      }
    }
    if (cvInspectEnabled && s.has_rpca_preview && el.rpcaPreview) {
      el.rpcaPreview.src = `/api/rpca_latest.jpg?v=${s.texture_version}`;
      el.rpcaPreview.classList.remove('hidden');
    }
    if (cvInspectEnabled) updateCvInspectMeta(s);
  }

  const prog = s.detector_mode === 'triface'
    ? (s.triface_stability_progress || 0)
    : (s.stability_progress || 0);
  el.stabilityBarFill.style.width = `${Math.round(prog * 100)}%`;

  // Consume Track A2 Closed-Loop AR Coach events (auto-advance OR catch wrong move & replan!)
  if (typeof s.coach_event_seq === 'number') {
    if (lastProcessedCoachSeq === null) {
      lastProcessedCoachSeq = s.coach_event_seq;
    } else if (Array.isArray(s.coach_events) && s.coach_event_seq > lastProcessedCoachSeq) {
      const newCE = s.coach_events.filter((ev) => ev.seq > lastProcessedCoachSeq);
      lastProcessedCoachSeq = s.coach_event_seq;
      for (const ev of newCE) {
        applyCoachEvent(ev);
      }
    }
  }
  if (el.btnArCoach) {
    arCoachActive = Boolean(s.coach_active);
    el.btnArCoach.classList.toggle('active', arCoachActive);
    el.btnArCoach.disabled = !arCoachActive && solutionSteps.length === 0;
  }

  // Consume auto-scan events (initialize baseline seq on first poll so fresh tabs start clean)
  if (typeof s.auto_event_seq === 'number') {
    if (lastProcessedAutoSeq === null) {
      lastProcessedAutoSeq = s.auto_event_seq;
    } else if (Array.isArray(s.auto_events) && s.auto_event_seq > lastProcessedAutoSeq) {
      const newEvents = s.auto_events.filter((ev) => ev.seq > lastProcessedAutoSeq);
      lastProcessedAutoSeq = s.auto_event_seq;
      for (const ev of newEvents) {
        applyAutoScanEvent(ev);
      }
    }
  }

  // Calibration status
  if (s.calibrate_mode) {
    el.calibratePanel.classList.remove('hidden');
    el.scanControls.classList.add('hidden');
    const target = s.calibrate_target;
    el.calibratePrompt.textContent = target ? `${CAL_NAME_ZH[target]}中心块` : '校准完成';
    el.calibrateProgress.textContent = `${s.calibrate_index + 1} / ${s.calibrate_order.length}`;
    el.btnCalSample.disabled = !s.detected;

    el.calibrateChips.innerHTML = '';
    s.calibrate_order.forEach((cname, idx) => {
      const chip = document.createElement('div');
      chip.className = 'cal-chip';
      chip.textContent = CAL_NAME_ZH[cname];
      if (idx === s.calibrate_index) chip.classList.add('active');
      if (s.calibrated_colors[cname]) {
        chip.classList.add('done');
        chip.style.background = s.calibrated_colors[cname];
      }
      el.calibrateChips.appendChild(chip);
    });
  } else {
    el.calibratePanel.classList.add('hidden');
    el.scanControls.classList.remove('hidden');
    el.btnCapture.disabled = !s.detected;

    const cells = el.livePreviewGrid.children;
    s.preview_colors.forEach((cname, i) => {
      const faceChar = COLOR_TO_FACE[cname] || '?';
      if (cells[i]) cells[i].style.background = FACE_META[faceChar].css;
    });
  }
}

async function applyCoachEvent(ev) {
  if (!ev) return;
  stopPlayback();
  if (ev.kind === 'correct') {
    if (ev.move) {
      await cube3d.animateMove(ev.move);
    }
    currentStepIndex = Math.min(solutionSteps.length, Number(ev.step_index || (currentStepIndex + 1)));
    cubeState = ev.state || cube3d.getState();
    render2DNet();
    renderColorCounts();
    renderMovePills();
    renderStepSpotlight();
    showToast(ev.msg || `已完成 ${ev.move}`);
    if (ev.solved) {
      showSolverAlert('恭喜！AR 闭环跟拧已完成全部复原', 'success');
      await apiPost('/api/coach/stop');
    }
  } else if (ev.kind === 'wrong_replanned') {
    if (ev.actual_move) {
      await cube3d.animateMove(ev.actual_move);
    }
    cubeState = ev.state || cube3d.getState();
    solutionBaseState = cubeState;
    const movesArr = Array.isArray(ev.new_moves) ? ev.new_moves : [];
    solutionSteps = movesArr.map((notation, i) => ({ index: i + 1, notation, zh: notation }));
    solutionStages = Array.isArray(ev.new_stages) ? ev.new_stages : [];
    currentStepIndex = 0;
    cube3d.setState(cubeState);
    render2DNet();
    renderColorCounts();
    el.stageBar.classList.toggle('hidden', solutionStages.length === 0);
    renderStageBar();
    renderMovePills();
    renderStepSpotlight();
    showSolverAlert(ev.msg || `检测到拧错为 ${ev.actual_move}，已重新规划`, 'error');
  }
}

async function applyAutoScanEvent(ev) {
  stopPlayback();
  clearSolutionUI();

  const arr = cubeState.split('');

  if (ev.mode === 'triface' && Array.isArray(ev.faces)) {
    for (const item of ev.faces) {
      const faceIdx = FACE_ORDER.indexOf(item.face);
      if (faceIdx < 0) continue;
      item.stickers.forEach((cname, i) => {
        arr[faceIdx * 9 + i] = COLOR_TO_FACE[cname] || '?';
      });
      arr[faceIdx * 9 + 4] = item.face;
      scannedFaces.add(item.face);
    }
    cubeState = arr.join('');
    syncCubeViews();

    if (ev.raw_faces_count >= 6 && !cubeState.includes('?')) {
      await handleGlobalColorOptimize({ autoSolve: true });
    }
    return;
  }

  if (ev.retro_face && Array.isArray(ev.retro_stickers)) {
    const rIdx = FACE_ORDER.indexOf(ev.retro_face);
    if (rIdx >= 0) {
      ev.retro_stickers.forEach((cname, i) => {
        arr[rIdx * 9 + i] = COLOR_TO_FACE[cname] || '?';
      });
      arr[rIdx * 9 + 4] = ev.retro_face;
    }
  }

  const faceIdx = FACE_ORDER.indexOf(ev.face);
  if (faceIdx >= 0) {
    ev.stickers.forEach((cname, i) => {
      arr[faceIdx * 9 + i] = COLOR_TO_FACE[cname] || '?';
    });
    arr[faceIdx * 9 + 4] = ev.face;
    scannedFaces.add(ev.face);
  }

  cubeState = arr.join('');
  syncCubeViews();

  if (ev.raw_faces_count >= 6 && !cubeState.includes('?')) {
    await handleGlobalColorOptimize({ autoSolve: true });
  }
}

async function handleGlobalColorOptimize({ autoSolve = false } = {}) {
  if (globalOptInFlight) return false;
  globalOptInFlight = true;
  try {
    const res = await apiPost('/api/global_color_optimize', { use_white_balance: true });
    if (!res.ok) {
      return false;
    }

    stopPlayback();
    clearSolutionUI();
    cubeState = res.state;
    scannedFaces = new Set(FACE_ORDER);
    lastUncertainty54 = Array.isArray(res.uncertainty_54) ? res.uncertainty_54 : null;
    lastEccRescuedSlots = new Set(Array.isArray(res.ecc_rescued_slots) ? res.ecc_rescued_slots : []);
    lastGainStats = res.gain_stats || null;
    if (typeof res.texture_version === 'number' && Array.isArray(res.captured_textures)) {
      lastSyncedTexVersion = res.texture_version;
      if (textureModeEnabled) {
        for (const fc of res.captured_textures) {
          cube3d.setFaceTexture(fc, `/api/textures/${fc}.jpg?v=${res.texture_version}`);
        }
      }
      if (el.btnTextureMode) el.btnTextureMode.disabled = res.captured_textures.length === 0;
    }
    if (cvInspectEnabled) updateCvInspectMeta(latestCamStatus);
    syncCubeViews();

    const align = res.orientation_alignment;
    if (!(align && align.ok)) {
      const suspect = res.suspect_face;
      const tip = suspect
        ? `请将${FACE_META[suspect].faceLabel}再次对准镜头`
        : '请重新扫描反光面';
      if (autoSolve) {
        showSolverAlert(tip, 'error');
        return false;
      }
    }

    if (autoSolve) {
      // Stop auto-scan after completing a valid 6-face recognition so holding the cube doesn't trigger endless RPCA+TTA+solve loops!
      if (latestCamStatus && latestCamStatus.auto_scan_mode) {
        apiPost('/api/autoscan', { enabled: false }).catch(() => {});
      }
      await handleSolve({ autoTriggered: true });
    }
    return true;
  } finally {
    globalOptInFlight = false;
  }
}

async function handleCaptureFace() {
  const data = await apiPost('/api/capture');
  if (!data.ok) {
    showToast(data.error || '未检测到魔方');
    return;
  }

  stopPlayback();
  clearSolutionUI();

  if (data.mode === 'triface' && Array.isArray(data.faces)) {
    const arr = cubeState.split('');
    for (const item of data.faces) {
      const faceChar = item.face;
      const faceIdx = FACE_ORDER.indexOf(faceChar);
      if (faceIdx < 0) continue;
      item.stickers.forEach((cname, i) => {
        arr[faceIdx * 9 + i] = COLOR_TO_FACE[cname] || '?';
      });
      arr[faceIdx * 9 + 4] = faceChar;
      scannedFaces.add(faceChar);
    }
    cubeState = arr.join('');
    syncCubeViews();

    if (!cubeState.includes('?')) {
      if ((data.raw_faces_count || 0) >= 6) {
        await handleGlobalColorOptimize({ autoSolve: true });
      } else {
        await handleSolve({ autoTriggered: true });
      }
    }
    return;
  }

  const faceChar = COLOR_TO_FACE[data.center_color];
  if (!faceChar) {
    showToast('未能识别中心块');
    return;
  }

  const faceIdx = FACE_ORDER.indexOf(faceChar);
  const arr = cubeState.split('');
  data.stickers.forEach((cname, i) => {
    arr[faceIdx * 9 + i] = COLOR_TO_FACE[cname] || '?';
  });
  arr[faceIdx * 9 + 4] = faceChar;
  cubeState = arr.join('');
  scannedFaces.add(faceChar);

  syncCubeViews();

  if (!cubeState.includes('?')) {
    if ((data.raw_faces_count || 0) >= 6) {
      await handleGlobalColorOptimize({ autoSolve: true });
    } else {
      await handleSolve({ autoTriggered: true });
    }
  }
}

// Solver & Playback logic
function clearSolutionUI() {
  solutionBaseState = null;
  solutionSteps = [];
  solutionStages = [];
  currentStepIndex = 0;
  el.solverAlert.classList.add('hidden');
  el.stageBar.classList.add('hidden');
  el.stepSpotlight.classList.add('hidden');
  el.movePills.classList.add('hidden');
  el.btnStepStart.disabled = true;
  el.btnStepPrev.disabled = true;
  el.btnStepNext.disabled = true;
  el.btnStepEnd.disabled = true;
  el.playPauseIcon.innerHTML = ICON_CTRL_SOLVE;
  el.playPauseLabel.textContent = '求解';
}

function showSolverAlert(msg, type = 'error') {
  el.solverAlert.textContent = msg;
  el.solverAlert.className = `alert alert-${type}`;
  el.solverAlert.classList.remove('hidden');
}

async function handleSolve({ autoTriggered = false, fromState = null } = {}) {
  stopPlayback();
  el.solverAlert.classList.add('hidden');

  const targetState = fromState || cubeState;
  const data = await apiPost('/api/solve', { state: targetState, method: solverMethod });
  if (!data.ok) {
    showSolverAlert(data.error || '求解失败', 'error');
    if (autoTriggered) {
      showToast('部分色块有误，可点击贴纸修正');
    }
    return;
  }

  if (data.already_solved) {
    if (data.auto_aligned && data.aligned_state) {
      cubeState = data.aligned_state;
      syncCubeViews();
    }
    clearSolutionUI();
    showSolverAlert('魔方已处于复原状态', 'success');
    return;
  }

  const effectiveState = (data.auto_aligned && data.aligned_state) ? data.aligned_state : targetState;
  solutionBaseState = effectiveState;
  cubeState = effectiveState;
  solutionSteps = data.steps;
  solutionStages = data.stages || [];
  currentStepIndex = 0;

  el.stageBar.classList.toggle('hidden', solutionStages.length === 0);
  el.stepSpotlight.classList.remove('hidden');
  el.movePills.classList.remove('hidden');
  if (el.btnArCoach) el.btnArCoach.disabled = false;

  cube3d.setState(solutionBaseState);
  cube3d.setView('front');
  render2DNet();
  renderColorCounts();
  renderStageBar();
  renderMovePills();
  renderStepSpotlight();
}

function renderStageBar() {
  if (solutionStages.length === 0) {
    el.stageBar.innerHTML = '';
    return;
  }
  el.stageBar.innerHTML = '';
  for (const st of solutionStages) {
    const btn = document.createElement('button');
    btn.className = 'stage-pill';
    if (st.move_count === 0 || currentStepIndex >= st.end_index) {
      btn.classList.add('done');
    } else if (currentStepIndex >= st.start_index && currentStepIndex < st.end_index) {
      btn.classList.add('current');
    }
    const countLabel = st.move_count === 0 ? '0' : String(st.move_count);
    btn.innerHTML = `
      <span class="stage-name">${st.title}</span>
      <span class="stage-count">${countLabel}</span>
    `;
    btn.title = `${st.id}. ${st.title}（${st.move_count} 步）${st.tip ? '：' + st.tip : ''}`;
    btn.addEventListener('click', () => jumpToStep(st.start_index));
    el.stageBar.appendChild(btn);
  }
}

function renderMovePills() {
  el.movePills.innerHTML = '';
  let lastStageId = null;
  let activeEl = null;

  solutionSteps.forEach((step, idx) => {
    if (step.stage_id && step.stage_id !== lastStageId) {
      lastStageId = step.stage_id;
      const div = document.createElement('span');
      div.className = 'stage-divider';
      div.textContent = String(step.stage_id);
      div.title = `${step.stage_id}. ${step.stage_title}`;
      el.movePills.appendChild(div);
    }

    const btn = document.createElement('button');
    btn.className = 'move-pill';
    if (idx < currentStepIndex) btn.classList.add('done');
    if (idx === currentStepIndex) {
      btn.classList.add('current');
      activeEl = btn;
    }
    btn.textContent = step.notation;
    btn.title = `${step.index}. ${step.zh}`;
    btn.addEventListener('click', () => jumpToStep(idx + 1));
    el.movePills.appendChild(btn);
  });

  if (activeEl) {
    activeEl.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
}

function formatMoveCompact(notation) {
  const face = notation[0];
  const suf = notation.slice(1);
  const label = FACE_SHORT_ZH[face] || face;
  if (suf === '2') return { icon: ICON_180, text: `${label} 180°` };
  if (suf === "'") return { icon: ICON_CCW, text: `${label} 90°` };
  return { icon: ICON_CW, text: `${label} 90°` };
}

function renderStepSpotlight() {
  if (solutionSteps.length === 0) return;

  if (currentStepIndex >= solutionSteps.length) {
    el.stepNotation.textContent = 'OK';
    el.stepDirIcon.innerHTML = ICON_CHECK;
    el.stepFaceShort.textContent = '复原';
    el.stepProgress.textContent = `${solutionSteps.length} / ${solutionSteps.length}`;
    el.stepSpotlight.title = '已完成复原';
  } else {
    const active = currentStepIndex === 0
      ? solutionSteps[0]
      : solutionSteps[currentStepIndex - 1];
    const mv = formatMoveCompact(active.notation);
    el.stepNotation.textContent = active.notation;
    el.stepDirIcon.innerHTML = mv.icon;
    el.stepFaceShort.textContent = mv.text;
    const shownIdx = currentStepIndex === 0 ? 1 : currentStepIndex;
    el.stepProgress.textContent = `${shownIdx} / ${solutionSteps.length}`;
    el.stepSpotlight.title = active.zh;
  }

  renderStageBar();
  el.btnStepPrev.disabled = currentStepIndex <= 0;
  el.btnStepStart.disabled = currentStepIndex <= 0;
  el.btnStepNext.disabled = currentStepIndex >= solutionSteps.length;
  el.btnStepEnd.disabled = currentStepIndex >= solutionSteps.length;
  el.playPauseIcon.innerHTML = isPlaying ? ICON_CTRL_PAUSE : ICON_CTRL_PLAY;
  el.playPauseLabel.textContent = isPlaying ? '暂停' : '播放';
}

async function stepForward() {
  if (currentStepIndex >= solutionSteps.length || cube3d.isAnimating) return false;
  const step = solutionSteps[currentStepIndex];
  currentStepIndex += 1;
  renderMovePills();
  renderStepSpotlight();
  await cube3d.animateMove(step.notation);
  cubeState = cube3d.getState();
  render2DNet();
  renderColorCounts();
  return true;
}

async function stepBackward() {
  if (currentStepIndex <= 0 || cube3d.isAnimating) return false;
  stopPlayback();
  currentStepIndex -= 1;
  const step = solutionSteps[currentStepIndex];
  renderMovePills();
  renderStepSpotlight();
  await cube3d.animateMove(invertMove(step.notation));
  cubeState = cube3d.getState();
  render2DNet();
  renderColorCounts();
  return true;
}

async function jumpToStep(targetIndex) {
  if (!solutionBaseState) return;
  stopPlayback();
  targetIndex = Math.max(0, Math.min(solutionSteps.length, targetIndex));
  if (pictureModeActive && pictureScrambleMoves.length > 0) {
    await cube3d.setPictureScramble(pictureScrambleMoves);
  } else {
    cube3d.setState(solutionBaseState);
  }
  for (let i = 0; i < targetIndex; i++) {
    await cube3d.animateMove(solutionSteps[i].notation, { instant: true });
  }
  currentStepIndex = targetIndex;
  cubeState = cube3d.getState();
  render2DNet();
  renderColorCounts();
  renderMovePills();
  renderStepSpotlight();
}

function stopPlayback() {
  isPlaying = false;
  clearTimeout(playTimer);
  playTimer = null;
  if (solutionSteps.length > 0) renderStepSpotlight();
}

async function togglePlay() {
  if (solutionSteps.length === 0) return;
  if (isPlaying) {
    stopPlayback();
    return;
  }
  if (currentStepIndex >= solutionSteps.length) {
    await jumpToStep(0);
  }
  isPlaying = true;
  renderStepSpotlight();

  const tick = async () => {
    if (!isPlaying) return;
    if (currentStepIndex >= solutionSteps.length) {
      stopPlayback();
      return;
    }
    await stepForward();
    if (!isPlaying) return;
    const pauseMs = Math.round(240 / parseFloat(el.speedSlider.value));
    playTimer = setTimeout(tick, pauseMs);
  };
  tick();
}

// Button bindings
el.btnCapture.addEventListener('click', handleCaptureFace);

el.btnAutoscan.addEventListener('click', async () => {
  togglingAutoscan = true;
  const nextEnabled = !(latestCamStatus && latestCamStatus.auto_scan_mode);
  el.btnAutoscan.classList.toggle('active', nextEnabled);
  el.btnAutoscan.querySelector('span').textContent = nextEnabled ? '自动录入' : '手动录入';
  try {
    const s = await apiPost('/api/autoscan/toggle', { enabled: nextEnabled });
    latestCamStatus = s;
    renderCameraStatus(s);
  } finally {
    togglingAutoscan = false;
  }
});

el.btnDetectorMode.addEventListener('click', async () => {
  const modes = [];
  if (latestCamStatus && latestCamStatus.yolo_available) modes.push('yolo');
  if (latestCamStatus && latestCamStatus.triface_available) modes.push('triface');
  modes.push('opencv');
  const cur = (latestCamStatus && latestCamStatus.detector_mode) || 'opencv';
  const nextMode = modes[(modes.indexOf(cur) + 1) % modes.length];
  const s = await apiPost('/api/detector/mode', { mode: nextMode });
  latestCamStatus = s;
  renderCameraStatus(s);
});

el.btnCamToggle.addEventListener('click', async () => {
  if (latestCamStatus && latestCamStatus.camera_running) {
    await apiPost('/api/camera/stop');
  } else {
    await apiPost('/api/camera/start');
    el.videoFeed.src = `/api/video_feed?t=${Date.now()}`;
  }
  pollStatus();
});

el.btnCamResume.addEventListener('click', async () => {
  await apiPost('/api/camera/start');
  el.videoFeed.src = `/api/video_feed?t=${Date.now()}`;
  pollStatus();
});

el.btnCalStart.addEventListener('click', async () => {
  const s = await apiPost('/api/calibrate/start');
  renderCameraStatus(s);
});

el.btnCalSample.addEventListener('click', async () => {
  const res = await apiPost('/api/calibrate/sample');
  if (!res.ok) {
    showToast(res.error || '采样失败');
    return;
  }
  renderCameraStatus(res);
  if (res.finished) {
    showToast('颜色校准已保存');
  }
});

el.btnCalCancel.addEventListener('click', async () => {
  const s = await apiPost('/api/calibrate/cancel');
  renderCameraStatus(s);
});

el.btnCalReset.addEventListener('click', async () => {
  const s = await apiPost('/api/calibrate/reset');
  renderCameraStatus(s);
  showToast('已恢复默认配色');
});

el.btnScramble.addEventListener('click', async () => {
  if (pictureModeActive) exitPictureMode();
  const data = await apiPost('/api/scramble', { length: 18 });
  if (data.ok) {
    setFullCubeState(data.state, { markAllScanned: true });
    await handleSolve();
  }
});

function renderPicFaceGrid(container, b64Map, kcArr = null) {
  if (!container) return;
  container.innerHTML = '';
  FACE_ORDER.forEach((f, idx) => {
    const wrap = document.createElement('div');
    wrap.className = 'pic-face-thumb';
    const img = document.createElement('img');
    img.src = b64Map[f] || '';
    img.alt = `Face ${f}`;
    img.tabIndex = 0;
    img.onclick = () => {
      const preview = document.getElementById('art-preview');
      preview.querySelector('img').src = img.src;
      preview.onclick = () => preview.close();
      preview.showModal();
    };
    img.onkeydown = e => { if (e.key === 'Enter') img.click(); };
    const tag = document.createElement('span');
    tag.className = 'pic-face-tag';
    tag.textContent = kcArr ? `${f} (${((4 - kcArr[idx]) % 4) * 90}°)` : f;
    wrap.appendChild(img);
    wrap.appendChild(tag);
    container.appendChild(wrap);
  });
}

async function enterPictureMode() {
  const generation = ++pictureGeneration;
  el.btnPicScramble.disabled = true;
  el.btnMethodToggle.disabled = true;
  stopPlayback();
  clearSolutionUI();
  document.body.classList.add('art-mode');
  const theme = document.getElementById('theme-stylesheet');
  if (theme) theme.disabled = true;
  pictureModeActive = true;
  pictureHasScramble = false;
  pictureSession = null;
  pictureScrambleMoves = [];
  if (el.btnPictureMode) el.btnPictureMode.classList.add('active');
  if (el.pictureLabCard) el.pictureLabCard.classList.remove('hidden');
  if (el.btnPicSolve) el.btnPicSolve.disabled = true;
  if (el.picGallery) el.picGallery.classList.add('hidden');
  if (el.picMetrics) {
    el.picMetrics.className = 'pic-metrics';
    el.picMetrics.textContent = '选择图案并打乱。盲拼完成后，可切换平面和浮雕，点击播放查看复原过程。';
  }
  const ds = el.picDataset ? el.picDataset.value : 'art';
  const urls = {};
  for (const f of FACE_ORDER) urls[f] = `/assets/picture_cube/${ds}/${f}.jpg`;
  await cube3d.enablePictureMode(urls, { inset: 0.02 });
  if (generation !== pictureGeneration) return;
  el.btnPicScramble.disabled = false;
  await cube3d.setPictureScramble([]);
  cubeState = SOLVED_STATE;
  render2DNet();
  renderColorCounts();
}

function exitPictureMode() {
  if (!pictureModeActive) return;
  stopPlayback();
  clearSolutionUI();
  pictureGeneration++;
  el.btnMethodToggle.disabled = false;
  document.body.classList.remove('art-mode');
  const theme = document.getElementById('theme-stylesheet');
  if (theme) theme.disabled = false;
  pictureModeActive = false;
  pictureHasScramble = false;
  pictureSession = null;
  pictureScrambleMoves = [];
  cube3d.disablePictureMode();
  if (el.btnPictureMode) el.btnPictureMode.classList.remove('active');
  if (el.pictureLabCard) el.pictureLabCard.classList.add('hidden');
  syncCubeViews();
}

async function handlePictureScramble() {
  const generation = ++pictureGeneration;
  pictureSession = null;
  pictureHasScramble = false;
  stopPlayback();
  clearSolutionUI();
  const dataset = el.picDataset ? el.picDataset.value : 'art';
  const regime = el.picRegime ? el.picRegime.value : 'flush';
  const bezel_px = regime === 'flush' ? 0 : 6;
  const lighting_jitter = regime === 'bezel_light';

  el.btnPicScramble.disabled = true;
  el.btnPicSolve.disabled = true;
  el.picMetrics.className = 'pic-metrics';
  el.picMetrics.textContent = '正在打乱 3D 图案超级魔方并渲染 54 块独立贴纸...';

  try {
    const res = await apiPost('/api/picture_cube/scramble', {
      dataset,
      length: 20,
      bezel_px,
      lighting_jitter,
    });
    if (generation !== pictureGeneration) return;
    if (!res.ok) {
      showToast(res.error || '打乱失败');
      return;
    }
    pictureSession = res.session_id;
    pictureScrambleMoves = res.scramble_moves || [];
    pictureHasScramble = true;
    await cube3d.enablePictureMode(res.face_urls, { inset: bezel_px > 0 ? 0.06 : 0.02 });
    if (generation !== pictureGeneration) return;
    await cube3d.setPictureScramble(pictureScrambleMoves);
    cubeState = cube3d.getState();
    render2DNet();
    renderColorCounts();

    renderPicFaceGrid(el.picGridInput, res.scrambled_faces_b64);
    if (el.picGridRecon) {
      el.picGridRecon.innerHTML = '<div style="grid-column:1/-1;font-size:11px;color:var(--muted);padding:18px 6px;text-align:center;">等待点击「无原图盲拼求解」...</div>';
    }
    if (el.picGallery) el.picGallery.classList.remove('hidden');
    el.btnPicSolve.disabled = false;
    el.picMetrics.textContent = `已随机打乱 20 步（${el.picDataset.selectedOptions[0].textContent} · ${bezel_px}px 黑缝${lighting_jitter ? ' + 跨面光照偏移' : ''}）。接下来 AI 只接收左侧 54 块碎片，完全看不到原图和打乱历史！`;
  } catch (err) {
    el.picMetrics.textContent = '打乱失败 · '+err.message;
  } finally {
    if (generation === pictureGeneration) el.btnPicScramble.disabled = false;
  }
}

async function handlePictureBlindSolve() {
  if (!pictureHasScramble || el.btnPicSolve.disabled) return;
  const generation = pictureGeneration;
  stopPlayback();
  const mode = el.picMode ? el.picMode.value : 'li_mgc_semantic';
  el.btnPicSolve.disabled = true;
  el.picMetrics.className = 'pic-metrics';
  el.picMetrics.textContent = '正在匹配 54 块碎片、重建高清画面并生成整面浮雕…';

  try {
    const id = pictureSession;
    el.btnPicScramble.disabled = true;
    const res = await apiPost('/api/picture_cube/blind_solve', { mode, use_ecc: true, session_id: id });
    if (!pictureModeActive || id !== pictureSession) return;
    if (!res.ok || !res.solve_result || !res.solve_result.ok) {
      el.picMetrics.className = 'pic-metrics warn';
      el.picMetrics.textContent = `盲拼求解失败：${(res.solve_result && res.solve_result.error) || res.error || '未知错误'}`;
      return;
    }

    renderPicFaceGrid(el.picGridRecon, res.reconstructed_faces_b64, res.inferred_kc);
    const m = res.metrics || {};
    const sr = res.solve_result;
    el.picMetrics.className = m.exact_54 ? 'pic-metrics ok' : 'pic-metrics warn';
    el.picMetrics.textContent = (m.exact_54
      ? '54 / 54 枚贴纸的位置和朝向全部正确'
      : `正确 ${m.exact_stickers} / 54 枚 · 中心朝向 ${m.center_matches} / 6，结果与原图有差异`) +
      ` · 复原 ${sr.count} 步 · 求解 ${(res.timings_ms.total / 1000).toFixed(2)} 秒`;

    // Inverse predicted moves bind each reconstructed cell to the observed slot.
    // Never use the original artwork or the simulator history for solution playback.
    pictureScrambleMoves = sr.moves.slice().reverse().map(invertMove);
    await cube3d.enablePictureMode(res.reconstructed_faces_b64, {inset: 0});
    if (!pictureModeActive || id !== pictureSession) return;
    await cube3d.buildRelief(res.height_maps, Number(document.getElementById('pic-relief').value));
    if (!pictureModeActive || id !== pictureSession) return;
    el.picMetrics.textContent += ' · ' + (res.fallback || el.picMode.selectedOptions[0].textContent.split(' · ')[0]) + ' · ' +
      (cube3d.useCanvasFallback ? 'WebGL 不可用，仅展示二维图案' : res.depth_source);

    solutionBaseState = res.kociemba_string;
    cubeState = res.kociemba_string;
    solutionSteps = sr.steps || [];
    // Simplification merges turns across the two solver phases.
    solutionStages = [{id: 1, title: '图案复原', move_count: sr.count, start_index: 0,
      end_index: sr.count, tip: '按合并后的转动序列复原棱块、角块与中心图案'}];
    currentStepIndex = 0;

    el.stageBar.classList.remove('hidden');
    el.stepSpotlight.classList.remove('hidden');
    el.movePills.classList.remove('hidden');
    await cube3d.setPictureScramble(pictureScrambleMoves);
    cube3d.setView('front');
    render2DNet();
    renderColorCounts();
    renderStageBar();
    renderMovePills();
    renderStepSpotlight();
    showToast(m.exact_54 ? '盲拼 54/54 精确命中！点击「播放」观看 3D 图案魔方复原' : '盲拼完成，可点击「播放」查看复原过程');
  } catch (err) {
    el.picMetrics.textContent = '图案重建失败 · ' + err.message;
  } finally {
    if (generation === pictureGeneration) {
      el.btnPicScramble.disabled = false;
      el.btnPicSolve.disabled = !pictureHasScramble;
    }
  }
}

if (el.btnPictureMode) {
  el.btnPictureMode.addEventListener('click', () => {
    if (pictureModeActive) exitPictureMode();
    else enterPictureMode();
  });
}
document.getElementById('pic-relief').addEventListener('change', e => cube3d.setRelief(Number(e.target.value)));
if (el.btnPicExit) el.btnPicExit.addEventListener('click', exitPictureMode);
if (el.btnPicScramble) el.btnPicScramble.addEventListener('click', handlePictureScramble);
if (el.btnPicSolve) el.btnPicSolve.addEventListener('click', handlePictureBlindSolve);
if (el.picDataset) {
  el.picDataset.addEventListener('change', () => {
    if (pictureModeActive) enterPictureMode();
  });
}

function updateCvInspectMeta(s) {
  if (!el.cvInspectMeta) return;
  const parts = [];
  if (s && s.latest_glare_removed > 0) {
    parts.push(`RPCA 去高光 Δ=${s.latest_glare_removed}`);
  }
  const gs = lastGainStats || (s && s.latest_gain_stats);
  if (gs && gs.ok) {
    parts.push(`曝光均衡 +${gs.consistency_gain_pct}%`);
  }
  if (lastEccRescuedSlots.size > 0) {
    parts.push(`ECC 纠错 ${lastEccRescuedSlots.size} 格`);
  }
  if (s && s.tta_active) {
    parts.push(`TTA 已适应 ${s.tta_adapted_cubes} 颗`);
  }
  el.cvInspectMeta.textContent = parts.length > 0
    ? parts.join(' · ')
    : '扫描录入后显示 RPCA 去高光分解、曝光均衡与不确定度热力';
}

el.btnResetEmpty.addEventListener('click', async () => {
  if (pictureModeActive) exitPictureMode();
  lastUncertainty54 = null;
  lastEccRescuedSlots = new Set();
  lastGainStats = null;
  textureModeEnabled = false;
  cube3d.clearFaceTextures();
  if (el.btnTextureMode) {
    el.btnTextureMode.disabled = true;
    el.btnTextureMode.classList.remove('active');
  }
  if (el.rpcaPreview) el.rpcaPreview.classList.add('hidden');
  setFullCubeState(createEmptyState(), { markAllScanned: false });
  await apiPost('/api/autoscan/reset');
  updateCvInspectMeta(null);
});

el.btnResetSolved.addEventListener('click', () => {
  if (pictureModeActive) {
    enterPictureMode();
    return;
  }
  setFullCubeState(SOLVED_STATE, { markAllScanned: true });
});

function toggleSolverMethod() {
  solverMethod = solverMethod === 'lbl' ? 'kociemba' : 'lbl';
  el.btnMethodToggle.dataset.method = solverMethod;
  el.methodToggleLabel.textContent = solverMethod === 'lbl' ? '层先法' : '最短解';

  const base = solutionBaseState || (!cubeState.includes('?') ? cubeState : null);
  if (base && base !== SOLVED_STATE) {
    handleSolve({ fromState: base });
  }
}

if (el.btnArCoach) {
  el.btnArCoach.addEventListener('click', async () => {
    if (arCoachActive) {
      await apiPost('/api/coach/stop');
      arCoachActive = false;
      el.btnArCoach.classList.remove('active');
      showToast('已关闭 AR 闭环跟拧');
      return;
    }
    if (!solutionBaseState || solutionSteps.length === 0) {
      showToast('请先扫描并求解魔方');
      return;
    }
    const moves = solutionSteps.map((s) => s.notation);
    const res = await apiPost('/api/coach/start', {
      base_state: solutionBaseState,
      moves,
      step_index: currentStepIndex,
      method: solverMethod,
      stages: solutionStages,
    });
    if (res.ok) {
      arCoachActive = true;
      el.btnArCoach.classList.add('active');
      showToast('已开启 3D AR 闭环跟拧：拧对自动跳步，拧错自动抓包重规划');
    } else {
      showToast(res.error || '无法开启 AR 跟拧');
    }
  });
}

el.btnMethodToggle.addEventListener('click', toggleSolverMethod);

if (el.btnTextureMode) {
  el.btnTextureMode.addEventListener('click', () => {
    textureModeEnabled = !textureModeEnabled;
    cube3d.setTextureMode(textureModeEnabled);
    el.btnTextureMode.classList.toggle('active', textureModeEnabled);
  });
}

if (el.btnCvInspect) {
  el.btnCvInspect.addEventListener('click', () => {
    cvInspectEnabled = !cvInspectEnabled;
    el.btnCvInspect.classList.toggle('active', cvInspectEnabled);
    if (el.cvInspectDrawer) el.cvInspectDrawer.classList.toggle('hidden', !cvInspectEnabled);
    if (cvInspectEnabled && latestCamStatus && latestCamStatus.has_rpca_preview && el.rpcaPreview) {
      el.rpcaPreview.src = `/api/rpca_latest.jpg?t=${Date.now()}`;
      el.rpcaPreview.classList.remove('hidden');
    }
    updateCvInspectMeta(latestCamStatus);
    render2DNet();
  });
}

el.btnViewFront.addEventListener('click', () => cube3d.setView('front'));
el.btnViewBottom.addEventListener('click', () => cube3d.setView('bottom'));
el.btnViewBack.addEventListener('click', () => cube3d.setView('back'));

el.btnStepStart.addEventListener('click', () => jumpToStep(0));
el.btnStepEnd.addEventListener('click', () => jumpToStep(solutionSteps.length));
el.btnStepPrev.addEventListener('click', () => stepBackward());
el.btnStepNext.addEventListener('click', () => {
  stopPlayback();
  stepForward();
});
el.btnPlayPause.addEventListener('click', () => {
  if (solutionSteps.length === 0) {
    if (pictureModeActive) {
      if (pictureHasScramble) handlePictureBlindSolve();
      else showToast('请先打乱图案');
      return;
    }
    handleSolve();
  } else {
    togglePlay();
  }
});

el.speedSlider.addEventListener('input', () => {
  const val = parseFloat(el.speedSlider.value);
  el.speedLabel.textContent = `${val.toFixed(1)}x`;
  cube3d.setSpeed(val);
});

// Keyboard shortcuts
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

  if (e.code === 'Space') {
    e.preventDefault();
    if (latestCamStatus && latestCamStatus.calibrate_mode) {
      el.btnCalSample.click();
    } else if (latestCamStatus && latestCamStatus.detected) {
      handleCaptureFace();
    } else if (solutionSteps.length > 0) {
      togglePlay();
    }
    return;
  }

  if (e.key === 'c' || e.key === 'C') {
    if (latestCamStatus && latestCamStatus.calibrate_mode) {
      el.btnCalCancel.click();
    } else {
      el.btnCalStart.click();
    }
    return;
  }

  if (e.key === 'ArrowRight' && solutionSteps.length > 0) {
    stopPlayback();
    stepForward();
    return;
  }
  if (e.key === 'ArrowLeft' && solutionSteps.length > 0) {
    stepBackward();
    return;
  }

  const upper = e.key.toUpperCase();
  if (FACE_ORDER.includes(upper) && !e.ctrlKey && !e.metaKey && !e.altKey) {
    const notation = e.shiftKey ? `${upper}'` : upper;
    handleManualTurn(notation);
  }
});

// Boot
const _urlParams = new URLSearchParams(window.location.search);
const _isPreviewMode = _urlParams.get('preview') === '1';
initLivePreviewGrid();
initBrushPalette();
initManualTurnButtons();
clearSolutionUI();
syncCubeViews();
if (_isPreviewMode) {
  // Clean static showcase mode (zero MJPEG sockets -> instant crisp multi-theme rendering)
  const previewCamSvg = "data:image/svg+xml," + encodeURIComponent(
    `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 320 240'>
      <defs>
        <linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>
          <stop offset='0%' stop-color='#26333d'/>
          <stop offset='100%' stop-color='#18222a'/>
        </linearGradient>
      </defs>
      <rect width='320' height='240' fill='url(#g)'/>
      <g transform='translate(100,60)'>
        <rect x='0' y='0' width='120' height='120' rx='8' fill='#10171d' stroke='#4ade80' stroke-width='2.5'/>
        <rect x='8' y='8' width='32' height='32' rx='4' fill='#f8fafc'/>
        <rect x='44' y='8' width='32' height='32' rx='4' fill='#ef4444'/>
        <rect x='80' y='8' width='32' height='32' rx='4' fill='#2563eb'/>
        <rect x='8' y='44' width='32' height='32' rx='4' fill='#f97316'/>
        <rect x='44' y='44' width='32' height='32' rx='4' fill='#16a34a'/>
        <rect x='80' y='44' width='32' height='32' rx='4' fill='#facc15'/>
        <rect x='8' y='80' width='32' height='32' rx='4' fill='#2563eb'/>
        <rect x='44' y='80' width='32' height='32' rx='4' fill='#f8fafc'/>
        <rect x='80' y='80' width='32' height='32' rx='4' fill='#ef4444'/>
        <circle cx='0' cy='0' r='4' fill='#ef4444'/>
        <circle cx='120' cy='0' r='4' fill='#4ade80'/>
        <circle cx='120' cy='120' r='4' fill='#38bdf8'/>
        <circle cx='0' cy='120' r='4' fill='#facc15'/>
      </g>
    </svg>`
  );
  const previewWarpSvg = "data:image/svg+xml," + encodeURIComponent(
    `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 96 96'>
      <rect width='96' height='96' fill='#10171d'/>
      <rect x='4' y='4' width='26' height='26' rx='3' fill='#f8fafc'/>
      <rect x='35' y='4' width='26' height='26' rx='3' fill='#ef4444'/>
      <rect x='66' y='4' width='26' height='26' rx='3' fill='#2563eb'/>
      <rect x='4' y='35' width='26' height='26' rx='3' fill='#f97316'/>
      <rect x='35' y='35' width='26' height='26' rx='3' fill='#16a34a'/>
      <rect x='66' y='35' width='26' height='26' rx='3' fill='#facc15'/>
      <rect x='4' y='66' width='26' height='26' rx='3' fill='#2563eb'/>
      <rect x='35' y='66' width='26' height='26' rx='3' fill='#f8fafc'/>
      <rect x='66' y='66' width='26' height='26' rx='3' fill='#ef4444'/>
    </svg>`
  );
  el.videoFeed.src = previewCamSvg;
  el.warpedFeed.src = previewWarpSvg;
  el.videoPlaceholder.classList.add('hidden');
  el.camBadge.className = 'badge badge-ok';
  el.camBadge.textContent = 'YOLO 92% · 6.1ms';
  el.poseText.textContent = '28.4cm · -12°/18°/2°';
  el.stabilityBarFill.style.width = '82%';
  el.btnCapture.disabled = false;
  const demoColors = ['white', 'red', 'blue', 'orange', 'green', 'yellow', 'blue', 'white', 'red'];
  const cells = el.livePreviewGrid.children;
  demoColors.forEach((cname, i) => {
    const fc = COLOR_TO_FACE[cname] || '?';
    if (cells[i]) cells[i].style.background = FACE_META[fc].css;
  });
  apiPost('/api/scramble', { length: 18 }).then((data) => {
    if (data && data.ok) {
      setFullCubeState(data.state, { markAllScanned: true });
      handleSolve();
    }
  });
} else {
  const connectStream = () => {
    el.videoFeed.src = `/api/video_feed?t=${Date.now()}`;
    el.warpedFeed.src = `/api/warped_latest.jpg?t=${Date.now()}`;
  };
  const disconnectStream = () => {
    el.videoFeed.removeAttribute('src');
    el.videoFeed.src = '';
  };

  if (!document.hidden) {
    connectStream();
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      // Release MJPEG socket immediately when switching tabs so Chrome's 6-connection pool never stalls!
      disconnectStream();
    } else {
      connectStream();
      pollStatus();
    }
  });
  window.addEventListener('beforeunload', disconnectStream);

  pollStatus();
  setInterval(pollStatus, 180);
}

if (new URLSearchParams(location.search).get('art') === '1') enterPictureMode();
