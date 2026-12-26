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
let currentStepIndex = 0; // 0 = scrambled start, solutionSteps.length = solved
let isPlaying = false;
let playTimer = null;

// Live camera state
let latestCamStatus = null;
let lastProcessedAutoSeq = 0;
let lastProcessedTwinSeq = 0;
let lastTextureVersion = -1;
let capturedTextureFaces = [];
let textureModeEnabled = false;
let liveTrackActive = false;
let togglingAutoscan = false;

// DOM elements
const el = {
  globalPill: document.getElementById('global-status-pill'),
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
  poseText: document.getElementById('pose-text'),
  flowDirText: document.getElementById('flow-dir-text'),
  stabilityBarFill: document.getElementById('stability-bar-fill'),
  cvTopoNote: document.getElementById('cv-topo-note'),
  btnGlobalColor: document.getElementById('btn-global-color'),
  globalColorBanner: document.getElementById('global-color-banner'),
  calibratePanel: document.getElementById('calibrate-panel'),
  calibratePrompt: document.getElementById('calibrate-prompt'),
  calibrateProgress: document.getElementById('calibrate-progress'),
  calibrateChips: document.getElementById('calibrate-chips'),
  scanControls: document.getElementById('scan-controls'),
  livePreviewGrid: document.getElementById('live-preview-grid'),
  liveFaceLabel: document.getElementById('live-face-label'),
  calStatusText: document.getElementById('calibration-status-text'),
  btnCapture: document.getElementById('btn-capture'),
  btnCalStart: document.getElementById('btn-cal-start'),
  btnCalSample: document.getElementById('btn-cal-sample'),
  btnCalCancel: document.getElementById('btn-cal-cancel'),
  btnCalReset: document.getElementById('btn-cal-reset'),
  colorCountBar: document.getElementById('color-count-bar'),
  net2d: document.getElementById('net-2d'),
  cubeContainer: document.getElementById('cube-3d-container'),
  brushPalette: document.getElementById('brush-palette'),
  btnTextureMode: document.getElementById('btn-texture-mode'),
  btnLiveTrack: document.getElementById('btn-live-track'),
  liveTrackBar: document.getElementById('live-track-bar'),
  liveTrackStatus: document.getElementById('live-track-status'),
  liveTrackHistory: document.getElementById('live-track-history'),
  btnViewFront: document.getElementById('btn-view-front'),
  btnViewBottom: document.getElementById('btn-view-bottom'),
  btnViewBack: document.getElementById('btn-view-back'),
  btnScramble: document.getElementById('btn-scramble'),
  btnResetEmpty: document.getElementById('btn-reset-empty'),
  btnResetSolved: document.getElementById('btn-reset-solved'),
  btnMethodLbl: document.getElementById('btn-method-lbl'),
  btnMethodKociemba: document.getElementById('btn-method-kociemba'),
  btnSolve: document.getElementById('btn-solve'),
  solutionSummary: document.getElementById('solution-summary'),
  solverAlert: document.getElementById('solver-alert'),
  stageBar: document.getElementById('stage-bar'),
  stepSpotlight: document.getElementById('step-spotlight'),
  stepNotation: document.getElementById('step-notation'),
  stepProgress: document.getElementById('step-progress'),
  stepZh: document.getElementById('step-zh'),
  stepStageTip: document.getElementById('step-stage-tip'),
  playerControls: document.getElementById('player-controls'),
  btnStepStart: document.getElementById('btn-step-start'),
  btnStepPrev: document.getElementById('btn-step-prev'),
  btnPlayPause: document.getElementById('btn-play-pause'),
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
  el.toast.textContent = msg;
  el.toast.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.add('hidden'), 2600);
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
      showToast('先在下方选一个画笔颜色，再点击贴纸即可手动修色');
      return;
    }
    if (isCenter) {
      showToast('中心块颜色位置固定，不可修改');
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
  // Mark face as scanned if all 9 cells of that face are filled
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
  if (liveTrackActive) {
    if (cubeState.includes('?')) {
      apiPost('/api/live_track/stop').catch(() => {});
      liveTrackActive = false;
    } else {
      apiPost('/api/live_track/sync', { state: cubeState }).catch(() => {});
    }
  }
  syncCubeViews();
}

function syncCubeViews() {
  cube3d.setState(cubeState);
  render2DNet();
  renderColorCounts();
  updateGlobalPill();
}

function updateGlobalPill() {
  if (solutionSteps.length > 0) {
    el.globalPill.textContent = `已求解 · 共 ${solutionSteps.length} 步`;
    el.globalPill.classList.add('ready');
    return;
  }
  const filledFaces = FACE_ORDER.filter((_, i) => !cubeState.slice(i * 9, i * 9 + 9).includes('?')).length;
  el.globalPill.textContent = `已录入 ${filledFaces}/6 面`;
  el.globalPill.classList.toggle('ready', filledFaces === 6);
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
  viewBtn.textContent = '👀 仅浏览';
  viewBtn.addEventListener('click', () => selectBrush(null));
  el.brushPalette.appendChild(viewBtn);

  for (const f of FACE_ORDER) {
    const btn = document.createElement('button');
    btn.className = 'brush-btn';
    btn.dataset.brush = f;
    btn.innerHTML = `<span class="dot" style="background:${FACE_META[f].css}"></span>${FACE_META[f].name}`;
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
  if (liveTrackActive && !cubeState.includes('?')) {
    apiPost('/api/live_track/sync', { state: cubeState }).catch(() => {});
  }
  render2DNet();
  renderColorCounts();
  updateGlobalPill();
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
    chip.innerHTML = `
      <span class="swatch" style="background:${FACE_META[f].css}"></span>
      <span>${FACE_META[f].name[0]} ${c}/9</span>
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
        cell.style.color = item.face === 'B' || item.face === 'R' ? 'rgba(255,255,255,0.85)' : 'rgba(0,0,0,0.6)';
      }
      cell.addEventListener('click', () => {
        if (isCenter) {
          showToast('中心块固定，不可修改');
          return;
        }
        if (selectedBrush) {
          paintSticker(slot, selectedBrush);
        } else {
          // Cycle color on click if no brush selected
          const nextIdx = (FACE_ORDER.indexOf(ch) + 1) % FACE_ORDER.length;
          paintSticker(slot, FACE_ORDER[nextIdx]);
        }
      });
      faceBox.appendChild(cell);
    }
    el.net2d.appendChild(faceBox);
  }
}

// Camera status polling
async function pollStatus() {
  try {
    const res = await fetch('/api/status');
    const status = await res.json();
    latestCamStatus = status;
    renderCameraStatus(status);
  } catch {
    el.camBadge.className = 'badge badge-err';
    el.camBadge.textContent = '服务离线';
  }
}

function renderCameraStatus(s) {
  if (!s.camera_running) {
    el.camBadge.className = 'badge badge-muted';
    el.camBadge.textContent = '已暂停';
    el.btnCamToggle.textContent = '开启摄像头';
    el.videoPlaceholder.classList.remove('hidden');
    el.videoPlaceholderText.textContent = s.camera_error || '摄像头已暂停（仍可自由操作右侧 3D 魔方）';
    el.btnCapture.disabled = true;
    return;
  }

  if (!s.camera_ok) {
    el.camBadge.className = 'badge badge-err';
    el.camBadge.textContent = '未就绪';
    el.btnCamToggle.textContent = '重试开启';
    el.videoPlaceholder.classList.remove('hidden');
    el.videoPlaceholderText.textContent = s.camera_error || '正在初始化摄像头...';
    el.btnCapture.disabled = true;
    return;
  }

  el.videoPlaceholder.classList.add('hidden');
  el.btnCamToggle.textContent = '暂停摄像头';

  if (s.detected) {
    el.camBadge.className = 'badge badge-ok';
    if (s.detector_mode === 'triface') {
      const okTag = s.triface_chirality_ok ? '✓' : '!';
      el.camBadge.textContent = `3面7点 ${Math.round((s.yolo_conf || 0) * 100)}% ${okTag} · ${s.detect_latency_ms}ms`;
    } else if (s.detector_mode === 'yolo') {
      el.camBadge.textContent = `YOLO ${Math.round((s.yolo_conf || 0) * 100)}% · ${s.detect_latency_ms}ms`;
    } else {
      el.camBadge.textContent = `OpenCV · ${s.detect_latency_ms}ms`;
    }
  } else {
    el.camBadge.className = 'badge badge-warn';
    el.camBadge.textContent = s.detector_mode === 'triface' ? '请斜举露出3面' : '等待魔方入镜';
  }

  el.logoHint.classList.toggle('hidden', !(s.detected && s.reconstructed_center));

  // CV Pipeline Telemetry (Tri-Face 7-kp / Single YOLO / OpenCV + Homography + Optical Flow)
  el.btnDetectorMode.classList.remove('opencv', 'triface');
  if (s.detector_mode === 'triface') {
    el.btnDetectorMode.classList.add('triface');
    el.btnDetectorMode.textContent = '💎 2拍三面';
  } else if (s.detector_mode === 'yolo') {
    el.btnDetectorMode.textContent = '🧠 单面YOLO';
  } else {
    el.btnDetectorMode.classList.add('opencv');
    el.btnDetectorMode.textContent = '📐 OpenCV';
  }
  el.btnDetectorMode.disabled = !(s.yolo_available || s.triface_available);

  // Sync real-photo UV textures whenever backend captures/updates canonical fused textures
  const texList = Array.isArray(s.captured_textures) ? s.captured_textures : [];
  capturedTextureFaces = texList;
  if (typeof s.texture_version === 'number' && s.texture_version !== lastTextureVersion) {
    lastTextureVersion = s.texture_version;
    if (texList.length === 0) {
      cube3d.clearFaceTextures();
      textureModeEnabled = false;
    } else {
      for (const fc of texList) {
        cube3d.setFaceTexture(fc, `/api/textures/${fc}.jpg?v=${s.texture_version}`);
      }
    }
  }
  updateTextureButtonUI();

  if (!togglingAutoscan) {
    const on = Boolean(s.auto_scan_mode);
    el.btnAutoscan.classList.toggle('active', on);
    el.btnAutoscan.textContent = s.detector_mode === 'triface'
      ? (on ? '🤖 多面自动填表：已开启' : '🤖 多面自动填表：已关闭')
      : (on ? '🤖 自动旋转填表：已开启' : '🤖 自动旋转填表：已关闭');
  }
  if (s.pose) {
    const [p, y, r] = s.pose.euler_deg;
    const pnpTag = s.detector_mode === 'triface' ? '7点3D' : '4点';
    el.poseText.textContent = `${pnpTag} Z=${s.pose.distance_cm}cm · ${p}°/${y}°/${r}° · ${s.pose.reproj_err_px}px`;
  } else {
    el.poseText.textContent = '等待 PnP 锁定';
  }

  liveTrackActive = Boolean(s.live_track_active);
  el.btnLiveTrack.classList.toggle('active', liveTrackActive);
  el.btnLiveTrack.textContent = liveTrackActive ? '🪞 实时跟转中（点此关闭）' : '🪞 实时跟转同步';
  el.liveTrackBar.classList.toggle('hidden', !liveTrackActive);

  if (liveTrackActive) {
    el.liveTrackStatus.textContent = s.live_track_hint || '🪞 数字孪生同步中';
    el.cvTopoNote.textContent = s.live_track_hint || '🪞 数字孪生同步中';
    if (typeof s.live_track_progress === 'number') {
      el.stabilityBarFill.style.width = `${Math.round(s.live_track_progress * 100)}%`;
    }
    if (Array.isArray(s.live_track_history)) {
      if (s.live_track_history.length === 0) {
        el.liveTrackHistory.innerHTML = '<span class="muted-small">等待你拧动第一手（支持任意面观察）...</span>';
      } else {
        el.liveTrackHistory.innerHTML = s.live_track_history
          .map((m) => `<span class="twin-move-chip">${m}</span>`)
          .join('');
      }
    }
  }

  // Consume newly detected real-hand twists and animate 3D virtual cube in real time!
  if (liveTrackActive && Array.isArray(s.live_track_events) && s.live_track_event_seq > lastProcessedTwinSeq) {
    const newEvs = s.live_track_events.filter((ev) => ev.seq > lastProcessedTwinSeq);
    lastProcessedTwinSeq = s.live_track_event_seq;
    for (const ev of newEvs) {
      applyLiveTrackedMove(ev);
    }
  }

  if (s.detector_mode === 'triface') {
    const tf = s.triface_faces || {};
    const cap = Array.isArray(s.triface_capture_slots) ? s.triface_capture_slots : [];
    const skip = Array.isArray(s.triface_skipped_slots) ? s.triface_skipped_slots : [];
    const slotZh = { top: '顶', left: '左', right: '右' };
    if (s.detected && s.triface_chirality_ok && cap.length >= 2) {
      const okNames = cap.map((k) => `${slotZh[k]}=${tf[k]}`).join(' ');
      const skipTxt = skip.length ? ` · ✋跳过${skip.map((k) => slotZh[k]).join('/')}` : ' · 3面全净 ✓';
      el.flowDirText.textContent = `${okNames}${skipTxt}`;
    } else if (s.detected) {
      el.flowDirText.textContent = '请至少露出 2 个无手指遮挡的面';
    } else {
      el.flowDirText.textContent = '斜举魔方露出 2~3 个相邻面（停顿自动录入）';
    }
    el.stabilityBarFill.style.width = `${Math.round((s.triface_stability_progress || 0) * 100)}%`;
  } else {
    el.flowDirText.textContent = s.last_flow_dir_zh || '静止 / 等待旋转';
    el.stabilityBarFill.style.width = `${Math.round((s.stability_progress || 0) * 100)}%`;
  }
  el.btnGlobalColor.disabled = (s.raw_faces_count || 0) < 6;

  // Consume any newly arrived auto-scan capture events
  if (Array.isArray(s.auto_events) && s.auto_event_seq > lastProcessedAutoSeq) {
    const newEvents = s.auto_events.filter((ev) => ev.seq > lastProcessedAutoSeq);
    lastProcessedAutoSeq = s.auto_event_seq;
    for (const ev of newEvents) {
      applyAutoScanEvent(ev);
    }
  }

  // Calibration status
  if (s.calibrate_mode) {
    el.calibratePanel.classList.remove('hidden');
    el.scanControls.classList.add('hidden');
    const target = s.calibrate_target;
    el.calibratePrompt.textContent = target
      ? `请将【${CAL_NAME_ZH[target]}】中心块对准镜头并采样`
      : '校准完成';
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
    el.btnCapture.innerHTML = s.detector_mode === 'triface'
      ? '💎 一键录 3 面 <kbd>Space</kbd>'
      : '📸 录入当前面 <kbd>Space</kbd>';

    el.calStatusText.textContent = s.has_saved_calibration
      ? '✅ 已启用个人魔方颜色校准'
      : '使用默认配色（若橙红混淆请先点校准）';

    const cells = el.livePreviewGrid.children;
    s.preview_colors.forEach((cname, i) => {
      const faceChar = COLOR_TO_FACE[cname] || '?';
      if (cells[i]) cells[i].style.background = FACE_META[faceChar].css;
    });

    if (s.detector_mode === 'triface') {
      const tf = s.triface_faces || {};
      const cap = Array.isArray(s.triface_capture_slots) ? s.triface_capture_slots : [];
      const skip = Array.isArray(s.triface_skipped_slots) ? s.triface_skipped_slots : [];
      if (s.detected && s.triface_chirality_ok && cap.length >= 2) {
        const facesStr = cap.map((k) => tf[k]).join('+');
        const skipStr = skip.length ? '（遮挡面自动跳过）' : '（3面全净）';
        el.liveFaceLabel.textContent = `锁定 ${facesStr} ${skipStr} · 停顿自动录`;
      } else if (s.detected) {
        el.liveFaceLabel.textContent = '手遮挡了超过 1 个面，稍微换个手指捏法即可';
      } else {
        el.liveFaceLabel.textContent = '斜举魔方露出 2~3 面，停顿 0.3 秒自动录入';
      }
    } else if (s.detected) {
      const centerFace = COLOR_TO_FACE[s.preview_colors[4]] || '?';
      el.liveFaceLabel.textContent = `当前识别：${FACE_META[centerFace].faceLabel}`;
    } else {
      el.liveFaceLabel.textContent = '将魔方正对摄像头保持稳定';
    }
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
    if (typeof ev.texture_version === 'number') {
      lastTextureVersion = ev.texture_version;
      for (const item of ev.faces) {
        if (!capturedTextureFaces.includes(item.face)) {
          capturedTextureFaces.push(item.face);
        }
        cube3d.setFaceTexture(item.face, `/api/textures/${item.face}.jpg?v=${ev.texture_version}`);
      }
      updateTextureButtonUI();
    }
    syncCubeViews();

    if (ev.note) {
      el.cvTopoNote.textContent = ev.note;
      el.cvTopoNote.title = ev.note;
      showToast(ev.note);
    }
    if (ev.raw_faces_count >= 6 && !cubeState.includes('?')) {
      await handleGlobalColorOptimize({ autoSolve: true });
    }
    return;
  }

  // Apply retroactive orientation fix to Face 1 if anchored by Face 2
  if (ev.retro_face && Array.isArray(ev.retro_stickers)) {
    const rIdx = FACE_ORDER.indexOf(ev.retro_face);
    if (rIdx >= 0) {
      ev.retro_stickers.forEach((cname, i) => {
        arr[rIdx * 9 + i] = COLOR_TO_FACE[cname] || '?';
      });
      arr[rIdx * 9 + 4] = ev.retro_face;
    }
  }

  // Apply newly auto-scanned face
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

  if (ev.note) {
    el.cvTopoNote.textContent = ev.note;
    el.cvTopoNote.title = ev.note;
    showToast(ev.note);
  }

  // When all 6 faces are captured, automatically run Global 6x9 Lab Color Optimization & Solve!
  if (ev.raw_faces_count >= 6 && !cubeState.includes('?')) {
    await handleGlobalColorOptimize({ autoSolve: true });
  }
}

async function handleGlobalColorOptimize({ autoSolve = false } = {}) {
  const res = await apiPost('/api/global_color_optimize', { use_white_balance: true });
  if (!res.ok) {
    showToast(res.error || '全局配色需要全部 6 面原始采样数据');
    return false;
  }

  stopPlayback();
  clearSolutionUI();
  cubeState = res.state;
  scannedFaces = new Set(FACE_ORDER);
  syncCubeViews();

  const align = res.orientation_alignment;
  const parts = [];
  if (align && align.ok) {
    if (res.ecc_rescued) {
      parts.push(
        `🛡️ 魔方群论纠错已自动修正色差歧义（${res.ecc_kind}，遍历 ${res.ecc_tested} 候选，耗时 ${res.elapsed_ms}ms）`
      );
    } else if (res.correction_count > 0) {
      const sample = res.corrections.slice(0, 3).map((c) => c.desc).join('；');
      parts.push(
        `✨ 6×9 匈牙利全局配色已修正 ${res.correction_count} 处色差（${sample}${res.correction_count > 3 ? '…' : ''}）`
      );
    } else {
      parts.push(`✅ 6×9 全局配色验证通过（${res.elapsed_ms || 0}ms）`);
    }
    if (align.changed_faces && align.changed_faces.length > 0) {
      const rotDesc = align.changed_faces
        .map((f) => `${f}:${align.rotations[f] * 90}°`)
        .join(', ');
      parts.push(
        `🧭 4⁶ 朝向推理自动对齐了 ${align.changed_faces.length} 个面（${rotDesc}）`
      );
    }
    el.globalColorBanner.textContent = parts.join(' ｜ ');
    el.globalColorBanner.classList.remove('hidden');
    showToast(`🎉 已自动推理出完整 54 格物理可解状态！`);
  } else {
    const suspect = res.suspect_face;
    const tip = (align && align.error)
      || (suspect ? `请把【${FACE_META[suspect].faceLabel}】再正对镜头停半秒，系统会自动覆盖并重新推理！` : '存在较多反光/遮挡误差，请重新晃一下可疑面');
    el.globalColorBanner.textContent = `🔍 ${tip}`;
    el.globalColorBanner.classList.remove('hidden');
    showToast(tip);
    if (autoSolve) {
      showSolverAlert(`🔍 ${tip}`, 'error');
      return false;
    }
  }

  if (autoSolve) {
    await handleSolve({ autoTriggered: true });
  }
  return true;
}

function updateTextureButtonUI() {
  const n = capturedTextureFaces.length;
  el.btnTextureMode.classList.toggle('active', textureModeEnabled && n > 0);
  if (n > 0) {
    el.btnTextureMode.textContent = textureModeEnabled
      ? `📸 真实贴图:开 (${n}/6)`
      : `📸 真实贴图 (${n}/6)`;
  } else {
    el.btnTextureMode.textContent = '📸 真实贴图';
  }
}

async function handleCaptureFace() {
  const data = await apiPost('/api/capture');
  if (!data.ok) {
    showToast(data.error || '当前未检测到魔方');
    return;
  }

  stopPlayback();
  clearSolutionUI();

  if (data.mode === 'triface' && Array.isArray(data.faces)) {
    const arr = cubeState.split('');
    const labels = [];
    for (const item of data.faces) {
      const faceChar = item.face;
      const faceIdx = FACE_ORDER.indexOf(faceChar);
      if (faceIdx < 0) continue;
      item.stickers.forEach((cname, i) => {
        arr[faceIdx * 9 + i] = COLOR_TO_FACE[cname] || '?';
      });
      arr[faceIdx * 9 + 4] = faceChar;
      scannedFaces.add(faceChar);
      labels.push(`${faceChar}(${item.rot_cw90 * 90}°)`);
    }
    cubeState = arr.join('');
    // Immediately load the 3 newly fused real UV face textures and enable real-texture view!
    if (typeof data.texture_version === 'number') {
      lastTextureVersion = data.texture_version;
      for (const item of data.faces) {
        if (!capturedTextureFaces.includes(item.face)) {
          capturedTextureFaces.push(item.face);
        }
        cube3d.setFaceTexture(item.face, `/api/textures/${item.face}.jpg?v=${data.texture_version}`);
      }
      updateTextureButtonUI();
    }
    syncCubeViews();
    const remain = 6 - FACE_ORDER.filter((_, i) => !cubeState.slice(i * 9, i * 9 + 9).includes('?')).length;
    const nextTip = remain > 0 ? ` — 翻转到对角再拍 1 次即可录满 6 面！` : ` — 6 面已全部重建！`;
    el.cvTopoNote.textContent = `💎 一键录入 3 面：${labels.join(' · ')} + 多帧去反光 UV 贴图`;
    showToast(`💎 一键录入 ${labels.join(' / ')}${nextTip}`);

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
    showToast('未能识别中心块颜色');
    return;
  }

  const faceIdx = FACE_ORDER.indexOf(faceChar);
  const arr = cubeState.split('');
  data.stickers.forEach((cname, i) => {
    arr[faceIdx * 9 + i] = COLOR_TO_FACE[cname] || '?';
  });
  arr[faceIdx * 9 + 4] = faceChar; // Ensure center matches face key
  cubeState = arr.join('');
  scannedFaces.add(faceChar);

  if (typeof data.texture_version === 'number') {
    lastTextureVersion = data.texture_version;
    if (!capturedTextureFaces.includes(faceChar)) {
      capturedTextureFaces.push(faceChar);
    }
    cube3d.setFaceTexture(faceChar, `/api/textures/${faceChar}.jpg?v=${data.texture_version}`);
    updateTextureButtonUI();
  }

  syncCubeViews();
  showToast(`已录入 ${FACE_META[faceChar].faceLabel}！`);

  // If all 6 faces are now filled, automatically run Global 6x9 Lab optimization if raw data available, then solve
  if (!cubeState.includes('?')) {
    if ((data.raw_faces_count || 0) >= 6) {
      await handleGlobalColorOptimize({ autoSolve: true });
    } else {
      await handleSolve({ autoTriggered: true });
    }
  }
}

// Queue for live Digital Twin real-hand move animations
let twinAnimChain = Promise.resolve();

function applyLiveTrackedMove(ev) {
  stopPlayback();
  twinAnimChain = twinAnimChain.then(async () => {
    // Check if the user followed the exact next recommended step in an active solution!
    const matchesNextSolutionStep = (
      solutionSteps.length > 0 &&
      currentStepIndex < solutionSteps.length &&
      solutionSteps[currentStepIndex].notation === ev.move
    );

    await cube3d.animateMove(ev.move);
    cubeState = ev.state || cube3d.getState();
    cube3d.setState(cubeState);
    render2DNet();
    renderColorCounts();

    if (matchesNextSolutionStep) {
      currentStepIndex += 1;
      renderMovePills();
      renderStepSpotlight();
      showToast(`✅ 同步转动 ${ev.move}（完美吻合第 ${currentStepIndex} 步！）`);
    } else {
      if (solutionSteps.length > 0) {
        clearSolutionUI();
        showSolverAlert(`🪞 已同步你手拧的动作 ${ev.move}（${ev.zh}）— 如需继续复原，点「一键求解」即可从当前状态重新规划。`, 'success');
      } else {
        showToast(`🪞 已同步手拧动作：${ev.move}（${ev.zh}）`);
      }
      updateGlobalPill();
    }
  });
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
  el.playerControls.classList.add('hidden');
  el.movePills.classList.add('hidden');
  el.stepStageTip.classList.add('hidden');
  el.solutionSummary.textContent = '扫完 6 面或打乱魔方后点击求解';
  updateGlobalPill();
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
      showToast('6 面已扫完，但有色块需要修正');
    }
    return;
  }

  if (data.already_solved) {
    if (data.auto_aligned && data.aligned_state) {
      cubeState = data.aligned_state;
      syncCubeViews();
    }
    clearSolutionUI();
    showSolverAlert('🎉 魔方当前已经处于完全复原状态！', 'success');
    return;
  }

  const effectiveState = (data.auto_aligned && data.aligned_state) ? data.aligned_state : targetState;
  solutionBaseState = effectiveState;
  cubeState = effectiveState;
  solutionSteps = data.steps;
  solutionStages = data.stages || [];
  currentStepIndex = 0;

  if (data.auto_aligned && data.changed_faces && data.changed_faces.length > 0) {
    const rotDesc = data.changed_faces.map((f) => `${f}:${data.aligned_rotations[f] * 90}°`).join(', ');
    showSolverAlert(
      `🧭 检测到部分扫描面存在 90°/180° 旋转偏差：4⁶ 群论约束求解器已自动对齐 ${data.changed_faces.length} 个面（${rotDesc}），仅搜索 ${data.checked_nodes} 节点即在 4096 种组合中锁定物理可解状态！`,
      'success'
    );
  }

  const methodLabel = solverMethod === 'lbl'
    ? '层先法 · 新手七步分阶段教学'
    : 'Kociemba 二阶段极速最短解';
  el.solutionSummary.textContent = `求解成功！共 ${data.count} 步（${methodLabel}）`;
  el.stageBar.classList.toggle('hidden', solutionStages.length === 0);
  el.stepSpotlight.classList.remove('hidden');
  el.playerControls.classList.remove('hidden');
  el.movePills.classList.remove('hidden');

  cube3d.setState(solutionBaseState);
  cube3d.setView('front');
  render2DNet();
  renderColorCounts();
  renderStageBar();
  renderMovePills();
  renderStepSpotlight();
  updateGlobalPill();
  showToast(`已生成${solverMethod === 'lbl' ? '层先法' : '最短解'}方案，共 ${data.count} 步！`);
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
    const countLabel = st.move_count === 0 ? '已完成' : `${st.move_count} 步`;
    btn.innerHTML = `
      <span class="stage-name">${st.id}. ${st.title}</span>
      <span class="stage-count">${countLabel}</span>
    `;
    btn.title = `${st.title}：${st.tip}（点击跳转到本阶段起点）`;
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
      div.textContent = `${step.stage_id}.${step.stage_title}`;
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
    btn.title = `第 ${step.index} 步：${step.zh}`;
    btn.addEventListener('click', () => jumpToStep(idx + 1));
    el.movePills.appendChild(btn);
  });

  if (activeEl) {
    activeEl.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
}

function renderStepSpotlight() {
  if (solutionSteps.length === 0) return;

  let activeStageStep = null;
  if (currentStepIndex === 0) {
    activeStageStep = solutionSteps[0];
    el.stepNotation.textContent = solutionSteps[0].notation;
    const stagePrefix = activeStageStep.stage_id
      ? `阶段 ${activeStageStep.stage_id}/7 · ${activeStageStep.stage_title} · `
      : '';
    el.stepProgress.textContent = `${stagePrefix}准备开始（第 1 / ${solutionSteps.length} 步）`;
    el.stepZh.textContent = solutionSteps[0].zh;
  } else if (currentStepIndex >= solutionSteps.length) {
    el.stepNotation.textContent = '✓';
    el.stepProgress.textContent = `全部 ${solutionSteps.length} 步执行完毕`;
    el.stepZh.textContent = '🎉 魔方已完全复原！';
  } else {
    const prev = solutionSteps[currentStepIndex - 1];
    const next = solutionSteps[currentStepIndex];
    activeStageStep = prev;
    const stagePrefix = prev.stage_id
      ? `阶段 ${prev.stage_id}/7 · ${prev.stage_title} · `
      : '';
    el.stepNotation.textContent = prev.notation;
    el.stepProgress.textContent = `${stagePrefix}已执行第 ${currentStepIndex} / ${solutionSteps.length} 步 · 下一步：${next.notation}`;
    el.stepZh.textContent = prev.zh;
  }

  if (activeStageStep && activeStageStep.stage_tip) {
    el.stepStageTip.textContent = `💡 ${activeStageStep.stage_tip}`;
    el.stepStageTip.classList.remove('hidden');
  } else {
    el.stepStageTip.classList.add('hidden');
  }

  renderStageBar();
  el.btnStepPrev.disabled = currentStepIndex <= 0;
  el.btnStepStart.disabled = currentStepIndex <= 0;
  el.btnStepNext.disabled = currentStepIndex >= solutionSteps.length;
  el.btnStepEnd.disabled = currentStepIndex >= solutionSteps.length;
  el.btnPlayPause.textContent = isPlaying ? '⏸ 暂停' : '▶ 播放复原';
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
  cube3d.setState(solutionBaseState);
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
  el.btnAutoscan.textContent = nextEnabled ? '🤖 自动旋转填表：已开启' : '🤖 自动旋转填表：已关闭';
  try {
    const s = await apiPost('/api/autoscan/toggle', { enabled: nextEnabled });
    latestCamStatus = s;
    renderCameraStatus(s);
    showToast(nextEnabled ? '🤖 已开启自由旋转自动填表：每面停顿 0.3 秒自动录入' : '已关闭自动填表，切换为手动空格录入');
  } finally {
    togglingAutoscan = false;
  }
});

el.btnDetectorMode.addEventListener('click', async () => {
  const modes = [];
  if (latestCamStatus && latestCamStatus.triface_available) modes.push('triface');
  if (latestCamStatus && latestCamStatus.yolo_available) modes.push('yolo');
  modes.push('opencv');
  const cur = (latestCamStatus && latestCamStatus.detector_mode) || 'opencv';
  const nextMode = modes[(modes.indexOf(cur) + 1) % modes.length];
  const s = await apiPost('/api/detector/mode', { mode: nextMode });
  latestCamStatus = s;
  renderCameraStatus(s);
  if (nextMode === 'triface') {
    showToast('💎 已切换为「2 拍三面 3D 重建」（7关键点 YOLOv8-pose + 3平面单应性 + 手性校验）');
  } else if (nextMode === 'yolo') {
    showToast('🧠 已切换为「单面 YOLOv8-pose」（4角点检测 + 光流自动填表）');
  } else {
    showToast('📐 已切换为传统 OpenCV Canny 轮廓检测');
  }
});

el.btnTextureMode.addEventListener('click', () => {
  if (capturedTextureFaces.length === 0) {
    showToast('先用摄像头扫描至少 1 个面，即可把你的真魔方照片（含 Logo）UV 贴到 3D 魔方上！');
    return;
  }
  textureModeEnabled = !textureModeEnabled;
  cube3d.setTextureMode(textureModeEnabled);
  updateTextureButtonUI();
  showToast(
    textureModeEnabled
      ? `📸 已开启真实照片 UV 贴图模式（已贴 ${capturedTextureFaces.length}/6 面，旋转时真实贴纸与 Logo 会跟着一起转！）`
      : '🎨 已切换为经典纯色渲染模式'
  );
});

el.btnGlobalColor.addEventListener('click', () => handleGlobalColorOptimize({ autoSolve: true }));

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
    showToast('✅ 6 色校准完成并已自动保存！');
  } else {
    showToast(`已采样 ${CAL_NAME_ZH[res.sampled_color]}`);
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
  const data = await apiPost('/api/scramble', { length: 18 });
  if (data.ok) {
    textureModeEnabled = false;
    cube3d.setTextureMode(false);
    updateTextureButtonUI();
    setFullCubeState(data.state, { markAllScanned: true });
    showToast('已随机打乱 3D 魔方，正在为你求解...');
    await handleSolve();
  }
});

el.btnResetEmpty.addEventListener('click', async () => {
  textureModeEnabled = false;
  capturedTextureFaces = [];
  cube3d.clearFaceTextures();
  updateTextureButtonUI();
  setFullCubeState(createEmptyState(), { markAllScanned: false });
  el.globalColorBanner.classList.add('hidden');
  el.cvTopoNote.textContent = '已重置扫描会话，斜举 3 面两拍即可重建 6 面与真实贴图';
  await apiPost('/api/autoscan/reset');
  showToast('已清空，可以重新扫描 6 个面');
});

el.btnResetSolved.addEventListener('click', () => {
  textureModeEnabled = false;
  cube3d.setTextureMode(false);
  updateTextureButtonUI();
  setFullCubeState(SOLVED_STATE, { markAllScanned: true });
  showToast('已重置为复原状态');
});

function setSolverMethod(method) {
  if (solverMethod === method) return;
  solverMethod = method;
  el.btnMethodLbl.classList.toggle('active', method === 'lbl');
  el.btnMethodKociemba.classList.toggle('active', method === 'kociemba');

  // If already solved or 6 faces filled, re-solve immediately from base state for instant comparison
  const base = solutionBaseState || (!cubeState.includes('?') ? cubeState : null);
  if (base && base !== SOLVED_STATE) {
    handleSolve({ fromState: base });
  }
}

el.btnMethodLbl.addEventListener('click', () => setSolverMethod('lbl'));
el.btnMethodKociemba.addEventListener('click', () => setSolverMethod('kociemba'));

el.btnSolve.addEventListener('click', () => handleSolve());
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
el.btnPlayPause.addEventListener('click', () => togglePlay());

el.btnLiveTrack.addEventListener('click', async () => {
  if (liveTrackActive) {
    const s = await apiPost('/api/live_track/stop');
    renderCameraStatus(s);
    showToast('已关闭实时跟转同步');
    return;
  }

  if (cubeState.includes('?')) {
    showToast('请先扫满 6 个面（或点击顶部「重置复原态」从复原魔方开始体验）！');
    return;
  }

  stopPlayback();
  const s = await apiPost('/api/live_track/start', { state: cubeState });
  if (!s.ok) {
    showToast(s.error || '无法开启实时跟转');
    return;
  }
  lastProcessedTwinSeq = s.live_track_event_seq || 0;
  renderCameraStatus(s);
  showToast('🪞 实时跟转同步已开启！现在手拧真魔方，3D 魔方会实时跟着转！');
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

  // Manual cube face turns: U D L R F B (Shift for prime ')
  const upper = e.key.toUpperCase();
  if (FACE_ORDER.includes(upper) && !e.ctrlKey && !e.metaKey && !e.altKey) {
    const notation = e.shiftKey ? `${upper}'` : upper;
    handleManualTurn(notation);
  }
});

// Boot
initLivePreviewGrid();
initBrushPalette();
initManualTurnButtons();
syncCubeViews();
pollStatus();
setInterval(pollStatus, 150);
