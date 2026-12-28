import * as THREE from 'three';
import { loadSurface, sculptTile, setHeight } from './relief.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export const FACE_HEX = {
  U: 0xf8fafc, // White
  R: 0xdc2626, // Red
  F: 0x16a34a, // Green
  D: 0xfacc15, // Yellow
  L: 0xf97316, // Orange
  B: 0x2563eb, // Blue
  '?': 0x919ca3, // Unscanned Slate Gray (matches theme #919CA3)
};

// Clockwise rotation definition matching src/cube_model.py right-handed axes
const FACE_ROTATION = {
  U: { axis: 'y', layer:  1, cw: -Math.PI / 2 },
  D: { axis: 'y', layer: -1, cw:  Math.PI / 2 },
  R: { axis: 'x', layer:  1, cw: -Math.PI / 2 },
  L: { axis: 'x', layer: -1, cw:  Math.PI / 2 },
  F: { axis: 'z', layer:  1, cw: -Math.PI / 2 },
  B: { axis: 'z', layer: -1, cw:  Math.PI / 2 },
};

// Build exact 54-slot URFDLB <-> (x, y, z, nx, ny, nz) mapping
function buildFaceletMaps() {
  const idxToCoord = [];
  const coordToIdx = new Map();

  const add = (x, y, z, nx, ny, nz) => {
    const idx = idxToCoord.length;
    const key = `${x},${y},${z},${nx},${ny},${nz}`;
    idxToCoord.push({ x, y, z, nx, ny, nz });
    coordToIdx.set(key, idx);
  };

  // U (0..8): y=+1, row z=-1..+1, col x=-1..+1
  for (const z of [-1, 0, 1]) for (const x of [-1, 0, 1]) add(x, 1, z, 0, 1, 0);
  // R (9..17): x=+1, row y=+1..-1, col z=+1..-1
  for (const y of [1, 0, -1]) for (const z of [1, 0, -1]) add(1, y, z, 1, 0, 0);
  // F (18..26): z=+1, row y=+1..-1, col x=-1..+1
  for (const y of [1, 0, -1]) for (const x of [-1, 0, 1]) add(x, y, 1, 0, 0, 1);
  // D (27..35): y=-1, row z=+1..-1, col x=-1..+1
  for (const z of [1, 0, -1]) for (const x of [-1, 0, 1]) add(x, -1, z, 0, -1, 0);
  // L (36..44): x=-1, row y=+1..-1, col z=-1..+1
  for (const y of [1, 0, -1]) for (const z of [-1, 0, 1]) add(-1, y, z, -1, 0, 0);
  // B (45..53): z=-1, row y=+1..-1, col x=+1..-1
  for (const y of [1, 0, -1]) for (const x of [1, 0, -1]) add(x, y, -1, 0, 0, -1);

  return { idxToCoord, coordToIdx };
}

const { idxToCoord: IDX_TO_COORD, coordToIdx: COORD_TO_IDX } = buildFaceletMaps();

const CENTER_INDICES = new Set([4, 13, 22, 31, 40, 49]);
const FACE_ORDER_3D = ['U', 'R', 'F', 'D', 'L', 'B'];

function updateStickerUVs(geo, size = 0.84, row = 1, col = 1, inset = 0.13) {
  const pos = geo.attributes.position;
  const uv = geo.attributes.uv;
  const span = 1.0 - 2.0 * inset;
  for (let i = 0; i < pos.count; i++) {
    const lx = pos.getX(i);
    const ly = pos.getY(i);
    const tx = lx / size + 0.5;
    const ty = 0.5 - ly / size;
    const u = (col + inset + tx * span) / 3.0;
    const v = 1.0 - (row + inset + ty * span) / 3.0;
    uv.setXY(i, u, v);
  }
  uv.needsUpdate = true;
}

function createRoundedStickerGeometry(size = 0.84, radius = 0.11, row = 1, col = 1, inset = 0.13) {
  const s = size / 2;
  const r = radius;
  const shape = new THREE.Shape();
  shape.moveTo(-s + r, -s);
  shape.lineTo(s - r, -s);
  shape.quadraticCurveTo(s, -s, s, -s + r);
  shape.lineTo(s, s - r);
  shape.quadraticCurveTo(s, s, s - r, s);
  shape.lineTo(-s + r, s);
  shape.quadraticCurveTo(-s, s, -s, s - r);
  shape.lineTo(-s, -s + r);
  shape.quadraticCurveTo(-s, -s, -s + r, -s);
  const geo = new THREE.ShapeGeometry(shape, 5);

  // Map local (lx, ly) in [-size/2, +size/2] to exact sub-cell UVs inside the 3x3 face photo texture.
  // Verified across all 6 faces (U,R,F,D,L,B): local +X = col+, local +Y = row-.
  updateStickerUVs(geo, size, row, col, inset);
  return geo;
}

function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export class RubiksCube3D {
  constructor(container, { onStickerClick = null, manual = false } = {}) {
    this.manual = manual;
    this.container = container;
    this.onStickerClick = onStickerClick;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
    this.camera.position.set(4.5, 3.6, 5.4);

    this.useCanvasFallback = false;
    this.renderer = null;
    this.canvas2d = null;
    this.ctx2d = null;

    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.domElement = this.renderer.domElement;
    } catch (_err) {
      // Graceful Canvas 2D 3D-projection fallback when WebGL is disabled/unavailable
      this.useCanvasFallback = true;
      this.canvas2d = document.createElement('canvas');
      this.canvas2d.style.width = '100%';
      this.canvas2d.style.height = '100%';
      this.canvas2d.style.display = 'block';
      this.ctx2d = this.canvas2d.getContext('2d');
      this.domElement = this.canvas2d;
    }
    this.domElement.style.width = '100%';
    this.domElement.style.height = '100%';
    this.domElement.style.display = 'block';
    this.container.appendChild(this.domElement);

    this.controls = new OrbitControls(this.camera, this.domElement);
    this.controls.target.set(0, 0, 0);
    this.camera.lookAt(0, 0, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.minDistance = 4.6;
    this.controls.maxDistance = 12.0;
    this.paused = false;
    this._dirty = true;
    this._rafId = 0;
    this._lastCamSig = '';
    this.controls.addEventListener('change', () => { this._dirty = true; });

    // Studio lighting
    const hemi = new THREE.HemisphereLight(0xffffff, 0x1e293b, 1.35);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
    keyLight.position.set(6, 10, 8);
    this.scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xcbd5e1, 0.55);
    fillLight.position.set(-7, -5, -6);
    this.scene.add(fillLight);

    this.cubeGroup = new THREE.Group();
    this.scene.add(this.cubeGroup);

    this.pivot = new THREE.Group();
    this.cubeGroup.add(this.pivot);

    this.cubies = [];
    this.stickerMeshes = [];

    // Real-photo UV texture mapping state (Direction 2)
    this.textureLoader = new THREE.TextureLoader();
    this.faceTextures = {}; // 'U'..'B' -> THREE.Texture
    this.textureMode = false;

    // 3D Picture Supercube simulation mode
    this.pictureMode = false;
    this.pictureTextures = {}; // 'U'..'B' -> THREE.Texture
    this.stickerSize = 0.83;

    this.isAnimating = false;
    this.activeAnimation = null;
    this.moveQueue = [];
    this.speedMultiplier = 1.0;

    // Camera transition state
    this.camTargetPos = null;

    // Build cube & event handlers
    this._buildCubies();
    this._setupPointerPick();
    this._setupResize();

    this._lastTime = performance.now();
    this._renderLoop = this._renderLoop.bind(this);
    if (!this.manual) this._rafId = requestAnimationFrame(this._renderLoop);
  }

  markDirty() {
    this._dirty = true;
  }

  setPaused(paused) {
    const next = Boolean(paused);
    if (this.paused === next) return;
    this.paused = next;
    if (next) {
      if (this._rafId) { cancelAnimationFrame(this._rafId); this._rafId = 0; }
    } else if (!this.manual && !this._rafId) {
      this._dirty = true;
      this._lastTime = performance.now();
      this._rafId = requestAnimationFrame(this._renderLoop);
    }
  }

  _buildCubies() {
    const bodyGeo = new THREE.BoxGeometry(0.95, 0.95, 0.95);
    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.35,
      metalness: 0.15,
    });
    const stickerSize = 0.83;
    const stickerRadius = 0.11;

    const faceNormals = [
      { cond: (x, y, z) => y ===  1, n: new THREE.Vector3(0,  1, 0), rot: [-Math.PI / 2, 0, 0] },
      { cond: (x, y, z) => y === -1, n: new THREE.Vector3(0, -1, 0), rot: [ Math.PI / 2, 0, 0] },
      { cond: (x, y, z) => x ===  1, n: new THREE.Vector3(1,  0, 0), rot: [0,  Math.PI / 2, 0] },
      { cond: (x, y, z) => x === -1, n: new THREE.Vector3(-1, 0, 0), rot: [0, -Math.PI / 2, 0] },
      { cond: (x, y, z) => z ===  1, n: new THREE.Vector3(0,  0, 1), rot: [0, 0, 0] },
      { cond: (x, y, z) => z === -1, n: new THREE.Vector3(0,  0, -1), rot: [0, Math.PI, 0] },
    ];

    for (let x = -1; x <= 1; x++) {
      for (let y = -1; y <= 1; y++) {
        for (let z = -1; z <= 1; z++) {
          const cubie = new THREE.Group();
          cubie.position.set(x, y, z);

          const body = new THREE.Mesh(bodyGeo, bodyMat);
          cubie.add(body);

          for (const f of faceNormals) {
            if (!f.cond(x, y, z)) continue;
            const slotKey = `${x},${y},${z},${f.n.x},${f.n.y},${f.n.z}`;
            const homeSlot = COORD_TO_IDX.get(slotKey) ?? 0;
            const homeFace = FACE_ORDER_3D[Math.floor(homeSlot / 9)] || 'F';
            const localCell = homeSlot % 9;
            const row = Math.floor(localCell / 3);
            const col = localCell % 3;

            const stickerGeo = createRoundedStickerGeometry(stickerSize, stickerRadius, row, col);
            const mat = new THREE.MeshStandardMaterial({
              color: FACE_HEX['?'],
              roughness: 0.22,
              metalness: 0.05,
            });
            const sticker = new THREE.Mesh(stickerGeo, mat);
            sticker.position.copy(f.n).multiplyScalar(0.482);
            sticker.rotation.set(f.rot[0], f.rot[1], f.rot[2]);
            sticker.userData = {
              cubie,
              localNormal: f.n.clone(),
              colorChar: '?',
              originFace: homeFace,
              homeFace,
              homeRow: row,
              homeCol: col,
              homeSlot,
            };
            cubie.add(sticker);
            this.stickerMeshes.push(sticker);
          }

          this.cubeGroup.add(cubie);
          this.cubies.push(cubie);
        }
      }
    }
  }

  _setupPointerPick() {
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downX = 0;
    let downY = 0;

    const dom = this.domElement;
    dom.addEventListener('pointerdown', (e) => {
      downX = e.clientX;
      downY = e.clientY;
    });

    dom.addEventListener('pointerup', (e) => {
      if (!this.onStickerClick || this.isAnimating) return;
      const dist = Math.hypot(e.clientX - downX, e.clientY - downY);
      if (dist > 6) return; // User dragged to orbit camera

      const rect = dom.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      this.cubeGroup.updateMatrixWorld(true);
      this.camera.updateMatrixWorld(true);
      raycaster.setFromCamera(pointer, this.camera);
      const hits = raycaster.intersectObjects(this.stickerMeshes, false);
      if (hits.length > 0) {
        const sticker = hits[0].object;
        const idx = this._getStickerSlotIndex(sticker);
        if (idx !== -1) {
          this.onStickerClick(idx, CENTER_INDICES.has(idx));
        }
      }
    });
  }

  _setupResize() {
    const updateSize = () => {
      const w = this.container.clientWidth || 500;
      const h = this.container.clientHeight || 420;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      if (this.useCanvasFallback) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        this.canvas2d.width = Math.round(w * dpr);
        this.canvas2d.height = Math.round(h * dpr);
        this.ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
        this._viewportW = w;
        this._viewportH = h;
      } else {
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        this.renderer.setSize(w, h, false);
      }
      this._dirty = true;
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(this.container);
  }

  _renderCanvas2D() {
    const ctx = this.ctx2d;
    const w = this._viewportW || this.container.clientWidth || 500;
    const h = this._viewportH || this.container.clientHeight || 420;
    ctx.clearRect(0, 0, w, h);

    this.cubeGroup.updateMatrixWorld(true);
    this.camera.updateMatrixWorld(true);

    const camPos = this.camera.position;
    const lightDir = new THREE.Vector3(0.45, 0.78, 0.55).normalize();
    const polygons = [];

    const projectQuad = (matrixWorld, halfSize, zOffset, baseHex, isSticker) => {
      const localPts = [
        new THREE.Vector3(-halfSize, -halfSize, zOffset),
        new THREE.Vector3( halfSize, -halfSize, zOffset),
        new THREE.Vector3( halfSize,  halfSize, zOffset),
        new THREE.Vector3(-halfSize,  halfSize, zOffset),
      ];
      const worldPts = localPts.map((p) => p.applyMatrix4(matrixWorld));
      const e1 = new THREE.Vector3().subVectors(worldPts[1], worldPts[0]);
      const e2 = new THREE.Vector3().subVectors(worldPts[3], worldPts[0]);
      const normal = new THREE.Vector3().crossVectors(e1, e2).normalize();
      const center = new THREE.Vector3()
        .add(worldPts[0]).add(worldPts[1]).add(worldPts[2]).add(worldPts[3])
        .multiplyScalar(0.25);
      const toCam = new THREE.Vector3().subVectors(camPos, center);
      if (normal.dot(toCam) <= 0) return;

      const depth = center.distanceToSquared(camPos) - (isSticker ? 0.002 : 0);
      const screenPts = worldPts.map((wp) => {
        const ndc = wp.clone().project(this.camera);
        return [(ndc.x * 0.5 + 0.5) * w, (-ndc.y * 0.5 + 0.5) * h];
      });

      const shade = 0.74 + 0.28 * Math.max(0, normal.dot(lightDir));
      const r = Math.min(255, Math.round(((baseHex >> 16) & 255) * shade));
      const g = Math.min(255, Math.round(((baseHex >> 8) & 255) * shade));
      const b = Math.min(255, Math.round((baseHex & 255) * shade));
      polygons.push({
        depth,
        pts: screenPts,
        fill: `rgb(${r},${g},${b})`,
        stroke: isSticker ? 'rgba(15,23,42,0.5)' : 'rgba(2,6,23,0.9)',
      });
    };

    // Draw outer cubie faces + stickers
    for (const sticker of this.stickerMeshes) {
      const mw = sticker.matrixWorld;
      projectQuad(mw, 0.475, -0.004, 0x111827, false);
      const hex = FACE_HEX[sticker.userData.colorChar] ?? FACE_HEX['?'];
      projectQuad(mw, 0.405, 0.002, hex, true);
    }

    polygons.sort((a, b) => b.depth - a.depth);
    for (const poly of polygons) {
      ctx.beginPath();
      ctx.moveTo(poly.pts[0][0], poly.pts[0][1]);
      for (let i = 1; i < poly.pts.length; i++) {
        ctx.lineTo(poly.pts[i][0], poly.pts[i][1]);
      }
      ctx.closePath();
      ctx.fillStyle = poly.fill;
      ctx.fill();
      ctx.strokeStyle = poly.stroke;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  _getStickerSlotIndex(sticker) {
    const cubie = sticker.userData.cubie;
    const x = Math.round(cubie.position.x);
    const y = Math.round(cubie.position.y);
    const z = Math.round(cubie.position.z);

    const wn = sticker.userData.localNormal.clone().applyQuaternion(cubie.quaternion);
    const nx = Math.round(wn.x);
    const ny = Math.round(wn.y);
    const nz = Math.round(wn.z);

    const key = `${x},${y},${z},${nx},${ny},${nz}`;
    return COORD_TO_IDX.has(key) ? COORD_TO_IDX.get(key) : -1;
  }

  /** Reset all cubie orientations to identity and paint stickers from 54-char URFDLB/? string */
  setState(state54) {
    this.cancelAnimations();
    // Reset cubie transforms cleanly back to grid
    let idx = 0;
    for (let x = -1; x <= 1; x++) {
      for (let y = -1; y <= 1; y++) {
        for (let z = -1; z <= 1; z++) {
          const cubie = this.cubies[idx++];
          this.cubeGroup.attach(cubie);
          cubie.position.set(x, y, z);
          cubie.quaternion.identity();
          cubie.scale.set(1, 1, 1);
        }
      }
    }
    this.pivot.rotation.set(0, 0, 0);

    for (const sticker of this.stickerMeshes) {
      const slot = this._getStickerSlotIndex(sticker);
      const ch = slot >= 0 && slot < state54.length ? state54[slot] : '?';
      sticker.userData.colorChar = ch;
      if (slot >= 0 && slot < 54) {
        sticker.userData.originFace = FACE_ORDER_3D[Math.floor(slot / 9)];
      }
      this._applyStickerMaterial(sticker);
    }
    this._dirty = true;
  }

  _applyStickerMaterial(sticker) {
    if (this.pictureMode) {
      const ptex = this.pictureTextures[sticker.userData.homeFace];
      if (ptex) {
        sticker.material.map = ptex;
        sticker.material.color.setHex(0xffffff);
        if (!this.surfaces) sticker.material.roughness = 0.65;
        sticker.material.needsUpdate = true;
        return;
      }
    }
    const ch = sticker.userData.colorChar;
    const tex = this.textureMode ? this.faceTextures[sticker.userData.originFace] : null;
    if (tex && ch !== '?') {
      sticker.material.map = tex;
      sticker.material.color.setHex(0xffffff);
      sticker.material.roughness = 0.28;
    } else {
      sticker.material.map = null;
      sticker.material.color.setHex(FACE_HEX[ch] ?? FACE_HEX['?']);
      sticker.material.roughness = 0.22;
    }
    sticker.material.needsUpdate = true;
  }

  _refreshAllStickerMaterials() {
    for (const sticker of this.stickerMeshes) {
      this._applyStickerMaterial(sticker);
    }
    this._dirty = true;
  }

  /** Load or update the real fused camera photo texture for one canonical face ('U'..'B') */
  setFaceTexture(faceChar, url) {
    if (!FACE_ORDER_3D.includes(faceChar)) return;
    if (this.useCanvasFallback) {
      this.faceTextures[faceChar] = { url };
      return;
    }
    this.textureLoader.load(
      url,
      (tex) => {
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = this.renderer ? Math.min(8, this.renderer.capabilities.getMaxAnisotropy()) : 4;
        tex.needsUpdate = true;
        const prev = this.faceTextures[faceChar];
        if (prev && typeof prev.dispose === 'function') {
          prev.dispose();
        }
        this.faceTextures[faceChar] = tex;
        this._refreshAllStickerMaterials();
      },
      undefined,
      () => {}
    );
  }

  /** Toggle between photorealistic camera UV texture mode and solid color mode */
  setTextureMode(enabled) {
    this.textureMode = Boolean(enabled);
    this._refreshAllStickerMaterials();
  }

  /** Clear all captured real photo textures */
  clearFaceTextures() {
    for (const face of Object.keys(this.faceTextures)) {
      const tex = this.faceTextures[face];
      if (tex && typeof tex.dispose === 'function') {
        tex.dispose();
      }
    }
    this.faceTextures = {};
    this.textureMode = false;
    this._refreshAllStickerMaterials();
  }

  getTextureCount() {
    return Object.keys(this.faceTextures).length;
  }

  _setAllStickerInsets(inset) {
    for (const sticker of this.stickerMeshes) {
      updateStickerUVs(
        sticker.geometry,
        this.stickerSize,
        sticker.userData.homeRow,
        sticker.userData.homeCol,
        inset
      );
    }
  }

  clearRelief() {
    if (!this.surfaces) return;
    for (const mesh of this.stickerMeshes) {
      mesh.geometry.dispose();
      mesh.geometry = mesh.userData.flat;
      delete mesh.userData.flat;
      mesh.material.vertexColors = false;
      mesh.material.bumpMap = mesh.material.roughnessMap = null;
      mesh.material.needsUpdate = true;
    }
    for (const surface of Object.values(this.surfaces)) surface.bump.dispose();
    this.surfaces = null;
  }

  async buildRelief(urls, mm, divisions = 72) {
    if (this.useCanvasFallback) return;
    const generation = this.pictureGeneration;
    const entries = await Promise.all(FACE_ORDER_3D.map(async f =>
      [f, await loadSurface(urls[f], this.pictureTextures[f])]));
    if (generation !== this.pictureGeneration) {
      for (const [,surface] of entries) surface.bump.dispose();
      return;
    }
    this.clearRelief();
    this.surfaces = Object.fromEntries(entries);
    for (const mesh of this.stickerMeshes) {
      const { homeFace, homeRow, homeCol } = mesh.userData;
      const surface = this.surfaces[homeFace];
      mesh.userData.flat = mesh.geometry;
      mesh.geometry = sculptTile(homeRow, homeCol, surface, divisions);
      mesh.material.vertexColors = true;
      mesh.material.bumpMap = mesh.material.roughnessMap = surface.bump;
      mesh.material.needsUpdate = true;
    }
    this.setRelief(mm);
  }

  setRelief(mm) {
    if (!this.surfaces) return;
    for (const mesh of this.stickerMeshes) setHeight(mesh, mm);
  }

  /** Enable 3D Picture Supercube mode with 6 canonical face image URLs {'U'..'B'} */
  enablePictureMode(faceUrlMap, { inset = 0.02 } = {}) {
    this.clearRelief();
    const generation = this.pictureGeneration = Symbol();
    this.pictureMode = true;
    this._setAllStickerInsets(inset);
    const promises = FACE_ORDER_3D.map((f) => {
      const url = faceUrlMap[f];
      if (!url || this.useCanvasFallback) return Promise.resolve();
      return new Promise((resolve) => {
        this.textureLoader.load(
          url,
          (tex) => {
            if (generation !== this.pictureGeneration) { tex.dispose(); resolve(); return; }
            tex.colorSpace = THREE.SRGBColorSpace;
            tex.anisotropy = this.renderer
              ? Math.min(8, this.renderer.capabilities.getMaxAnisotropy())
              : 4;
            tex.needsUpdate = true;
            const prev = this.pictureTextures[f];
            if (prev && typeof prev.dispose === 'function') prev.dispose();
            this.pictureTextures[f] = tex;
            resolve();
          },
          undefined,
          () => resolve()
        );
      });
    });
    return Promise.all(promises).then(() => {
      this._refreshAllStickerMaterials();
    });
  }

  /** Exit 3D Picture Supercube mode back to standard color/camera-texture cube */
  disablePictureMode() {
    if (!this.pictureMode) return;
    this.pictureGeneration = null;
    this.clearRelief();
    this.pictureMode = false;
    this._setAllStickerInsets(0.13);
    this._refreshAllStickerMaterials();
  }

  /** Reset 3D Picture Cube to solved state and optionally apply an instant move sequence */
  async setPictureScramble(moves = []) {
    this.setState('UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB');
    for (const m of moves) {
      await this.animateMove(m, { instant: true });
    }
  }

  /** Read the current 54-char URFDLB/? state directly from the 3D cube */
  getState() {
    const arr = new Array(54).fill('?');
    for (const sticker of this.stickerMeshes) {
      const slot = this._getStickerSlotIndex(sticker);
      if (slot >= 0 && slot < 54) {
        arr[slot] = sticker.userData.colorChar;
      }
    }
    return arr.join('');
  }

  setSpeed(mult) {
    this.speedMultiplier = Math.max(0.25, Math.min(4.0, mult));
  }

  setView(preset) {
    this.controls.target.set(0, 0, 0);
    if (preset === 'front') {
      this.camTargetPos = new THREE.Vector3(4.5, 3.6, 5.4);
    } else if (preset === 'back') {
      this.camTargetPos = new THREE.Vector3(-4.6, -2.8, -5.5);
    } else if (preset === 'bottom') {
      this.camTargetPos = new THREE.Vector3(4.5, -4.6, 5.4);
    }
  }

  cancelAnimations() {
    if (this.activeAnimation) {
      this._finishCurrentMove(true);
    }
    this.moveQueue = [];
    this.isAnimating = false;
  }

  /** Animate a single Singmaster move (e.g. "R", "U'", "F2"), returns a Promise */
  animateMove(notation, { instant = false } = {}) {
    return new Promise((resolve) => {
      this.moveQueue.push({ notation, instant, resolve });
      if (!this.isAnimating) {
        this._startNextMove();
      }
    });
  }

  _startNextMove() {
    if (this.moveQueue.length === 0) {
      this.isAnimating = false;
      return;
    }
    const job = this.moveQueue.shift();
    const { notation, instant, resolve } = job;
    const face = notation[0];
    const suffix = notation.slice(1);
    const spec = FACE_ROTATION[face];
    if (!spec) {
      resolve();
      this._startNextMove();
      return;
    }

    let targetAngle = spec.cw;
    if (suffix === "'") targetAngle = -spec.cw;
    else if (suffix === '2') targetAngle = spec.cw * 2;

    this.pivot.rotation.set(0, 0, 0);
    this.pivot.updateMatrixWorld();

    const affected = [];
    for (const cubie of this.cubies) {
      const coord = Math.round(cubie.position[spec.axis]);
      if (coord === spec.layer) {
        this.pivot.attach(cubie);
        affected.push(cubie);
      }
    }

    const baseMs = suffix === '2' ? 460 : 320;
    const duration = instant ? 0 : baseMs / this.speedMultiplier;

    this.isAnimating = true;
    this.activeAnimation = {
      axis: spec.axis,
      targetAngle,
      elapsed: 0,
      duration,
      affected,
      resolve,
    };

    if (duration <= 0) {
      this._finishCurrentMove(false);
    }
  }

  _finishCurrentMove(skipNext = false) {
    const anim = this.activeAnimation;
    if (!anim) return;
    this.activeAnimation = null;

    this.pivot.rotation[anim.axis] = anim.targetAngle;
    this.pivot.updateMatrixWorld(true);

    for (const cubie of anim.affected) {
      this.cubeGroup.attach(cubie);
      cubie.position.set(
        Math.round(cubie.position.x),
        Math.round(cubie.position.y),
        Math.round(cubie.position.z)
      );
      // Snap quaternion to nearest 90-degree rotation matrix to prevent float drift
      const m = new THREE.Matrix4().makeRotationFromQuaternion(cubie.quaternion);
      const e = m.elements;
      for (let i = 0; i < 16; i++) {
        if (i % 4 !== 3 && i < 12) {
          e[i] = Math.round(e[i]);
        }
      }
      cubie.quaternion.setFromRotationMatrix(m);
    }

    this.pivot.rotation.set(0, 0, 0);
    anim.resolve();

    if (!skipNext) {
      this._startNextMove();
    }
  }

  _renderLoop(now) {
    if (this.paused) { this._rafId = 0; return; }
    if (!this.manual) this._rafId = requestAnimationFrame(this._renderLoop);
    const dt = Math.min(60, now - this._lastTime);
    this._lastTime = now;

    let needRender = this._dirty;
    if (this.activeAnimation) {
      needRender = true;
      this.activeAnimation.elapsed += dt;
      const t = Math.min(1, this.activeAnimation.elapsed / this.activeAnimation.duration);
      const eased = easeInOutCubic(t);
      this.pivot.rotation[this.activeAnimation.axis] = this.activeAnimation.targetAngle * eased;
      if (t >= 1) {
        this._finishCurrentMove(false);
      }
    }

    if (this.camTargetPos) {
      needRender = true;
      this.camera.position.lerp(this.camTargetPos, 0.14);
      if (this.camera.position.distanceTo(this.camTargetPos) < 0.05) {
        this.camera.position.copy(this.camTargetPos);
        this.camTargetPos = null;
      }
    }

    this.controls.update();
    const p = this.camera.position;
    const sig = `${p.x.toFixed(4)},${p.y.toFixed(4)},${p.z.toFixed(4)}`;
    if (sig !== this._lastCamSig) {
      this._lastCamSig = sig;
      needRender = true;
    }
    if (!needRender) return;
    this._dirty = false;
    if (this.useCanvasFallback) {
      this._renderCanvas2D();
    } else {
      this.renderer.render(this.scene, this.camera);
    }
  }
}

export function invertMove(notation) {
  const face = notation[0];
  const suffix = notation.slice(1);
  if (suffix === '2') return notation;
  if (suffix === "'") return face;
  return face + "'";
}
