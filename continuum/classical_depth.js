// Zero-Pretrained-Weights Classical Computer Vision 2.5D Depth Estimator (Scheme A)
// Pipeline:
//   1. Shape-from-Shading (SfS) gradient field + 2D FFT Frankot-Chellappa Poisson Integration (Neumann mirror BC)
//   2. Dark Channel Prior (DCP, He et al. CVPR 2009) atmospheric perspective transmission
//   3. Multi-scale Local Texture / Focus Energy (Depth-from-Defocus cue)
//   4. Mild Ground-Plane Perspective Prior
//   5. O(N) Box-Filter Guided Filter (He et al. ECCV 2010) for edge-aligned 2.5D relief

const PI2 = Math.PI * 2

// In-place radix-2 Cooley-Tukey 1D FFT (inv = false -> forward, true -> inverse)
function fft1d(re, im, n, inv) {
 for (let i = 1, j = 0; i < n; i++) {
  let bit = n >> 1
  for (; j & bit; bit >>= 1) j ^= bit
  j ^= bit
  if (i < j) {
   let t = re[i]; re[i] = re[j]; re[j] = t
   t = im[i]; im[i] = im[j]; im[j] = t
  }
 }
 for (let len = 2; len <= n; len <<= 1) {
  const ang = (inv ? PI2 : -PI2) / len
  const wR = Math.cos(ang), wI = Math.sin(ang)
  const half = len >> 1
  for (let i = 0; i < n; i += len) {
   let cR = 1, cI = 0
   for (let j = 0; j < half; j++) {
    const u = i + j, v = u + half
    const tR = re[v] * cR - im[v] * cI
    const tI = re[v] * cI + im[v] * cR
    re[v] = re[u] - tR; im[v] = im[u] - tI
    re[u] += tR; im[u] += tI
    const nR = cR * wR - cI * wI
    cI = cR * wI + cI * wR; cR = nR
   }
  }
 }
 if (inv) {
  const s = 1 / n
  for (let i = 0; i < n; i++) { re[i] *= s; im[i] *= s }
 }
}

function fft2d(re, im, n, inv) {
 const rBuf = new Float64Array(n), iBuf = new Float64Array(n)
 for (let y = 0; y < n; y++) {
  const off = y * n
  for (let x = 0; x < n; x++) { rBuf[x] = re[off + x]; iBuf[x] = im[off + x] }
  fft1d(rBuf, iBuf, n, inv)
  for (let x = 0; x < n; x++) { re[off + x] = rBuf[x]; im[off + x] = iBuf[x] }
 }
 for (let x = 0; x < n; x++) {
  for (let y = 0; y < n; y++) { rBuf[y] = re[y * n + x]; iBuf[y] = im[y * n + x] }
  fft1d(rBuf, iBuf, n, inv)
  for (let y = 0; y < n; y++) { re[y * n + x] = rBuf[y]; im[y * n + x] = iBuf[y] }
 }
}

// Fast O(N) separable box filter (mean over (2r+1)x(2r+1) window)
function boxFilter(src, w, h, r) {
 const tmp = new Float32Array(w * h)
 const dst = new Float32Array(w * h)
 for (let y = 0; y < h; y++) {
  const off = y * w
  let sum = 0, cnt = 0
  for (let x = 0; x <= Math.min(r, w - 1); x++) { sum += src[off + x]; cnt++ }
  for (let x = 0; x < w; x++) {
   tmp[off + x] = sum / cnt
   const add = x + r + 1, rem = x - r
   if (add < w) { sum += src[off + add]; cnt++ }
   if (rem >= 0) { sum -= src[off + rem]; cnt-- }
  }
 }
 for (let x = 0; x < w; x++) {
  let sum = 0, cnt = 0
  for (let y = 0; y <= Math.min(r, h - 1); y++) { sum += tmp[y * w + x]; cnt++ }
  for (let y = 0; y < h; y++) {
   dst[y * w + x] = sum / cnt
   const add = y + r + 1, rem = y - r
   if (add < h) { sum += tmp[add * w + x]; cnt++ }
   if (rem >= 0) { sum -= tmp[rem * w + x]; cnt-- }
  }
 }
 return dst
}

// Separable minimum filter for Dark Channel Prior
function minFilter(src, w, h, r) {
 const tmp = new Float32Array(w * h)
 const dst = new Float32Array(w * h)
 for (let y = 0; y < h; y++) {
  const off = y * w
  for (let x = 0; x < w; x++) {
   let m = 1e9
   const x0 = Math.max(0, x - r), x1 = Math.min(w - 1, x + r)
   for (let k = x0; k <= x1; k++) if (src[off + k] < m) m = src[off + k]
   tmp[off + x] = m
  }
 }
 for (let x = 0; x < w; x++) {
  for (let y = 0; y < h; y++) {
   let m = 1e9
   const y0 = Math.max(0, y - r), y1 = Math.min(h - 1, y + r)
   for (let k = y0; k <= y1; k++) if (tmp[k * w + x] < m) m = tmp[k * w + x]
   dst[y * w + x] = m
  }
 }
 return dst
}

// Edge-preserving Guided Filter (He et al. ECCV 2010): guides depth `p` using luminance `I`
function guidedFilter(I, p, w, h, r = 5, eps = 0.005) {
 const N = w * h
 const meanI = boxFilter(I, w, h, r)
 const meanP = boxFilter(p, w, h, r)
 const II = new Float32Array(N), IP = new Float32Array(N)
 for (let i = 0; i < N; i++) { II[i] = I[i] * I[i]; IP[i] = I[i] * p[i] }
 const corrI = boxFilter(II, w, h, r)
 const corrIP = boxFilter(IP, w, h, r)
 const a = new Float32Array(N), b = new Float32Array(N)
 for (let i = 0; i < N; i++) {
  const varI = Math.max(0, corrI[i] - meanI[i] * meanI[i])
  const covIP = corrIP[i] - meanI[i] * meanP[i]
  a[i] = covIP / (varI + eps)
  b[i] = meanP[i] - a[i] * meanI[i]
 }
 const meanA = boxFilter(a, w, h, r)
 const meanB = boxFilter(b, w, h, r)
 const out = new Float32Array(N)
 for (let i = 0; i < N; i++) out[i] = meanA[i] * I[i] + meanB[i]
 return out
}

// Robust percentile normalization into [0, 1]
function normPercentile(arr, loQ = 0.03, hiQ = 0.97) {
 const sorted = Float32Array.from(arr).sort()
 const lo = sorted[Math.floor(sorted.length * loQ)]
 const hi = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * hiQ))]
 const span = Math.max(1e-5, hi - lo)
 const out = new Float32Array(arr.length)
 for (let i = 0; i < arr.length; i++) out[i] = Math.max(0, Math.min(1, (arr[i] - lo) / span))
 return out
}

// Step 1: Shape-from-Shading (SfS) + Frankot-Chellappa 2D FFT Poisson Integration
// Uses 2N mirror-symmetric extension (exact Neumann zero-slope boundary, zero periodic wrap seam!)
function sfsFrankotChellappa(lum, N) {
 const smooth = boxFilter(lum, N, N, 1)
 // Estimate surface gradient (p, q) from directional illumination (overhead-left key light)
 const p = new Float32Array(N * N), q = new Float32Array(N * N)
 for (let y = 0; y < N; y++) {
  const ym = Math.max(0, y - 1), yp = Math.min(N - 1, y + 1)
  for (let x = 0; x < N; x++) {
   const xm = Math.max(0, x - 1), xp = Math.min(N - 1, x + 1)
   const gx = 0.5 * (smooth[y * N + xp] - smooth[y * N + xm])
   const gy = 0.5 * (smooth[yp * N + x] - smooth[ym * N + x])
   // Linearized Lambertian gradient proxy: bright surfaces rise gently along light vector
   p[y * N + x] = gx * 0.85 + 0.15 * (smooth[y * N + x] - 0.5) * 0.08
   q[y * N + x] = gy * 0.85 - 0.15 * (smooth[y * N + x] - 0.5) * 0.08
  }
 }
 const M = N * 2
 const pRe = new Float64Array(M * M), pIm = new Float64Array(M * M)
 const qRe = new Float64Array(M * M), qIm = new Float64Array(M * M)
 // Mirror-symmetric extension: p is odd in x, even in y; q is even in x, odd in y
 for (let y = 0; y < N; y++) {
  for (let x = 0; x < N; x++) {
   const pv = p[y * N + x], qv = q[y * N + x]
   const xr = M - 1 - x, yr = M - 1 - y
   pRe[y * M + x] = pv; pRe[y * M + xr] = -pv
   pRe[yr * M + x] = pv; pRe[yr * M + xr] = -pv
   qRe[y * M + x] = qv; qRe[y * M + xr] = qv
   qRe[yr * M + x] = -qv; qRe[yr * M + xr] = -qv
  }
 }
 fft2d(pRe, pIm, M, false)
 fft2d(qRe, qIm, M, false)
 const zRe = new Float64Array(M * M), zIm = new Float64Array(M * M)
 for (let ky = 0; ky < M; ky++) {
  const wy = PI2 * (ky <= M / 2 ? ky : ky - M) / M
  for (let kx = 0; kx < M; kx++) {
   const wx = PI2 * (kx <= M / 2 ? kx : kx - M) / M
   const idx = ky * M + kx
   const denom = wx * wx + wy * wy
   if (denom < 1e-10) { zRe[idx] = 0; zIm[idx] = 0; continue }
   // Z_hat = (-j*wx*P_hat - j*wy*Q_hat) / (wx^2 + wy^2 + reg)
   // -j*(a + jb) = b - ja
   const d = denom + 0.0025
   zRe[idx] = (wx * pIm[idx] + wy * qIm[idx]) / d
   zIm[idx] = (-wx * pRe[idx] - wy * qRe[idx]) / d
  }
 }
 fft2d(zRe, zIm, M, true)
 const out = new Float32Array(N * N)
 for (let y = 0; y < N; y++) {
  for (let x = 0; x < N; x++) out[y * N + x] = zRe[y * M + x]
 }
 return normPercentile(out)
}

// Step 2: Dark Channel Prior (DCP) atmospheric transmission depth
function darkChannelDepth(r, g, b, N) {
 const minRGB = new Float32Array(N * N)
 for (let i = 0; i < N * N; i++) minRGB[i] = Math.min(r[i], g[i], b[i])
 const dark = minFilter(minRGB, N, N, 3)
 // Atmospheric light A = mean of top 1% brightest dark-channel pixels (clamped away from 0)
 const idx = Array.from({ length: N * N }, (_, i) => i).sort((a, b2) => dark[b2] - dark[a])
 const topK = Math.max(8, (N * N * 0.01) | 0)
 let aR = 0, aG = 0, aB = 0
 for (let k = 0; k < topK; k++) { const i = idx[k]; aR += r[i]; aG += g[i]; aB += b[i] }
 aR = Math.max(0.35, aR / topK); aG = Math.max(0.35, aG / topK); aB = Math.max(0.35, aB / topK)
 const normMin = new Float32Array(N * N)
 for (let i = 0; i < N * N; i++) normMin[i] = Math.min(r[i] / aR, g[i] / aG, b[i] / aB)
 const darkNorm = minFilter(normMin, N, N, 3)
 const trans = new Float32Array(N * N)
 // Higher transmission (darker / more saturated foreground) = closer depth
 for (let i = 0; i < N * N; i++) trans[i] = 1 - 0.85 * darkNorm[i]
 return normPercentile(trans)
}

// Step 3: Local Multi-Scale Texture / Focus Energy (Depth-from-Defocus cue)
function textureFocusDepth(lum, N) {
 const mag = new Float32Array(N * N)
 for (let y = 0; y < N; y++) {
  const ym = Math.max(0, y - 1), yp = Math.min(N - 1, y + 1)
  for (let x = 0; x < N; x++) {
   const xm = Math.max(0, x - 1), xp = Math.min(N - 1, x + 1)
   const gx = lum[y * N + xp] - lum[y * N + xm]
   const gy = lum[yp * N + x] - lum[ym * N + x]
   mag[y * N + x] = Math.hypot(gx, gy)
  }
 }
 const fine = boxFilter(mag, N, N, 3)
 const coarse = boxFilter(mag, N, N, 7)
 const out = new Float32Array(N * N)
 for (let i = 0; i < N * N; i++) out[i] = 0.55 * fine[i] + 0.45 * coarse[i]
 return normPercentile(out)
}

/**
 * Compute zero-pretrained-weights Classical CV 2.5D height map for an Image/Canvas.
 * Returns { raw: Uint8ClampedArray(N*N*4), size: N, canvas: HTMLCanvasElement }.
 */
export function estimateClassicalDepth(image, N = 64) {
 const c = document.createElement('canvas')
 c.width = c.height = N
 const ctx = c.getContext('2d', { willReadFrequently: true })
 ctx.drawImage(image, 0, 0, N, N)
 const d = ctx.getImageData(0, 0, N, N).data

 const r = new Float32Array(N * N)
 const g = new Float32Array(N * N)
 const b = new Float32Array(N * N)
 const lum = new Float32Array(N * N)
 for (let i = 0; i < N * N; i++) {
  const k = i * 4
  r[i] = d[k] / 255
  g[i] = d[k + 1] / 255
  b[i] = d[k + 2] / 255
  lum[i] = 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i]
 }

 const zSfs = sfsFrankotChellappa(lum, N)
 const zDcp = darkChannelDepth(r, g, b, N)
 const zTex = textureFocusDepth(lum, N)

 // Fuse SfS Poisson + Dark Channel Prior + Texture Focus + mild Ground-Plane Perspective
 const fused = new Float32Array(N * N)
 for (let y = 0; y < N; y++) {
  const ground = y / (N - 1) // gentle monocular vertical perspective prior
  for (let x = 0; x < N; x++) {
   const i = y * N + x
   fused[i] = 0.34 * zSfs[i] + 0.30 * zDcp[i] + 0.16 * zTex[i] + 0.20 * ground
  }
 }

 // Edge-preserving Guided Filter aligns relief boundaries cleanly to image edges
 const guided = normPercentile(guidedFilter(lum, fused, N, N, 4, 0.004), 0.02, 0.98)

 // Pack into RGBA height buffer compatible with web/relief.js sculptTile()
 const raw = new Uint8ClampedArray(N * N * 4)
 for (let i = 0; i < N * N; i++) {
  const v = Math.round(guided[i] * 255)
  const k = i * 4
  raw[k] = v; raw[k + 1] = v; raw[k + 2] = v; raw[k + 3] = 255
 }
 const vis = document.createElement('canvas')
 vis.width = vis.height = N
 vis.getContext('2d').putImageData(new ImageData(raw, N, N), 0, 0)
 return { raw, size: N, canvas: vis }
}
