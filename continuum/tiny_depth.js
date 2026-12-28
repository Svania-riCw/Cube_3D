// Zero-Dependency Pure-JS Browser Inference Engine for Scratch-Trained TinyDepthNet (Scheme B)
// Exact bit-accurate forward pass matching scripts/train_tiny_depth_net.py (CoordConv U-Net, 137,601 params, Float16).
import weightsData from './tiny_depth_weights.json'

// IEEE-754 binary16 -> Float32 decoder
function decodeF16B64(b64) {
 const bin = atob(b64)
 const n = bin.length >> 1
 const u8 = new Uint8Array(bin.length)
 for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i)
 const dv = new DataView(u8.buffer)
 const out = new Float32Array(n)
 for (let i = 0; i < n; i++) {
  const h = dv.getUint16(i * 2, true)
  const s = (h >> 15) ? -1 : 1
  const e = (h >> 10) & 0x1f
  const f = h & 0x3ff
  if (e === 0) out[i] = s * (f / 1024) * 6.103515625e-5
  else if (e === 31) out[i] = f ? NaN : s * Infinity
  else out[i] = s * (1 + f / 1024) * Math.pow(2, e - 15)
 }
 return out
}

let decoded = null
function getLayers() {
 if (decoded) return decoded
 decoded = {}
 for (const [name, obj] of Object.entries(weightsData.layers)) {
  decoded[name] = { shape: obj.shape, data: decodeF16B64(obj.b64) }
 }
 return decoded
}

// Conv2d 3x3 padding=1 + optional ReLU (CHW layout)
function conv3x3(inp, cIn, H, W, weight, bias, cOut, relu = true) {
 const out = new Float32Array(cOut * H * W)
 const HW = H * W
 for (let oc = 0; oc < cOut; oc++) {
  const oBase = oc * HW
  const bVal = bias[oc]
  out.fill(bVal, oBase, oBase + HW)
  const wOc = oc * cIn * 9
  for (let ic = 0; ic < cIn; ic++) {
   const iBase = ic * HW
   const wBase = wOc + ic * 9
   const w00 = weight[wBase], w01 = weight[wBase + 1], w02 = weight[wBase + 2]
   const w10 = weight[wBase + 3], w11 = weight[wBase + 4], w12 = weight[wBase + 5]
   const w20 = weight[wBase + 6], w21 = weight[wBase + 7], w22 = weight[wBase + 8]
   for (let y = 0; y < H; y++) {
    const yOff = y * W
    const ym = y > 0 ? (y - 1) * W : -1
    const yp = y + 1 < H ? (y + 1) * W : -1
    for (let x = 0; x < W; x++) {
     let s = inp[iBase + yOff + x] * w11
     if (x > 0) s += inp[iBase + yOff + x - 1] * w10
     if (x + 1 < W) s += inp[iBase + yOff + x + 1] * w12
     if (ym >= 0) {
      s += inp[iBase + ym + x] * w01
      if (x > 0) s += inp[iBase + ym + x - 1] * w00
      if (x + 1 < W) s += inp[iBase + ym + x + 1] * w02
     }
     if (yp >= 0) {
      s += inp[iBase + yp + x] * w21
      if (x > 0) s += inp[iBase + yp + x - 1] * w20
      if (x + 1 < W) s += inp[iBase + yp + x + 1] * w22
     }
     out[oBase + yOff + x] += s
    }
   }
  }
  if (relu) {
   for (let i = oBase; i < oBase + HW; i++) if (out[i] < 0) out[i] = 0
  }
 }
 return out
}

// Conv2d 1x1 + Sigmoid
function conv1x1Sigmoid(inp, cIn, H, W, weight, bias) {
 const HW = H * W
 const out = new Float32Array(HW)
 const b0 = bias[0]
 for (let i = 0; i < HW; i++) {
  let s = b0
  for (let ic = 0; ic < cIn; ic++) s += inp[ic * HW + i] * weight[ic]
  out[i] = 1 / (1 + Math.exp(-s))
 }
 return out
}

// AvgPool2d 2x2 stride 2
function avgPool2(inp, C, H, W) {
 const h2 = H >> 1, w2 = W >> 1
 const out = new Float32Array(C * h2 * w2)
 const HW = H * W, HW2 = h2 * w2
 for (let c = 0; c < C; c++) {
  const iB = c * HW, oB = c * HW2
  for (let y = 0; y < h2; y++) {
   const r0 = (y * 2) * W, r1 = r0 + W
   for (let x = 0; x < w2; x++) {
    const x2 = x * 2
    out[oB + y * w2 + x] = 0.25 * (
     inp[iB + r0 + x2] + inp[iB + r0 + x2 + 1] +
     inp[iB + r1 + x2] + inp[iB + r1 + x2 + 1]
    )
   }
  }
 }
 return out
}

// Bilinear 2x upsample (matches PyTorch align_corners=False) + channel concat with skip
function upsampleConcat(low, cLow, hLow, wLow, skip, cSkip) {
 const H = hLow * 2, W = wLow * 2
 const HW = H * W, HWl = hLow * wLow
 const out = new Float32Array((cLow + cSkip) * HW)
 for (let c = 0; c < cLow; c++) {
  const iB = c * HWl, oB = c * HW
  for (let y = 0; y < H; y++) {
   const sy = Math.max(0, Math.min(hLow - 1, (y + 0.5) * 0.5 - 0.5))
   const y0 = Math.floor(sy), y1 = Math.min(hLow - 1, y0 + 1), wy = sy - y0
   const r0 = y0 * wLow, r1 = y1 * wLow
   for (let x = 0; x < W; x++) {
    const sx = Math.max(0, Math.min(wLow - 1, (x + 0.5) * 0.5 - 0.5))
    const x0 = Math.floor(sx), x1 = Math.min(wLow - 1, x0 + 1), wx = sx - x0
    const v00 = low[iB + r0 + x0], v01 = low[iB + r0 + x1]
    const v10 = low[iB + r1 + x0], v11 = low[iB + r1 + x1]
    const top = v00 + (v01 - v00) * wx
    const bot = v10 + (v11 - v10) * wx
    out[oB + y * W + x] = top + (bot - top) * wy
   }
  }
 }
 out.set(skip, cLow * HW)
 return out
}

export const TINY_DEPTH_PARAMS = weightsData.params

/**
 * Run scratch-trained TinyDepthNet directly in browser JS on an Image/Canvas.
 * Returns { raw: Uint8ClampedArray(64*64*4), size: 64, canvas: HTMLCanvasElement }.
 */
export function estimateTinyNetDepth(image) {
 const N = weightsData.size || 64
 const c = document.createElement('canvas')
 c.width = c.height = N
 const ctx = c.getContext('2d', { willReadFrequently: true })
 ctx.drawImage(image, 0, 0, N, N)
 const d = ctx.getImageData(0, 0, N, N).data

 // Build 5-channel CoordConv input: [R, G, B, coordX, coordY]
 const HW = N * N
 const inp = new Float32Array(5 * HW)
 for (let y = 0; y < N; y++) {
  const cy = -1 + (2 * y) / (N - 1)
  for (let x = 0; x < N; x++) {
   const i = y * N + x, k = i * 4
   inp[i] = d[k] / 255
   inp[HW + i] = d[k + 1] / 255
   inp[2 * HW + i] = d[k + 2] / 255
   inp[3 * HW + i] = -1 + (2 * x) / (N - 1)
   inp[4 * HW + i] = cy
  }
 }

 const L = getLayers()
 const c3 = (x, ci, h, w, name) => conv3x3(x, ci, h, w, L[name + '.weight'].data, L[name + '.bias'].data, L[name + '.bias'].shape[0], true)

 const s1 = c3(c3(inp, 5, 64, 64, 'e1a'), 16, 64, 64, 'e1b')
 const s2 = c3(c3(avgPool2(s1, 16, 64, 64), 16, 32, 32, 'e2a'), 24, 32, 32, 'e2b')
 const s3 = c3(c3(avgPool2(s2, 24, 32, 32), 24, 16, 16, 'e3a'), 40, 16, 16, 'e3b')
 const b = c3(c3(avgPool2(s3, 40, 16, 16), 40, 8, 8, 'e4a'), 56, 8, 8, 'e4b')

 const u3 = c3(upsampleConcat(b, 56, 8, 8, s3, 40), 96, 16, 16, 'd3')
 const u2 = c3(upsampleConcat(u3, 40, 16, 16, s2, 24), 64, 32, 32, 'd2')
 const u1 = c3(upsampleConcat(u2, 24, 32, 32, s1, 16), 40, 64, 64, 'd1')
 const pred = conv1x1Sigmoid(u1, 16, 64, 64, L['head.weight'].data, L['head.bias'].data)

 // Robust 2%-98% percentile stretch for crisp 2.5D relief contrast
 const sorted = Float32Array.from(pred).sort()
 const lo = sorted[Math.floor(HW * 0.02)]
 const hi = sorted[Math.min(HW - 1, Math.floor(HW * 0.98))]
 const span = Math.max(1e-4, hi - lo)
 const raw = new Uint8ClampedArray(HW * 4)
 for (let i = 0; i < HW; i++) {
  const v = Math.round(Math.max(0, Math.min(1, (pred[i] - lo) / span)) * 255)
  const k = i * 4
  raw[k] = v; raw[k + 1] = v; raw[k + 2] = v; raw[k + 3] = 255
 }
 const vis = document.createElement('canvas')
 vis.width = vis.height = N
 vis.getContext('2d').putImageData(new ImageData(raw, N, N), 0, 0)
 return { raw, size: N, canvas: vis }
}
