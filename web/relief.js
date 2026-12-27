// Sample every cell in a single, unrotated full-face coordinate system.
// A short vertical return at the perimeter keeps a raised tile sealed.
import * as THREE from 'three';

function pixels(image, size) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(image, 0, 0, size, size);
  return ctx.getImageData(0, 0, size, size).data;
}

export async function loadSurface(url, albedo) {
  const image = new Image();
  image.src = url;
  await image.decode();
  const size = image.width;
  const raw = pixels(image, size);
  const color = pixels(albedo.image, size);
  const detail = new Uint8Array(size * size * 4);
  // Green carries roughness. The red channel modulates fine bump detail.
  for (let i = 0; i < raw.length; i += 4) {
    const y = (color[i] * 3 + color[i+1] * 6 + color[i+2]) / 10;
    detail[i] = 255 - y;
    detail[i+1] = 164 + y * .32;
    detail[i+3] = 255;
  }
  const bump = new THREE.DataTexture(detail, size, size);
  bump.flipY = true;
  bump.magFilter = THREE.LinearFilter;
  bump.minFilter = THREE.LinearMipmapLinearFilter;
  bump.generateMipmaps = true;
  bump.needsUpdate = true;
  return {raw, size, bump};
}

export function sculptTile(row, col, surface, divisions = 72) {
  const n = divisions + 2;
  const geo = new THREE.PlaneGeometry(1, 1, n, n);
  const {position, uv} = geo.attributes;
  const lift = new Float32Array(position.count);
  const tint = new Float32Array(position.count * 3);
  for (let iy = 0; iy <= n; iy++) {
    for (let ix = 0; ix <= n; ix++) {
      const k = iy * (n+1) + ix;
      const x = THREE.MathUtils.clamp((ix-1) / divisions, 0, 1);
      const y = THREE.MathUtils.clamp((iy-1) / divisions, 0, 1);
      const u = (col+x) / 3, v = (row+y) / 3;
      const skirt = ix === 0 || ix === n || iy === 0 || iy === n;
      const rx = x-.5, ry = .5-y;
      const dx = Math.max(0, Math.abs(rx)-.455), dy = Math.max(0, Math.abs(ry)-.455);
      const round = Math.max(0, 1 - .045 / (Math.hypot(dx,dy) || 1));
      const width = skirt ? .962 : .952;
      position.setXYZ(k, (rx - Math.sign(rx)*dx*round)*width,
        (ry - Math.sign(ry)*dy*round)*width, skirt ? -.009 : .002);
      uv.setXY(k,u,1-v);
      tint.fill(skirt ? .13 : 1, k*3, k*3+3);
      if (skirt) continue;
      const p = Math.round(v*(surface.size-1))*surface.size + Math.round(u*(surface.size-1));
      const rim = THREE.MathUtils.smoothstep(Math.min(u,v,1-u,1-v), 0, .024);
      lift[k] = (surface.raw[p*4]/255) * (.20+.80*rim);
    }
  }
  geo.setAttribute("color", new THREE.BufferAttribute(tint, 3));
  geo.userData.lift = lift;
  return geo;
}

export function setHeight(mesh, mm) {
  const geo = mesh.geometry;
  const p = geo.attributes.position;
  const lift = geo.userData.lift;
  for (let i=0; i<p.count; i++) {
    if (p.getZ(i) >= 0) p.setZ(i, .002 + mm / 19 * lift[i]);
  }
  p.needsUpdate = true;
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  mesh.material.bumpScale = mm * .0018;
  mesh.material.roughness = mm ? .68 : .86;
}
