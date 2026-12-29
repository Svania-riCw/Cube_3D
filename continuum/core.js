import {glb} from '../journey/glb.js'
import * as T from 'three'

import {loadSurface,sculptTile,setHeight} from '../web/relief.js'
import {estimateClassicalDepth} from './classical_depth.js'
import {estimateTinyNetDepth} from './tiny_depth.js'
import {stamp} from '../postmark/viewer.js'
import sites from './atlas/catalog.json'

import log from '../heritage/data/trials.json'
export const $=id=>document.getElementById(id),faces='URFDLB',pi=Math.PI,vec=(...a)=>new T.Vector3(...a)
export const clamp=x=>Math.min(1,Math.max(0,x)),ease=x=>(x=clamp(x),x*x*(3-2*x)),mix=(a,b,x)=>a+(b-a)*x
export const order=[3,2,1,4,5,0],preset=[3,2,1,4,5,0],cubeColors=[0x1caaa0,0xf5ba43,0xea6541,0x497dd0,0xfaf7df,0xb83451]
export const heritage=log.trials.filter(x=>x.verified).sort((a,b)=>a.moves.length-b.moves.length)[0]
export const bytes=id=>{let s=atob($(id).textContent),a=new Uint8Array(s.length);for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return a}
export const blob=(b,type)=>URL.createObjectURL(new Blob([b],{type}))
export async function pic(data,mime='image/jpeg'){
 const im=new Image(),url=blob(typeof data==='string'?bytes(data):data,mime)
 try{im.src=url;await im.decode();return im}finally{URL.revokeObjectURL(url)}
}
const Q=()=>new T.Quaternion()
export const axes=[vec(0,1,0),vec(1,0,0),vec(0,0,1),vec(0,-1,0),vec(-1,0,0),vec(0,0,-1)]
export const rot=[[-1,0],[0,1],[0,0],[1,0],[0,-1],[0,2]].map(([a,b])=>Q().setFromEuler(new T.Euler(a*pi/2,b*pi/2,0)))
function texture(im,flip=true){let t=new T.Texture(im);t.flipY=flip;t.needsUpdate=true;t.anisotropy=4;t.colorSpace=T.SRGBColorSpace;return t}
export function plane(i,size=.985,n=1){
 let g=new T.PlaneGeometry(size,size,n,n),a=g.attributes.uv
 for(let j=0;j<a.count;j++)a.setXY(j,(a.getX(j)+i%3)/3,(a.getY(j)+2-Math.floor(i/3))/3)
 return g
}
const lam=props=>new T.MeshLambertMaterial(props),mesh=(geo,mat)=>new T.Mesh(geo,mat)
const group=(...objs)=>{let g=new T.Group();for(let o of objs)g.add(o);return g}
const list=(len,fn)=>Array.from({length:len},(_,i)=>fn(i))
const graph=new Map(),galleries=new Map(),cloudCache=new Map(),artSurfaces=new Map()
async function site(id){
 let b
 if(id<6)b=bytes('site'+id)
 else if($('packed'+id))b=new Uint8Array(await new Response(new Blob([bytes('packed'+id)]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())
 else{
  const r=await fetch('/cube/3d/'+encodeURIComponent(sites[id].model)+'.glb')
  if(!r.ok)throw Error('缺少场景 '+sites[id].n)
  b=new Uint8Array(await r.arrayBuffer())
 }
 const end=20+new DataView(b.buffer).getUint32(12,true)
 const o=JSON.parse(new TextDecoder().decode(b.subarray(20,end)))
 const att=k=>{
  let a=o.accessors[k],v=o.bufferViews[a.bufferView],C=a.componentType===5123?Uint16Array:Float32Array
  return new T.BufferAttribute(new C(b.buffer,end+8+v.byteOffset,v.byteLength/C.BYTES_PER_ELEMENT),{VEC3:3,VEC2:2,SCALAR:1}[a.type])
 }
 const mats=await Promise.all(o.images.map(async im=>{
  let v=o.bufferViews[im.bufferView],p=end+8+v.byteOffset
  return lam({map:texture(await pic(b.subarray(p,p+v.byteLength)),false)})
 }))
 if(id===2)bridge.material=mats[1]
 return o.nodes[0].children.map(idx=>group(...o.meshes[o.nodes[idx].mesh].primitives.map(p=>{
  let g=new T.BufferGeometry()
  for(let [key,name] of Object.entries({POSITION:'position',NORMAL:'normal',TEXCOORD_0:'uv'}))g.setAttribute(name,att(p.attributes[key]))
  g.setIndex(att(p.indices));return mesh(g,mats[p.material-1])
 })))
}
function whole(){
 const a=bytes('arch'),[nv,nf]=new Uint32Array(a.buffer,0,2)
 const g=new T.BufferGeometry()
 g.setAttribute('position',new T.BufferAttribute(new Float32Array(a.buffer,8,nv*3),3))
 g.setAttribute('uv',new T.BufferAttribute(new Float32Array(a.buffer,8+nv*12,nv*2),2))
 g.setIndex(new T.BufferAttribute(new Uint16Array(a.buffer,8+nv*20,nf*3),1))
 g.computeVertexNormals()
 return mesh(g,lam({color:0xffffff}))
}
export const bridge=whole()
const renderer=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true})
renderer.setClearColor(0,0)
export const scene=new T.Scene(),camera=new T.PerspectiveCamera(31,16/9,.02,120)
const key=new T.DirectionalLight(0xfff3dd,1),fill=new T.DirectionalLight(0xd7e8ff,.5),sky=new T.HemisphereLight(0xffffff,0xfff3e0,2)
const root=group(),solo=group(),haze=group(),xrayGroup=group()
// 3x3 Mirror Dimension cut-seam grid shown in X-Ray Wireframe mode inside solo view
const cutGrid=(()=>{
 const pts=[]
 const ext=1.52,h=.02
 for(let v of [-1.5,-.5,.5,1.5]){
  pts.push(-ext,v,h, ext,v,h, v,-ext,h, v,ext,h)
 }
 // Vertical cut planes rising through the architecture to illustrate Rubik's 3x3 slicing
 for(let v of [-.5,.5]){
  for(let z of [.35,.75,1.15]){
   pts.push(-ext,v,z, ext,v,z, v,-ext,z, v,ext,z)
  }
  for(let a of [-1.5,-.5,.5,1.5]){
   pts.push(a,v,0, a,v,1.25, v,a,0, v,a,1.25)
  }
 }
 const g=new T.BufferGeometry()
 g.setAttribute('position',new T.Float32BufferAttribute(pts,3))
 return new T.LineSegments(g,new T.LineBasicMaterial({color:0xffcf52,transparent:true,opacity:.62}))
})()
const ortho=new T.OrthographicCamera(-1.5,1.5,1.5,-1.5,-10,20)
const clayMat=new T.MeshStandardMaterial({color:0xeceae4,roughness:.88,metalness:.02})
const flatClayMat=new T.MeshBasicMaterial({color:0xe8e6e0})
const heightMat=new T.ShaderMaterial({
 vertexShader:`varying float vZ;void main(){vec4 wp=modelMatrix*vec4(position,1.0);vZ=wp.z;gl_Position=projectionMatrix*viewMatrix*wp;}`,
 fragmentShader:`varying float vZ;void main(){
  float h=clamp((vZ+0.08)/1.85,0.0,1.0);
  gl_FragColor=vec4(h,h,1.0,1.0);
 }`
})
const normalMat=new T.ShaderMaterial({
 vertexShader:`varying vec3 vN;void main(){vN=normalize(mat3(modelMatrix)*normal);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}`,
 fragmentShader:`varying vec3 vN;void main(){vec3 n=normalize(vN);gl_FragColor=vec4(n*0.5+0.5,1.0);}`
})
scene.add(root,solo,bridge,key,fill,sky,haze,xrayGroup)
// Short bevels on a matte plastic shell keep the individual cubies readable in side light.
function bevel(){
 const b=new T.BoxGeometry(1,1,1,7,7,7),{position:p,normal:n}=b.attributes
 const d=[-.494,-.489,-.473,-.428,.428,.473,.489,.494]
 for(let i=0;i<p.count;i++){
  const v=vec(...vec().fromBufferAttribute(p,i).toArray().map(x=>d[Math.round((x+.5)*7)]))
  const k=v.clone().clampScalar(-.428,.428),a=v.sub(k).normalize()
  k.addScaledVector(a,.066);p.setXYZ(i,...k.toArray());n.setXYZ(i,...a.toArray())
 }
 return b
}
function sticker(){
 const s=new T.Shape(),r=.455,d=.383
 s.moveTo(-d,-r);s.lineTo(d,-r);s.quadraticCurveTo(r,-r,r,-d);s.lineTo(r,d);s.quadraticCurveTo(r,r,d,r);s.lineTo(-d,r);s.quadraticCurveTo(-r,r,-r,d);s.lineTo(-r,-d);s.quadraticCurveTo(-r,-r,-d,-r)
 return new T.ShapeGeometry(s,6)
}
const box=bevel(),rim=new T.MeshPhongMaterial({color:0x10191f,specular:0x435461,shininess:22}),cubies=[],tiles=[]
for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++){
 let cubie=mesh(box,rim);root.add(cubie);cubies.push({cubie,p:vec(x,y,z)})
}
for(let f=0;f<6;f++)for(let i=0;i<9;i++){
 let x=i%3-1,y=1-Math.floor(i/3),p=vec(x,y,1).applyQuaternion(rot[f]).round()
 let parent=cubies.find(b=>p.equals(b.p)).cubie
 let node=group();parent.add(node);tiles.push({node,parent,f,i,x,y})
}
export const photos=await Promise.all(list(6,i=>pic('view'+i)))
export const shots=[0,1,3,2,4,5].map(i=>{
 const c=document.createElement('canvas');c.width=c.height=1152
 const v=photos[i],h=v.height;c.getContext('2d').drawImage(v,(v.width-h)/2,0,h,h,0,0,1152,1152);return c
})
export const sets={bridge:shots}
export async function gallery(name,segments=60){
 if(!sets[name])sets[name]=await Promise.all(list(6,i=>pic(name+i)))
 if(!galleries.has(name)){
 const da2Surfaces=[]
 const data=await Promise.all(sets[name].map(async (im,i)=>{
  const img=texture(im),url=blob(bytes('h'+name+i),'image/png'),surface=await loadSurface(url,img)
  URL.revokeObjectURL(url);surface.bump.dispose()
  // Store lightweight 64x64 preview canvas + raw DA2 height for instant switching & comparison
  const c=document.createElement('canvas');c.width=c.height=64
  const tmp=document.createElement('canvas');tmp.width=tmp.height=surface.size
  tmp.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(surface.raw),surface.size,surface.size),0,0)
  c.getContext('2d').drawImage(tmp,0,0,64,64)
  da2Surfaces[i]={raw:surface.raw,size:surface.size,canvas:c}
  let mat=new T.MeshStandardMaterial({map:img,vertexColors:true,roughness:.82})
  return list(9,j=>mesh(sculptTile(Math.floor(j/3),j%3,surface,segments),mat))
 }))
 artSurfaces.set(name+':da2',da2Surfaces)
 galleries.set(name,data)
 }
 return sets[name]
}
function applySurfaceLift(tileMesh,row,col,surface){
 const geo=tileMesh.geometry,{position}=geo.attributes,lift=geo.userData.lift
 const n=Math.round(Math.sqrt(position.count))-1,divisions=n-2
 for(let iy=0;iy<=n;iy++){
  for(let ix=0;ix<=n;ix++){
   const k=iy*(n+1)+ix
   if(ix===0||ix===n||iy===0||iy===n){lift[k]=0;continue}
   const x=clamp((ix-1)/divisions),y=clamp((iy-1)/divisions)
   const u=(col+x)/3,v=(row+y)/3
   const p=Math.round(v*(surface.size-1))*surface.size+Math.round(u*(surface.size-1))
   const rim=T.MathUtils.smoothstep(Math.min(u,v,1-u,1-v),0,.024)
   lift[k]=(surface.raw[p*4]/255)*(.20+.80*rim)
  }
 }
}
export function ensureClassicalSurfaces(name){
 const key=name+':classical'
 if(!artSurfaces.has(key)&&sets[name]){
  const t0=performance.now()
  const list6=sets[name].map(im=>estimateClassicalDepth(im,64))
  list6.ms=Math.round(performance.now()-t0)
  artSurfaces.set(key,list6)
 }
 return artSurfaces.get(key)
}
export function ensureTinyNetSurfaces(name){
 const key=name+':tiny_unet'
 if(!artSurfaces.has(key)&&sets[name]){
  const t0=performance.now()
  const list6=sets[name].map(im=>estimateTinyNetDepth(im))
  list6.ms=Math.round(performance.now()-t0)
  artSurfaces.set(key,list6)
 }
 return artSurfaces.get(key)
}
// Each binary stores six URFDLB maps per theme, baked from the exported ONNX model.
function depthSurfaces(name,engine){
 if(engine==='tiny_unet')return ensureTinyNetSurfaces(name)
 if(engine==='classical')return ensureClassicalSurfaces(name)
 const key=name+':'+engine
 if(!artSurfaces.has(key)&&['scratch','distill'].includes(engine)){
  const idx=['bridge','edo','art','photo'].indexOf(name),size=192,n=size*size
  if(idx<0)return
  const maps=bytes('depth_'+engine)
  if(maps.length!==24*n)throw Error('Invalid depth atlas '+engine)
  artSurfaces.set(key,list(6,f=>{
   const raw=new Uint8ClampedArray(n*4),start=(idx*6+f)*n
   for(let j=0;j<n;j++){
    raw[j*4]=raw[j*4+1]=raw[j*4+2]=maps[start+j]
    raw[j*4+3]=255
   }
   const canvas=document.createElement('canvas')
   canvas.width=canvas.height=size
   canvas.getContext('2d').putImageData(new ImageData(raw,size,size),0,0)
   return {raw,size,canvas}
  }))
 }
 return artSurfaces.get(key)
}
export function registerArtSurfaces(name,engine,surfaces){
 artSurfaces.set(name+':'+engine,surfaces)
}
export function getArtDepthInfo(name,engine='classical',faceIdx=2){
 const da2=artSurfaces.get(name+':da2')
 const alt=depthSurfaces(name,engine)
 if(!da2||!alt)return null
 const f=faceIdx>=0&&faceIdx<6?faceIdx:2
 const dA=da2[f].canvas.getContext('2d').getImageData(0,0,64,64).data
 const tmp=document.createElement('canvas');tmp.width=tmp.height=64
 tmp.getContext('2d').drawImage(alt[f].canvas,0,0,64,64)
 const dB=tmp.getContext('2d').getImageData(0,0,64,64).data
 let mA=0,mB=0,N=4096
 for(let i=0;i<N;i++){mA+=dA[i*4];mB+=dB[i*4]}
 mA/=N;mB/=N
 let cov=0,vA=0,vB=0
 for(let i=0;i<N;i++){const a=dA[i*4]-mA,b=dB[i*4]-mB;cov+=a*b;vA+=a*a;vB+=b*b}
 const r=cov/Math.sqrt(Math.max(1e-6,vA*vB))
 return {da2Canvas:da2[f].canvas,altCanvas:alt[f].canvas,corr:r,ms:alt.ms??null}
}
export function setArtDepthEngine(name,engine='da2'){
 const gal=galleries.get(name)
 if(!gal)return
 const surfs=depthSurfaces(name,engine)||artSurfaces.get(name+':da2')
 if(!surfs)return
 for(let f=0;f<6;f++){
  for(let j=0;j<9;j++)applySurfaceLift(gal[f][j],Math.floor(j/3),j%3,surfs[f])
 }
 lastLevel=-1
}
export async function activate(name){
 await gallery(name);select(name)
}
export function select(name){if(galleries.has(name))graph.set('art',galleries.get(name));lastLevel=-1;lastKind=''
}
let ab=bytes('cloud'),count=ab.length/9,gcloud=new T.BufferGeometry()
gcloud.setAttribute('position',new T.BufferAttribute(Float32Array.from(new Int16Array(ab.buffer,0,count*3),v=>v/10000),3))
gcloud.setAttribute('color',new T.BufferAttribute(Float32Array.from(new Uint8Array(ab.buffer,count*6),v=>Math.pow(v/255,2.2)),3))
const dots=new T.Points(gcloud,new T.PointsMaterial({vertexColors:true,sizeAttenuation:false,size:1.8}))
haze.add(dots)
graph.set('real',await Promise.all(list(6,site)))
const patch=sticker(),finish=c=>new T.MeshPhongMaterial({color:c,specular:0x25201d,shininess:45})
graph.set('color',cubeColors.map(c=>{let mat=finish(c);return list(9,i=>mesh(patch,mat))}))
graph.set('cover',[graph.get('real')[2],...graph.get('color').slice(1)])
graph.set('scan',list(6,i=>list(9,j=>mesh(patch,finish(0x314650)))))
export function scanColors(colors){
 graph.get('scan').flat().forEach((o,i)=>o.material.color.set(colors[i]??0x304650))
}
let disposed=[],lastLevel=-1,lastKind=''
await gallery('edo',$('studio')?60:12)
select('edo')
const cache=new Map()
export async function ensureSites(ids){
 const real=graph.get('real')
 await Promise.all(ids.filter(id=>id>=6&&sites[id].model).map(async id=>{
  if(!cache.has(id))cache.set(id,site(id).catch(e=>{cache.delete(id);throw e}))
  real[id]=await cache.get(id)
 }))
}
export function setJourney(ids){
 for(const id of cache.keys()){
  if(cache.size<=36)break
  const real=graph.get('real')
  if(!real[id]||ids.includes(id))continue
  for(const g of real[id])g.traverse(m=>{m.geometry?.dispose();m.material?.map?.dispose();m.material?.dispose()})
  if(cloudCache.has(id)){cloudCache.get(id).geometry?.dispose();cloudCache.get(id).material?.dispose();cloudCache.delete(id)}
  cache.delete(id);delete real[id]
 }
 for(let x of disposed)x.dispose()
 disposed=[]
 let posters=[],parts=[],paper=[]
 list(6,i=>ids[i]).forEach((id,j)=>{
  if(id==null){let m=finish(0x2a414d);disposed.push(m);parts[order[j]]=posters[order[j]]=list(9,()=>mesh(patch,m));return}
  const f=order[j],im=stamp(sites[id],j),map=texture(im),m=new T.MeshBasicMaterial({map})
  disposed.push(m,map);paper[f]=im
  posters[f]=list(9,i=>{let g=plane(i);disposed.push(g);return mesh(g,m)})
  if(sites[id].model)parts[f]=graph.get('real')[id]
  else{
   const field=im.getContext('2d').getImageData(0,0,768,768).data
   let mat=lam({map});disposed.push(mat)
   parts[f]=list(9,i=>{
    let g=plane(i,.986,60),a=g.attributes.position,uv=g.attributes.uv
    for(let p=0;p<a.count;p++){
     let at=(Math.min(767,Math.round((1-uv.getY(p))*767))*768+Math.round(uv.getX(p)*767))*4
     a.setZ(p,.018+.064*(1-(field[at]+field[at+1]*2+field[at+2])/1020))
    }
    g.computeVertexNormals();disposed.push(g);return mesh(g,mat)
   })
  }
 })

 graph.set('custom',parts);graph.set('paper',posters);lastKind=''
 return paper
}
function rotate(obj,m,t){
 let axis=axes[faces.indexOf(m[0])]
 if(axis.dot(obj.position)<.99)return
 let q=Q().setFromAxisAngle(axis,-pi*.5*(m[1]==='2'?2:m[1]==="'"?-1:1)*t)
 obj.position.applyQuaternion(q);obj.quaternion.premultiply(q)
 if(t===1)obj.position.round()
}
export function status(){
 return cubies.every(({cubie,p})=>cubie.position.clone().round().equals(p)&&cubie.quaternion.angleTo(Q())<1e-5)
}
function buildSiteCloud(tileGroups){
 const pos=[],col=[]
 const tmpC=document.createElement('canvas'),tmpG=tmpC.getContext('2d',{willReadFrequently:true})
 const texCache=new Map()
 const sampleImg=img=>{
  if(!img)return null
  if(texCache.has(img))return texCache.get(img)
  const w=Math.min(256,img.width||256),h=Math.min(256,img.height||256)
  tmpC.width=w;tmpC.height=h;tmpG.drawImage(img,0,0,w,h)
  const data={w,h,d:tmpG.getImageData(0,0,w,h).data}
  texCache.set(img,data);return data
 }
 tileGroups.forEach((grp,i)=>{
  const ox=i%3-1,oy=1-Math.floor(i/3)
  grp.traverse(m=>{
   if(!m.isMesh||!m.geometry?.attributes?.position)return
   const p=m.geometry.attributes.position,uv=m.geometry.attributes.uv
   const tex=sampleImg(m.material?.map?.image)
   const step=Math.max(1,Math.floor(p.count/5500))
   for(let k=0;k<p.count;k+=step){
    pos.push(p.getX(k)+ox,p.getY(k)+oy,p.getZ(k))
    if(tex&&uv){
     const u=clamp(uv.getX(k)),v=clamp(uv.getY(k))
     const px=Math.min(tex.w-1,Math.floor(u*tex.w)),py=Math.min(tex.h-1,Math.floor(v*tex.h))
     const idx=4*(py*tex.w+px)
     col.push(Math.pow(tex.d[idx]/255,2.1),Math.pow(tex.d[idx+1]/255,2.1),Math.pow(tex.d[idx+2]/255,2.1))
    }else{
     col.push(.92,.78,.48)
    }
   }
  })
 })
 const g=new T.BufferGeometry()
 g.setAttribute('position',new T.Float32BufferAttribute(pos,3))
 g.setAttribute('color',new T.Float32BufferAttribute(col,3))
 return new T.Points(g,new T.PointsMaterial({vertexColors:true,sizeAttenuation:false,size:2.3}))
}
function getSiteCloud(siteId,tileGroups){
 if(siteId!=null&&cloudCache.has(siteId))return cloudCache.get(siteId)
 const pts=buildSiteCloud(tileGroups)
 if(siteId!=null)cloudCache.set(siteId,pts)
 return pts
}
let wireActive=false,clayActive=false
function setSoloWireframe(on){
 if(wireActive===on)return
 solo.traverse(m=>{if(m.isMesh&&m.material){
  const mats=Array.isArray(m.material)?m.material:[m.material]
  for(let mt of mats)mt.wireframe=on
 }})
 wireActive=on
}
function setClay(on){
 if(clayActive===on)return
 const apply=m=>{
  if(!m.isMesh)return
  if(on){
   if(!m.userData._origMat)m.userData._origMat=m.material
   m.material=clayMat
  }else if(m.userData._origMat){
   m.material=m.userData._origMat
   delete m.userData._origMat
  }
 }
 for(const {node} of tiles)node.traverse(apply)
 apply(bridge)
 clayActive=on
}
function sync(kind,f,level,spread,moves,next,portion,fold=1){
 if(kind!==lastKind){
  setSoloWireframe(false)
  setClay(false)
  for(let t of tiles)t.node.clear()
  for(let t of tiles)t.node.add(graph.get(kind)[t.f][t.i])
  lastKind=kind
 }
 if(kind==='art'&&level!==lastLevel){
  for(let tile of graph.get('art').flat())setHeight(tile,level*6.5)
  lastLevel=level
 }
 const zScale=(['real','little','custom'].includes(kind))?Math.max(level,.0005):1
 const folding=f===-1&&fold<1
 for(let {node,parent,f:id,i,x,y} of tiles){
  if(id===f){
   if(node.parent!==solo)solo.add(node)
   node.quaternion.identity();node.position.set(x*(1+spread),y*(1+spread),0)
   node.scale.set(1,1,zScale)
  }else if(folding){
   if(node.parent!==root)root.add(node)
   const u=ease(clamp((fold-(id*.042+(i%9)*.014))/.64))
   const lift=Math.sin(pi*u)
   const dist=(1-u)*3.55+lift*(i===4?0:.48)
   const split=.32*(1-u)+lift*.42
   const twist=(id%2?1:-1)*(.32*(1-u)+.9*lift)
   const c=Math.cos(twist),s=Math.sin(twist)
   const lx=x*(1+split),ly=y*(1+split)
   const rx=lx*c-ly*s,ry=lx*s+ly*c
   const sc=mix(1.32,1,u)
   node.position.set(rx,ry,1.496+dist).applyQuaternion(rot[id])
   const qSpin=Q().setFromAxisAngle(axes[2],twist)
   node.quaternion.copy(rot[id]).multiply(qSpin)
   node.rotateX(y*lift*.24);node.rotateY(-x*lift*.24)
   node.scale.set(sc,sc,sc*zScale)
  }else{
   if(node.parent!==parent)parent.add(node)
   node.quaternion.copy(rot[id]);node.position.copy(axes[id]).multiplyScalar(.496)
   node.scale.set(1,1,zScale)
  }
 }
 if(f===-1){
  const coreScale=folding?mix(.65,1,ease(clamp(fold*1.35))):1
  for(let {cubie,p} of cubies){
   cubie.position.copy(p);cubie.quaternion.identity()
   if(!folding){
    for(let m of moves)rotate(cubie,m,1)
    if(next)rotate(cubie,next,ease(portion))
   }
   cubie.position.multiplyScalar((1+spread)*(folding?mix(1.38,1,ease(clamp(fold*1.25))):1))
   cubie.scale.setScalar(coreScale)
  }
 }
}
export function captureFaces(kind='custom',bgImgs=null){
 const prevW=surfaceCanvas.width,prevH=surfaceCanvas.height
 const size=384
 resize(size,size)
 setSoloWireframe(false)
 bridge.visible=false;haze.visible=false;xrayGroup.visible=false;root.visible=false;solo.visible=true
 key.intensity=1.05;sky.intensity=2.45;fill.intensity=.55
 key.position.set(-2.5,-3.2,8);fill.position.set(4,3,4)
 ortho.position.set(0,0,12);ortho.up.set(0,1,0);ortho.lookAt(0,0,0);ortho.updateProjectionMatrix()
 const palettes=[['#223842','#31505c'],['#2f3a2e','#465643'],['#3d3326','#5a4a35'],['#263447','#394e69'],['#3b2b34','#573e4c'],['#253d38','#375c54']]
 const out=[]
 for(let f=0;f<6;f++){
  sync(kind,f,1,0,[],'',0,1)
  renderer.render(scene,ortho)
  const c=document.createElement('canvas');c.width=c.height=size
  const g=c.getContext('2d')
  // Subtle architectural survey plate ensures unique non-empty borders even around slender towers
  const gr=g.createLinearGradient(0,0,size,size)
  gr.addColorStop(0,palettes[f][0]);gr.addColorStop(1,palettes[f][1])
  g.fillStyle=gr;g.fillRect(0,0,size,size)
  if(bgImgs?.[f]){
   g.save();g.globalAlpha=.24;g.drawImage(bgImgs[f],0,0,size,size);g.restore()
  }
  g.strokeStyle='rgba(242,198,142,0.16)';g.lineWidth=1
  for(let k=1;k<6;k++){
   const p=k*size/6
   g.beginPath();g.moveTo(p,0);g.lineTo(p,size);g.moveTo(0,p);g.lineTo(size,p);g.stroke()
  }
  g.drawImage(surfaceCanvas,0,0)
  out.push(c)
 }
 if(prevW>1&&prevH>1)resize(prevW,prevH)
 return out
}
export function captureClayFaces(kind='custom'){
 const prevW=surfaceCanvas.width,prevH=surfaceCanvas.height,size=384
 resize(size,size)
 setSoloWireframe(false);setClay(false)
 bridge.visible=false;haze.visible=false;xrayGroup.visible=false;root.visible=false;solo.visible=true
 ortho.position.set(0,0,12);ortho.up.set(0,1,0);ortho.lookAt(0,0,0);ortho.updateProjectionMatrix()
 const prevOverride=scene.overrideMaterial
 scene.overrideMaterial=flatClayMat
 const out=[]
 for(let f=0;f<6;f++){
  sync(kind,f,1,0,[],'',0,1)
  renderer.render(scene,ortho)
  const c=document.createElement('canvas');c.width=c.height=size
  const g=c.getContext('2d')
  g.fillStyle='#e2ded4';g.fillRect(0,0,size,size)
  g.drawImage(surfaceCanvas,0,0)
  out.push(c)
 }
 scene.overrideMaterial=prevOverride
 if(prevW>1&&prevH>1)resize(prevW,prevH)
 return out
}
// Capture GPU-exact 3D Elevation (z) + World Normal (nx,ny,nz) + monochrome white-clay 3D relief for all 6 faces
export function captureGeoFaces(kind='custom'){
 const prevW=surfaceCanvas.width,prevH=surfaceCanvas.height,size=384
 resize(size,size)
 setSoloWireframe(false);setClay(false)
 bridge.visible=false;haze.visible=false;xrayGroup.visible=false;root.visible=false;solo.visible=true
 ortho.position.set(0,0,12);ortho.up.set(0,1,0);ortho.lookAt(0,0,0);ortho.updateProjectionMatrix()
 const tmpC=document.createElement('canvas');tmpC.width=tmpC.height=size
 const tmpG=tmpC.getContext('2d',{willReadFrequently:true})
 const facesData=[],visCanvases=[]
 const prevOverride=scene.overrideMaterial
 for(let f=0;f<6;f++){
  sync(kind,f,1,0,[],'',0,1)
  // Pass 1: 16-bit Elevation + Occupancy
  scene.overrideMaterial=heightMat
  renderer.render(scene,ortho)
  tmpG.clearRect(0,0,size,size);tmpG.drawImage(surfaceCanvas,0,0)
  const hRaw=tmpG.getImageData(0,0,size,size).data
  // Pass 2: World Surface Normals (nx, ny, nz)
  scene.overrideMaterial=normalMat
  renderer.render(scene,ortho)
  tmpG.clearRect(0,0,size,size);tmpG.drawImage(surfaceCanvas,0,0)
  const nRaw=tmpG.getImageData(0,0,size,size).data

  const N=size*size
  const height=new Float32Array(N)
  const occ=new Uint8Array(N)
  const nx=new Float32Array(N),ny=new Float32Array(N),nz=new Float32Array(N)
  let hMin=1,hMax=0
  for(let i=0;i<N;i++){
   const k=i*4
   if(hRaw[k+3]>128&&hRaw[k+2]>128){
    const z=hRaw[k]/255
    height[i]=z;occ[i]=1
    if(z<hMin)hMin=z;if(z>hMax)hMax=z
    nx[i]=nRaw[k]/127.5-1;ny[i]=nRaw[k+1]/127.5-1;nz[i]=nRaw[k+2]/127.5-1
   }else{
    height[i]=0;occ[i]=0;nx[i]=0;ny[i]=0;nz[i]=1
   }
  }
  facesData.push({size,height,occ,nx,ny,nz})

  // Pass 3: Synthesize crisp Monochrome White-Clay 3D Relief (ZERO color/hue!) for 4-step visual display
  const visC=document.createElement('canvas');visC.width=visC.height=size
  const vg=visC.getContext('2d'),vImg=vg.createImageData(size,size)
  const span=Math.max(0.02,hMax-hMin)
  for(let i=0;i<N;i++){
   const k=i*4
   if(!occ[i]){
    // Neutral dark charcoal backdrop so white clay relief pops with zero color cast
    vImg.data[k]=22;vImg.data[k+1]=24;vImg.data[k+2]=28;vImg.data[k+3]=255
    continue
   }
   const normH=clamp((height[i]-hMin)/span)
   // Pure achromatic white-plaster shading driven strictly by 3D surface normals + elevation
   const lambert=clamp(0.42+0.58*(nx[i]*(-0.46)+ny[i]*(-0.42)+nz[i]*0.78))
   const lum=Math.round(clamp((0.46+0.34*normH)*(0.58+0.52*lambert))*248)
   vImg.data[k]=lum
   vImg.data[k+1]=lum
   vImg.data[k+2]=lum
   vImg.data[k+3]=255
  }
  vg.putImageData(vImg,0,0)
  visCanvases.push(visC)
 }
 scene.overrideMaterial=prevOverride
 if(prevW>1&&prevH>1)resize(prevW,prevH)
 return {facesData,visCanvases}
}
export function renderThumb(kind='custom',size=220){
 const prevW=surfaceCanvas.width,prevH=surfaceCanvas.height
 resize(size,size)
 const snap=document.createElement('canvas');snap.width=snap.height=size
 snap.getContext('2d').drawImage(render({kind,f:-1,az:.62,el:.46,span:7.1,y:.5}),0,0)
 if(prevW>1&&prevH>1)resize(prevW,prevH)
 return snap
}
export function resize(w,h){if(renderer.domElement.width!==w||renderer.domElement.height!==h)renderer.setSize(w,h,false)}
export const surfaceCanvas=renderer.domElement
export function render({kind='real',f=-1,az=.66,el=.48,level=1,span=7.35,x=.5,y=.5,pan=.53,spread=0,moves=[],next='',portion=0,turn,focus,points=1,eye,look,fov=31,sun=0,fold=1,xray=0,siteId=null,clay=false,studioLight=false}={}){
 const w=surfaceCanvas.width,h=surfaceCanvas.height
 const isCloudXray=f>=0&&xray===2&&!['arch','cloud'].includes(kind)
 const useCendereCloud=isCloudXray&&siteId===2
 bridge.visible=kind==='arch'
 haze.visible=kind==='cloud'||useCendereCloud
 solo.visible=f>=0&&!bridge.visible&&!haze.visible&&!isCloudXray
 root.visible=f<0&&!bridge.visible&&!haze.visible
 xrayGroup.visible=false
 xrayGroup.clear()
 if(solo.visible||root.visible||isCloudXray)sync(kind,f,level,xray===1&&f>=0?Math.max(spread,.1):spread,moves,next,portion,fold)
 setClay(clay&&!isCloudXray&&['custom','real','arch'].includes(kind))
 if(solo.visible&&xray===1){
  setSoloWireframe(true)
  xrayGroup.add(cutGrid);xrayGroup.visible=true
 }else{
  setSoloWireframe(false)
 }
 if(isCloudXray&&!useCendereCloud){
  const tileset=graph.get(kind)?.[f]
  if(tileset){
   const pts=getSiteCloud(siteId,tileset)
   pts.material.size=Math.max(1.5,2.4*w/1500)
   xrayGroup.add(pts);xrayGroup.visible=true
  }
 }
 dots.material.size=Math.max(1,1.94*w/1700);gcloud.setDrawRange(0,Math.round((useCendereCloud?1:points)*count))
 root.quaternion.identity();if(turn)root.quaternion.copy(turn)
 const single=!root.visible
 let natural=['real','arch','custom','cloud','cover'].includes(kind)
 key.intensity=natural?.81:kind==='art'?2.55:1.47;sky.intensity=natural?2.48:kind==='art'?1.65:1.98
 fill.intensity=natural?.45:.68
 if(studioLight){key.intensity=2.02;sky.intensity=.81;fill.intensity=.32}
 key.position.copy(single?vec(-3.8+sun,-4.2,kind==='art'?2.2:7):vec(4,7,5))
 fill.position.copy(single?vec(5,3,3):vec(-4,2,-3))
 camera.up.copy(single?axes[2]:axes[0]);camera.clearViewOffset();camera.fov=fov;camera.aspect=w/h
 const target=focus||vec(0,0,single?pan:0),d=span/2/Math.tan(fov*pi/360)
 let dir=vec(Math.sin(az)*Math.cos(el),Math.sin(el),Math.cos(az)*Math.cos(el))
 if(single)dir.set(dir.x,-dir.z,dir.y)
 camera.position.copy(eye||dir.multiplyScalar(d).add(target))
 camera.lookAt(look||target);camera.setViewOffset(w,h,(.5-x)*w,(.5-y)*h,w,h);camera.updateProjectionMatrix()
 renderer.render(scene,camera)
 return surfaceCanvas
}
export function palette(colors){
 graph.get('color').forEach((objects,i)=>objects[0].material.color.set(colors?.[i]??cubeColors[i]))
}

export function exportCube(kind,level){
 setSoloWireframe(false);setClay(false)
 sync(kind,-1,level,0,[],'',0,1)
 root.quaternion.identity();root.visible=true
 for(let {cubie,p} of cubies)cubie.name='Cubie_'+p.toArray().join('_')
 for(let {node,f,i} of tiles){node.visible=true;node.name=faces[f]+'-'+(i+1)}
 return glb(root,'World in a Cube')
}

export function copySite(id){
 const building=group()
 graph.get('real')[id].forEach((piece,i)=>{
  const part=piece.clone()
  part.position.set(i%3-1,1-Math.floor(i/3),0)
  building.add(part)
 })
 return building
}

export function renderScene(world,view,w,h){
 resize(w,h)
 renderer.render(world,view)
 return surfaceCanvas
}

// Evaluate a second exposure when a roof or water surface hides the base map.
// A low-pass image suppresses aliased roof pixels on either side of a cut.
export function surveyViews(views,plates){
 return views.map((image,f)=>{
  const survey=document.createElement('canvas')
  const size=survey.width=survey.height=image.width
  const ctx=survey.getContext('2d')
  ctx.drawImage(image,0,0)
  ctx.filter='blur(2.5px)'
  ctx.drawImage(image,0,0)
  ctx.filter='none'
  ctx.globalAlpha=.32
  ctx.drawImage(plates[f],0,0,size,size)
  return survey
 })
}
