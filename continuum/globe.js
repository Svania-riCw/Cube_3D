import * as T from 'three'
import land from '../postmark/land.json'

const pi=Math.PI,TAU=pi*2
const DEG=pi/180

export function latLonToVec3(lat,lon,r=1){
 const phi=(lon+180)*DEG
 const theta=(90-lat)*DEG
 return new T.Vector3(
  -r*Math.cos(phi)*Math.sin(theta),
  r*Math.cos(theta),
  r*Math.sin(phi)*Math.sin(theta)
 )
}

function makeNoise(seed){
 let s=seed>>>0
 const rand=()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296)
 const gW=128,gH=64
 const grid=Float32Array.from({length:gW*gH},rand)
 const sample=(u,v)=>{
  const x=((u%1)+1)%1*gW,y=Math.max(0,Math.min(gH-1.001,v*(gH-1)))
  const x0=Math.floor(x),y0=Math.floor(y),x1=(x0+1)%gW,y1=Math.min(gH-1,y0+1)
  const fx=x-x0,fy=y-y0,ux=fx*fx*(3-2*fx),uy=fy*fy*(3-2*fy)
  const a=grid[y0*gW+x0],b=grid[y0*gW+x1],c=grid[y1*gW+x0],d=grid[y1*gW+x1]
  return (a+(b-a)*ux)+(c-a+(a-b-c+d)*ux)*uy
 }
 return (u,v)=>sample(u,v)*.55+sample(u*2.1+.17,v*2.1+.31)*.30+sample(u*4.3+.53,v*4.3+.19)*.15
}

function traceLand(ctx,W,H){
 ctx.beginPath()
 for(const ring of land){
  for(let i=0;i<ring.length;i++){
   const x=(ring[i][0]+180)/360*W
   const y=(90-ring[i][1])/180*H
   if(i===0)ctx.moveTo(x,y)
   else ctx.lineTo(x,y)
  }
  ctx.closePath()
 }
}

function buildEarthTextures(){
 const W=2048,H=1024
 const fbm=makeNoise(202612)
 const fbm2=makeNoise(88104)

 // 1. Albedo (Realistic natural Earth: deep oceans + coastal shelf + biome-shaded continents)
 const colC=document.createElement('canvas');colC.width=W;colC.height=H
 const g=colC.getContext('2d')

 // Deep natural ocean gradient
 const ocean=g.createLinearGradient(0,0,0,H)
 ocean.addColorStop(0,'#193b5c')
 ocean.addColorStop(.12,'#0c2a4d')
 ocean.addColorStop(.32,'#0a2748')
 ocean.addColorStop(.50,'#0e355e')
 ocean.addColorStop(.68,'#0a2748')
 ocean.addColorStop(.88,'#0c2a4d')
 ocean.addColorStop(1,'#1e4263')
 g.fillStyle=ocean
 g.fillRect(0,0,W,H)

 // Subtle bathymetry variation across ocean basins
 const bathC=document.createElement('canvas');bathC.width=256;bathC.height=128
 const bg=bathC.getContext('2d'),bImg=bg.createImageData(256,128)
 for(let y=0;y<128;y++)for(let x=0;x<256;x++){
  const n=fbm(x/256,y/128),i=(y*256+x)*4
  bImg.data[i]=22;bImg.data[i+1]=82;bImg.data[i+2]=135;bImg.data[i+3]=Math.round(n*42)
 }
 bg.putImageData(bImg,0,0)
 g.save();g.imageSmoothingEnabled=true;g.drawImage(bathC,0,0,W,H);g.restore()

 // Shallow continental shelf turquoise glow around coastlines
 g.save()
 traceLand(g,W,H)
 g.lineJoin='round'
 g.strokeStyle='rgba(36,118,162,0.34)';g.lineWidth=18;g.stroke()
 g.strokeStyle='rgba(54,152,190,0.28)';g.lineWidth=8;g.stroke()
 g.restore()

 // Biome-shaded continents clipped to land polygons
 g.save()
 traceLand(g,W,H)
 g.clip()

 // Base latitude biome ramp
 const bio=g.createLinearGradient(0,0,0,H)
 bio.addColorStop(0,'#e8eff3')      // Arctic ice
 bio.addColorStop(.09,'#cfdbe2')    // High tundra
 bio.addColorStop(.16,'#526c4f')    // Boreal forest
 bio.addColorStop(.26,'#496f43')    // Temperate lush
 bio.addColorStop(.36,'#6f8752')    // Warm temperate / steppe
 bio.addColorStop(.44,'#37693b')    // Subtropical green
 bio.addColorStop(.50,'#275832')    // Equatorial rainforest
 bio.addColorStop(.57,'#477240')    // Southern tropics
 bio.addColorStop(.67,'#7d8a55')    // Southern temperate
 bio.addColorStop(.82,'#b8c8cf')    // Sub-Antarctic
 bio.addColorStop(.88,'#e5edf2')    // Antarctica ice sheet
 bio.addColorStop(1,'#f0f5f8')
 g.fillStyle=bio
 g.fillRect(0,0,W,H)

 // Authentic regional desert & highland belts (Sahara, Arabia, Central Asia, Outback, SW US, Andes)
 const aridZones=[
  [12,23,24,11,'#c6ad7e',.88],    // Sahara
  [44,24,14,10,'#c9b183',.82],    // Arabian Peninsula
  [65,41,22,10,'#b59e72',.66],    // Central Asia / Gobi / Taklamakan
  [86,33,13,7,'#a5967e',.55],     // Tibetan Plateau
  [134,-24,17,9,'#c29869',.78],   // Australian Outback
  [-109,33,12,9,'#b89b6e',.62],   // SW US / Sonora
  [18,-23,7,8,'#bba174',.58],     // Kalahari / Namib
  [-69,-24,5,14,'#a49378',.55]    // Andes highland spine
 ]
 for(const [lon,lat,rxDeg,ryDeg,col,alpha] of aridZones){
  const cx=(lon+180)/360*W,cy=(90-lat)/180*H
  const rx=rxDeg/360*W,ry=ryDeg/180*H
  g.save();g.translate(cx,cy);g.scale(rx,ry)
  const rg=g.createRadialGradient(0,0,0,0,0,1)
  rg.addColorStop(0,col);rg.addColorStop(.62,col);rg.addColorStop(1,col+'00')
  g.globalAlpha=alpha;g.fillStyle=rg;g.fillRect(-1,-1,2,2);g.restore()
 }

 // Organic topographic detail & mountain relief shading over continents
 const topC=document.createElement('canvas');topC.width=512;topC.height=256
 const tg=topC.getContext('2d'),tImg=tg.createImageData(512,256)
 for(let y=0;y<256;y++)for(let x=0;x<512;x++){
  const n=fbm(x/512*1.4,y/256*1.4),n2=fbm2(x/512*3.1,y/256*3.1)
  const v=n*.65+n2*.35,i=(y*512+x)*4
  const light=v>.52?255:24
  tImg.data[i]=light;tImg.data[i+1]=light;tImg.data[i+2]=light-10
  tImg.data[i+3]=Math.round(Math.abs(v-.5)*115)
 }
 tg.putImageData(tImg,0,0)
 g.save();g.globalAlpha=.52;g.drawImage(topC,0,0,W,H);g.restore()

 // Subtle crisp shoreline rim
 traceLand(g,W,H)
 g.strokeStyle='rgba(205,222,196,0.28)';g.lineWidth=1.4;g.stroke()
 g.restore()

 // 2. Specular Map (Ocean shiny, land matte)
 const specC=document.createElement('canvas');specC.width=1024;specC.height=512
 const sg=specC.getContext('2d')
 sg.fillStyle='#969696';sg.fillRect(0,0,1024,512)
 traceLand(sg,1024,512);sg.fillStyle='#101010';sg.fill()

 // 3. Bump Map (Ocean flat, continents & mountains raised)
 const bumpC=document.createElement('canvas');bumpC.width=1024;bumpC.height=512
 const bmg=bumpC.getContext('2d')
 bmg.fillStyle='#000000';bmg.fillRect(0,0,1024,512)
 bmg.save();traceLand(bmg,1024,512);bmg.clip()
 bmg.fillStyle='#787878';bmg.fillRect(0,0,1024,512)
 bmg.drawImage(topC,0,0,1024,512)
 bmg.restore()

 // 4. Subtle Translucent Cloud Layer
 const cldC=document.createElement('canvas');cldC.width=1024;cldC.height=512
 const cg=cldC.getContext('2d'),cImg=cg.createImageData(1024,512)
 for(let y=0;y<512;y++)for(let x=0;x<1024;x++){
  const u=x/1024,v=y/512
  const swirl=Math.sin(v*pi*5+u*TAU*2)*.035
  const n=fbm2(u*1.8+swirl,v*2.4)*.62+fbm(u*3.6-swirl,v*3.8)*.38
  const a=Math.max(0,(n-.56)/.44)
  const i=(y*1024+x)*4
  cImg.data[i]=244;cImg.data[i+1]=248;cImg.data[i+2]=255
  cImg.data[i+3]=Math.round(Math.pow(a,1.35)*145)
 }
 cg.putImageData(cImg,0,0)

 const mkTex=(c,srgb=false)=>{
  const t=new T.CanvasTexture(c)
  t.anisotropy=4
  if(srgb)t.colorSpace=T.SRGBColorSpace
  t.needsUpdate=true
  return t
 }
 return {
  map:mkTex(colC,true),
  specularMap:mkTex(specC,false),
  bumpMap:mkTex(bumpC,false),
  clouds:mkTex(cldC,true)
 }
}

function buildGraticule(){
 const pts=[],r=1.003
 for(let lon=-180;lon<180;lon+=30){
  for(let lat=-80;lat<80;lat+=4){
   const a=latLonToVec3(lat,lon,r),b=latLonToVec3(lat+4,lon,r)
   pts.push(a.x,a.y,a.z,b.x,b.y,b.z)
  }
 }
 for(let lat=-60;lat<=60;lat+=30){
  for(let lon=-180;lon<180;lon+=4){
   const a=latLonToVec3(lat,lon,r),b=latLonToVec3(lat,lon+4,r)
   pts.push(a.x,a.y,a.z,b.x,b.y,b.z)
  }
 }
 const geo=new T.BufferGeometry()
 geo.setAttribute('position',new T.Float32BufferAttribute(pts,3))
 return new T.LineSegments(geo,new T.LineBasicMaterial({color:0xa8d6ff,transparent:true,opacity:.14}))
}

function buildAtmosphere(){
 const mat=new T.ShaderMaterial({
  transparent:true,
  side:T.BackSide,
  blending:T.AdditiveBlending,
  depthWrite:false,
  vertexShader:`
   varying vec3 vNormal;
   void main(){
    vNormal=normalize(normalMatrix*normal);
    gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);
   }`,
  fragmentShader:`
   varying vec3 vNormal;
   void main(){
    float rim=pow(max(0.0,0.68-dot(vNormal,vec3(0.0,0.0,1.0))),2.6);
    gl_FragColor=vec4(0.30,0.66,1.0,rim*0.88);
   }`
 })
 return new T.Mesh(new T.SphereGeometry(1.10,64,48),mat)
}

function buildStarfield(){
 let s=7721
 const rand=()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296)
 const N=520,pos=new Float32Array(N*3),col=new Float32Array(N*3)
 for(let i=0;i<N;i++){
  const u=rand()*2-1,a=rand()*TAU,rr=Math.sqrt(1-u*u),R=16+rand()*10
  pos[i*3]=R*rr*Math.cos(a);pos[i*3+1]=R*u;pos[i*3+2]=R*rr*Math.sin(a)
  const b=.55+rand()*.45
  col[i*3]=b*(.88+rand()*.12);col[i*3+1]=b*(.92+rand()*.08);col[i*3+2]=b
 }
 const geo=new T.BufferGeometry()
 geo.setAttribute('position',new T.BufferAttribute(pos,3))
 geo.setAttribute('color',new T.BufferAttribute(col,3))
 return new T.Points(geo,new T.PointsMaterial({size:1.7,sizeAttenuation:false,vertexColors:true,transparent:true,opacity:.78}))
}

export function createGlobe(sites){
 const renderer=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:false})
 renderer.setClearColor(0,0)
 const scene=new T.Scene()
 const camera=new T.PerspectiveCamera(38,16/9,0.1,60)

 // Balanced sunlight + cool space ambient fill
 const sun=new T.DirectionalLight(0xfff6e8,1.55)
 sun.position.set(4.5,2.4,4.8)
 const rimLight=new T.DirectionalLight(0x5fa4e6,0.45)
 rimLight.position.set(-4,-2,-3)
 const amb=new T.HemisphereLight(0xaad0f5,0x102238,0.82)
 scene.add(sun,rimLight,amb)

 const stars=buildStarfield()
 scene.add(stars)

 const rig=new T.Group()
 scene.add(rig)

 const tex=buildEarthTextures()
 const earthMat=new T.MeshPhongMaterial({
  map:tex.map,
  specularMap:tex.specularMap,
  specular:new T.Color(0x6da6d8),
  shininess:22,
  bumpMap:tex.bumpMap,
  bumpScale:0.014
 })
 const earth=new T.Mesh(new T.SphereGeometry(1,72,56),earthMat)
 rig.add(earth)

 const clouds=new T.Mesh(
  new T.SphereGeometry(1.012,64,48),
  new T.MeshLambertMaterial({map:tex.clouds,transparent:true,opacity:0.48,depthWrite:false})
 )
 rig.add(clouds)
 rig.add(buildGraticule())
 scene.add(buildAtmosphere())

 const arcGroup=new T.Group()
 rig.add(arcGroup)

 // Precompute local surface unit vectors for all 147 landmarks
 const siteVecs=sites.map(s=>latLonToVec3(s.lat,s.lon,1.006))

 // Compute rotation angles so a given (lat, lon) faces +Z camera directly
 function targetAngles(lat,lon){
  const v=latLonToVec3(lat,lon,1)
  const rotY=Math.atan2(-v.x,v.z)
  const horiz=Math.hypot(v.x,v.z)
  const rotX=Math.max(-1.22,Math.min(1.22,Math.atan2(v.y,horiz)))
  return [rotX,rotY]
 }

 // Default facing China / East Asia (Shanghai & Eurasia)
 let [rotX,rotY]=targetAngles(28,112)
 let targetX=null,targetY=null
 let velX=0,velY=0
 let dist=3.08,targetDist=3.08
 let lastArcKey=''

 function syncArcs(ids){
  const key=ids.join(',')
  if(key===lastArcKey)return
  lastArcKey=key
  while(arcGroup.children.length){
   const ch=arcGroup.children.pop()
   ch.geometry?.dispose();ch.material?.dispose()
  }
  for(let i=1;i<ids.length;i++){
   const a=siteVecs[ids[i-1]].clone().normalize()
   const b=siteVecs[ids[i]].clone().normalize()
   const dot=Math.max(-1,Math.min(1,a.dot(b)))
   const omega=Math.acos(dot)
   const lift=Math.min(0.28,0.055+omega*0.11)
   const steps=40,pts=[]
   for(let k=0;k<=steps;k++){
    const t=k/steps
    let p
    if(omega<1e-4){p=a.clone()}
    else{
     const so=Math.sin(omega)
     p=a.clone().multiplyScalar(Math.sin((1-t)*omega)/so).add(b.clone().multiplyScalar(Math.sin(t*omega)/so))
    }
    p.normalize().multiplyScalar(1.008+Math.sin(t*pi)*lift)
    pts.push(p)
   }
   const geo=new T.BufferGeometry().setFromPoints(pts)
   const mat=new T.LineBasicMaterial({color:0xffd36e,transparent:true,opacity:.92})
   arcGroup.add(new T.Line(geo,mat))
  }
 }

 const tmpWorld=new T.Vector3(),tmpProj=new T.Vector3()

 return {
  dom:renderer.domElement,
  rotate(dx,dy){
   targetX=targetY=null
   const sens=0.0046*(dist/2.8)
   rotY+=dx*sens
   rotX=Math.max(-1.26,Math.min(1.26,rotX+dy*sens))
   velY=dx*sens*0.42
   velX=dy*sens*0.42
  },
  zoomBy(factor){
   targetDist=Math.max(1.52,Math.min(3.65,targetDist*factor))
  },
  reset(){
   const [tx,ty]=targetAngles(28,112)
   targetX=tx;targetY=ty;targetDist=3.08;velX=velY=0
  },
  focus(lat,lon){
   const [tx,ty]=targetAngles(lat,lon)
   targetX=tx
   // Shortest angular path for rotY
   let diff=((ty-rotY+pi)%TAU+TAU)%TAU-pi
   targetY=rotY+diff
   velX=velY=0
  },
  step(dt,idle){
   clouds.rotation.y+=dt*0.011
   stars.rotation.y+=dt*0.0025
   dist+=(targetDist-dist)*Math.min(1,dt*10)
   if(targetX!==null){
    const k=Math.min(1,dt*6.5)
    rotX+=(targetX-rotX)*k
    rotY+=(targetY-rotY)*k
    if(Math.abs(targetX-rotX)<1e-3&&Math.abs(targetY-rotY)<1e-3){targetX=targetY=null}
   }else if(idle){
    rotY+=velY+dt*0.042
    rotX=Math.max(-1.26,Math.min(1.26,rotX+velX))
    velX*=Math.pow(0.08,dt);velY*=Math.pow(0.08,dt)
   }else{
    velX*=Math.pow(0.05,dt);velY*=Math.pow(0.05,dt)
   }
  },
  render(w,h,dpr,ids){
   const pw=Math.max(2,Math.round(w*dpr)),ph=Math.max(2,Math.round(h*dpr))
   if(renderer.domElement.width!==pw||renderer.domElement.height!==ph){
    renderer.setSize(pw,ph,false)
   }
   camera.aspect=w/h
   camera.position.set(0,0,dist)
   camera.lookAt(0,0,0)
   camera.updateProjectionMatrix()
   rig.rotation.set(rotX,rotY,0,'XYZ')
   rig.updateMatrixWorld(true)
   syncArcs(ids)
   renderer.render(scene,camera)

   // Project all 147 landmarks to 2D canvas coordinates + front-hemisphere visibility
   const camPos=camera.position
   const out=new Array(sites.length)
   for(let i=0;i<sites.length;i++){
    tmpWorld.copy(siteVecs[i]).applyMatrix4(rig.matrixWorld)
    // Surface normal in world space is tmpWorld normalized (globe centered at origin)
    const nx=tmpWorld.x,ny=tmpWorld.y,nz=tmpWorld.z
    const vx=camPos.x-nx,vy=camPos.y-ny,vz=camPos.z-nz
    const vLen=Math.hypot(vx,vy,vz)
    const facing=(nx*vx+ny*vy+nz*vz)/(1.006*vLen)
    if(facing<0.07){
     out[i]=[NaN,NaN,facing]
     continue
    }
    tmpProj.copy(tmpWorld).project(camera)
    out[i]=[(tmpProj.x*.5+.5)*w,(-.5*tmpProj.y+.5)*h,facing]
   }
   return out
  }
 }
}
