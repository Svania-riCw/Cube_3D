import * as T from 'three'
import land from './land.json'
const $=id=>document.getElementById(id),pi=Math.PI
const colors=['#236054','#a4432b','#395875','#965c21','#704560','#285c6a']
const xy=(x,y)=>[x*Math.cos(y*pi/340)**.72,9-y*1.12]
export const secret=[..."别忘了抬头看"]
export function stamp(s,i){
 const c=document.createElement('canvas');c.width=c.height=768
 const g=c.getContext('2d'),col=colors[i],ivory='#fbf4dd'
 g.fillStyle=ivory;g.fillRect(0,0,768,768);g.strokeStyle=col;g.lineWidth=6
 g.strokeRect(22,22,724,724);g.lineWidth=2;g.strokeRect(33,33,702,702)
 g.fillStyle=col;g.fillRect(46,46,676,130);g.textAlign='center'
 g.fillStyle=ivory;g.font='bold 52px serif';g.fillText(s.n,384,128,627)
 g.save();g.translate(384,390);g.scale(1.82,1.82)
 g.strokeStyle=col+'77';g.lineWidth=.6
 for(let j=-90;j<100;j+=30){g.beginPath();g.ellipse(0,0,178,Math.abs(j)+8,0,0,2*pi);g.stroke()}
 g.beginPath()
 for(let ring of land){ring.forEach(([a,b],j)=>g[j?'lineTo':'moveTo'](...xy(a,b)));g.closePath()}
 g.fillStyle=col;g.fill()
 const [x,y]=xy(s.lon,s.lat);g.beginPath();g.arc(x,y,7,0,pi*2);g.fillStyle='#e17839';g.fill();g.strokeStyle=ivory;g.lineWidth=2;g.stroke()
 g.restore()
 // Keep the letter in the central cubie and clear of the geographic dot.
 const sy=Math.hypot(x*1.82,y*1.82+71)<91?443:319
 g.save();g.translate(384,sy)
 g.fillStyle=ivory;g.beginPath();g.arc(0,0,57,0,pi*2);g.fill()
 g.strokeStyle=col;g.lineWidth=3;g.beginPath();g.arc(0,0,50,0,pi*2);g.stroke()
 g.fillStyle=col;g.font='bold 55px serif';g.fillText(secret[i],0,19)
 g.restore()
 g.fillStyle=col;g.font='bold 29px monospace'
 g.fillText(Math.abs(s.lat).toFixed(3)+'° '+(s.lat<0?'S':'N')+'   /   '+Math.abs(s.lon).toFixed(3)+'° '+(s.lon<0?'W':'E'),384,614)
 g.fillRect(46,646,676,75);g.fillStyle=ivory;g.font='bold 29px sans-serif'
 g.fillText('0'+(i+1)+'    ·    '+s.c+'    /    POSTMARK',384,695,615)
 return c
}
const vec=(...a)=>new T.Vector3(...a),Q=()=>new T.Quaternion()
const axes=[vec(0,1,0),vec(1,0,0),vec(0,0,1),vec(0,-1,0),vec(-1,0,0),vec(0,0,-1)]
const rot=[[-1,0],[0,1],[0,0],[1,0],[-0,-1],[0,2]].map(([a,b])=>Q().setFromEuler(new T.Euler(a*pi/2,b*pi/2,0)))
const order=[3,2,1,4,5,0]
const identity=()=>Q().setFromEuler(new T.Euler(.44,-.69,0,'XYZ'))
const ease=x=>x*x*(3-2*x)
function mapped(image){
 let t=new T.Texture(image);t.colorSpace=T.SRGBColorSpace;t.needsUpdate=true;t.anisotropy=4
 return t
}
async function readSite(id){
 let b=Uint8Array.from(atob($('asset'+id).textContent),x=>x.charCodeAt(0))
 const end=20+new DataView(b.buffer).getUint32(12,true),o=JSON.parse(new TextDecoder().decode(b.subarray(20,end)))
 const attr=k=>{
  const a=o.accessors[k],bv=o.bufferViews[a.bufferView],A=a.componentType===5123?Uint16Array:Float32Array
  return new T.BufferAttribute(new A(b.buffer,end+8+bv.byteOffset,bv.byteLength/A.BYTES_PER_ELEMENT),{VEC3:3,VEC2:2,SCALAR:1}[a.type])
 }
 let mats=await Promise.all(o.images.map(async item=>{
  let v=o.bufferViews[item.bufferView],p=end+8+v.byteOffset
  let url=URL.createObjectURL(new Blob([b.subarray(p,p+v.byteLength)],{type:item.mimeType})),im=new Image()
  im.src=url;try{await im.decode()}finally{URL.revokeObjectURL(url)}
  let map=mapped(im);map.flipY=false;return new T.MeshLambertMaterial({map})
 }))
 return o.nodes[0].children.map(idx=>{
  let tile=new T.Group()
  for(let p of o.meshes[o.nodes[idx].mesh].primitives){
   let g=new T.BufferGeometry()
   for(let [a,name] of Object.entries({POSITION:'position',NORMAL:'normal',TEXCOORD_0:'uv'}))g.setAttribute(name,attr(p.attributes[a]))
   g.setIndex(attr(p.indices))
   tile.add(new T.Mesh(g,mats[p.material-1]))
  }
  return tile
 })
}
export async function makeViewer(sites,trial,example){
 let models=await Promise.all(sites.map(a=>a.id<6?readSite(a.id):null))
 let stage=$('stage'),note=$('stageNote'),renderer=new T.WebGLRenderer({alpha:true,antialias:true})
 renderer.setPixelRatio(Math.min(2,devicePixelRatio))
 const scene=new T.Scene(),root=new T.Group(),camera=new T.PerspectiveCamera(31,1,.1,90),key=new T.DirectionalLight(0xfff5ec,.76)
 key.position.set(3,7,6);scene.add(key,new T.HemisphereLight(0xffffff,0xfff7ec,2.42),root)
 const cubies=[],tiles=[],box=new T.BoxGeometry(.982,.982,.982),rim=new T.MeshLambertMaterial({color:0x162c2d})
 for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++){
  let group=new T.Mesh(box,rim);root.add(group);cubies.push({group,p:vec(x,y,z)})
 }
 sites.forEach((s,j)=>{
  let face=order[j],q=rot[face],ink=new T.MeshBasicMaterial({map:mapped(stamp(s,j))})
  for(let i=0;i<9;i++){
   let p=vec(i%3-1,1-Math.floor(i/3),1).applyQuaternion(q).round()
   let g=new T.PlaneGeometry(.978,.978),uv=g.attributes.uv
   for(let r=0;r<4;r++)uv.setXY(r,(uv.getX(r)+i%3)/3,(uv.getY(r)+2-Math.floor(i/3))/3)
   let group=new T.Group(),plane=new T.Mesh(g,ink),mesh=models[j]?.[i]
   group.quaternion.copy(q);group.position.copy(axes[face]).multiplyScalar(.495)
   group.add(plane);if(mesh)group.add(mesh)
   cubies.find(c=>p.equals(c.p)).group.add(group);tiles.push({mesh,plane})
  }
 })
 let reveal=null,spin=identity(),target=null,zoom=1,spread=0,split=false,real=models.some(Boolean),moves=[],step=-1,shuffled=false,start=0,raf=0,prev=0
 const tip=example?'原六景 · 已验证的盲拼记录':'自选行程 · 转层演示，沿用已验证的动作序列'
 function pose(next,t){
  for(let {group,p} of cubies){
   group.position.copy(p);group.quaternion.identity()
   function turn(m,fraction){
    let a=axes['URFDLB'.indexOf(m[0])]
    if(a.dot(group.position)<.99)return
    let q=Q().setFromAxisAngle(a,-pi/2*(m[1]==='2'?2:m[1]==="'"?-1:1)*fraction)
    group.position.applyQuaternion(q);group.quaternion.premultiply(q)
    if(fraction===1)group.position.round()
   }
   for(let m of moves)turn(m,1)
   if(next)turn(next,ease(t))
   group.position.multiplyScalar(1+spread)
  }
 }
 function appearance(){
  for(let {mesh,plane} of tiles){if(mesh)mesh.visible=real;plane.visible=!(mesh&&real)}
  $('material').textContent=real?'切到邮戳':'展开实景'
  $('material').disabled=!models.some(Boolean)||step>=0
  $('explode').textContent=split?'合拢':'拆分'
  $('play').textContent=step>=0?'复原中…':shuffled?'逐层复原':'打乱魔方'
  $('play').disabled=step>=0
  note.textContent=tip+'　·　拖动旋转，滚轮缩放'
 }
 function frame(now){
  raf=0
  let dt=Math.min(.1,(now-prev)/1000);prev=now
  let dist=(split?.265:0)-spread
  spread+=Math.sign(dist)*Math.min(Math.abs(dist),dt*.55)
  if(target){spin.slerp(target,1-Math.exp(-8*dt));if(spin.angleTo(target)<.002){spin.copy(target);target=null}}
  root.quaternion.copy(spin)
  if(reveal!==null&&now>=reveal){
   const t=ease(Math.min(1,(now-reveal)/950))
   if(!real){real=true;appearance()}
   note.textContent='六枚邮戳的回信　「'+secret.join('')+'。」'
   for(let {mesh} of tiles)if(mesh)mesh.scale.z=.001+.999*t
   if(t===1)reveal=null
  }
  let u=0
  if(step>=0){
   u=Math.min(1,(now-start)/820)
   note.textContent='第 '+(step+1)+' / '+trial.moves.length+' 步　'+trial.moves[step]
   if(u>=1){
    moves.push(trial.moves[step++]);u=0;start=now
    if(step===trial.moves.length){step=-1;shuffled=false;real=false;appearance();note.textContent='54 / 54　六面归位。按旅程顺序，读出六枚邮戳。'
     $('reply').hidden=false
     if(models.some(Boolean))reveal=now+1250}
   }
  }
  pose(trial.moves[step],u)
  if(!shuffled&&moves.length){
   if(cubies.some(c=>!c.group.position.clone().divideScalar(1+spread).round().equals(c.p)||c.group.quaternion.angleTo(Q())>1e-5))throw Error('Invalid replay')
   moves=[]
  }
  camera.position.z=(real?14.9:10.85)*(1+.59*spread)/Math.min(1,camera.aspect)/zoom
  renderer.render(scene,camera)
  if(target||Math.abs(dist)>.00001||step>=0||reveal!==null)wake()
 }
 function wake(){if(!raf)raf=requestAnimationFrame(frame)}
 function resize(){const w=stage.clientWidth,h=stage.clientHeight;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();wake()}
 const el=renderer.domElement
 let drag
 el.onpointerdown=e=>{el.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY];target=null}
 el.onpointerup=el.onpointercancel=()=>drag=null
 el.onpointermove=e=>{if(!drag)return;spin.premultiply(Q().setFromEuler(new T.Euler((e.clientY-drag[1])*.008,(e.clientX-drag[0])*.008,0)));drag=[e.clientX,e.clientY];wake()}
 el.onwheel=e=>{e.preventDefault();zoom=Math.max(.55,Math.min(2.2,zoom*Math.exp(-e.deltaY*.001)));wake()}
 return {start(){
  stage.replaceChildren(el);for(let b of $('actions').children)b.disabled=false
  function cancelReveal(){reveal=null;for(let {mesh} of tiles)if(mesh)mesh.scale.z=1}
  $('play').onclick=()=>{
   cancelReveal()
   $('reply').hidden=true
   real=false
   if(!shuffled){moves=trial.scramble.slice();shuffled=true;appearance();note.textContent='中心格各藏着一个字。按六站顺序，试着读出这句话。'}
   else{step=0;start=performance.now();appearance()}
   wake()
  }
  $('material').onclick=()=>{cancelReveal();real=!real;appearance();wake()}
  $('explode').onclick=()=>{split=!split;appearance();wake()}
  $('home').onclick=()=>{target=identity();zoom=1;wake()}
  appearance();resize()
 },resize,focus(i){target=rot[order[i]].clone().invert();zoom=real?1.23:1.17;wake()},
 dispose(){
  cancelAnimationFrame(raf)
  const seen=new Set()
  scene.traverse(o=>{for(let r of [o.geometry,o.material?.map,o.material])if(r&&!seen.has(r)){seen.add(r);r.dispose()}})
  renderer.dispose();renderer.forceContextLoss()
 }}
}
