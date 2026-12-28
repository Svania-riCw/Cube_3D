// This adapter is bundled at the end of the existing web/app.js module.
import poseExample from '../journey/cv/pose.json'
const $=id=>document.getElementById(id),faces='URFDLB',cubeColors=FACE_ORDER.map(f=>parseInt(FACE_META[f].css.slice(1),16))
const {bytes,blob,engine}=parent.cubeBridge
const lerp=(a,b,u)=>a.map((v,i)=>v+(b[i]-v)*u),distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])
const six=[0,1,2,3,4,5],labels=['上','右','前','下','左','后'],hex=n=>'#'+n.toString(16).padStart(6,'0')
const on=(n,fn)=>$(n).onclick=fn
const canvas=(w,h)=>{let c=document.createElement('canvas');c.width=w;c.height=h;return c}
let runtime,sessions={}
async function session(mode){
 if(!runtime)runtime=(async()=>{
  let ort=await import(blob(bytes('ort'),'text/javascript'))
  ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false
  ort.env.wasm.wasmPaths={mjs:blob(bytes('ortMod'),'text/javascript'),wasm:blob(bytes('ortWasm'),'application/wasm')}
  return ort
 })()
 let ort=await runtime
 sessions[mode]??=ort.InferenceSession.create(new Uint8Array(bytes(mode)),{executionProviders:['wasm']})
 return [ort,await sessions[mode]]
}
const input=canvas(320,320).getContext('2d',{willReadFrequently:true})
async function detect(im){
 const [ort,model]=await session('pose')
 let s=320/Math.max(im.width,im.height),w=Math.round(im.width*s),h=Math.round(im.height*s),l=(320-w)>>1,t=(320-h)>>1
 input.fillStyle='#727272';input.fillRect(0,0,320,320);input.drawImage(im,l,t,w,h)
 let p=input.getImageData(0,0,320,320).data,N=320*320,arr=new Float32Array(3*N)
 for(let i=0;i<N;i++){arr[i]=p[i*4]/255;arr[i+N]=p[i*4+1]/255;arr[i+2*N]=p[i*4+2]/255}
 const out=await model.run({rgb:new ort.Tensor('float32',arr,[1,3,320,320])})
 let {data,dims}=out[model.outputNames[0]],n=dims[2],best=0
 for(let i=1;i<n;i++)if(data[4*n+i]>data[4*n+best])best=i
 let a=i=>data[best+n*i],q=a(4)
 let points=Array.from({length:4},(_,i)=>[(a(i*3+5)-l)/s,(a(i*3+6)-t)/s])
 if(q<.3||points.some(([x,y])=>x<0||x>im.width||y<0||y>im.height))return null
 for(let side of [[0,1,2,3]]){
  let ps=side.map(i=>points[i])
  for(let i=0;i<4;i++){
   let [x,y]=ps[i],[u,v]=ps[(i+1)%4],[m,k]=ps[(i+2)%4]
   if((u-x)*(k-y)-(v-y)*(m-x)<.0007*im.width*im.height)return null
  }
 }
 return {q,points}
}
// Project a square to a perspective quadrilateral for nine local colour samples.
function warp(p,u,v){
 let [[x,y],[a,b],[c,d],[e,f]]=p
 let dx=x-a+c-e,dy=y-b+d-f,k=(a-c)*(f-d)-(e-c)*(b-d)
 if(Math.abs(k)<1)throw Error('四角过于接近，请重新框选。')
 let g=(dx*(f-d)-(e-c)*dy)/k,h=((a-c)*dy-dx*(b-d))/k,z=1+u*g+v*h
 return [(x+(a-x+a*g)*u+(e-x+e*h)*v)/z,(y+(b-y+b*g)*u+(f-y+f*h)*v)/z]
}
function sample(im,p){
 let a=im.getContext('2d',{willReadFrequently:true}).getImageData(0,0,im.width,im.height).data
 return Array.from({length:9},(_,i)=>{
  let channels=[[],[],[]]
  for(let x=-3;x<=3;x++)for(let y=-3;y<=3;y++){
   let [u,v]=warp(p,(i%3+.5+x*.046)/3,((i/3|0)+.5+y*.046)/3)
   let j=4*(Math.max(0,Math.min(im.width-1,Math.round(u)))+im.width*Math.max(0,Math.min(im.height-1,Math.round(v))))
   channels.forEach((c,k)=>c.push(a[j+k]))
  }
  return channels.map(c=>c.sort((a,b)=>a-b)[24])
 })
}
let streaming=false,source,pts=null,enc=0,track,wait,drag=-1,paused=false,
 selected=0,taken=Array(6).fill(null),localActive=false,lastQuad,hostActive=false
const $field=$('sourceCanvas'),pen=$field.getContext('2d'),video=document.createElement('video')
const mini=$('localHint'),feed=$('onlineCam'),local=$('localCam')
const anchor=document.createComment('camera')
local.before(anchor)
function wide(yes){
 if(yes)document.body.append(local)
 else anchor.after(local)
 document.body.classList.toggle('wide',yes)
 $('wideCam').textContent=yes?'返回工作台':'全屏'
 window.dispatchEvent(new Event('resize'))
}
on('wideCam',()=>wide(!document.body.classList.contains('wide')))
addEventListener('keydown',e=>{if(e.key==='Escape'&&localActive)wide(false)})
function finishStream(){
 enc++;clearTimeout(wait);streaming=false;track?.getTracks().forEach(t=>t.stop());track=null;video.srcObject=null
 $('freezeLocal').disabled=true
}
function faceButtons(){
 $('localFaces').replaceChildren()
 FACE_ORDER.forEach((name,i)=>{
  let b=document.createElement('button');b.className='faceKey'+(i===selected?' checked':'');b.textContent=name;b.title=FACE_META[name].faceLabel
  if(taken[i])b.style.background=FACE_META[name].css
  b.onclick=()=>{selected=i;faceButtons()};$('localFaces').append(b)
 })
 $('orient').textContent=FACE_META[faces[selected]].faceLabel+' 朝镜头，'+(selected===0?'B':selected===3?'F':'U')+' 在上方'
}
const blit=(img,w,h)=>{let can=canvas(w,h);can.getContext('2d',{willReadFrequently:true}).drawImage(img,0,0,w,h);return can}
function preview(){
 if(!source)return
 const w=source.width,h=source.height,k=Math.min(920/w,680/h)
 $field.width=Math.round(w*k);$field.height=Math.round(h*k)
 pen.scale($field.width/w,$field.height/h);pen.drawImage(source,0,0);$('collect').disabled=!pts
 if(!pts)return
 let size=Math.min(w,h),r=size*.025
 pen.strokeStyle='#fff5bc';pen.lineWidth=size*.004;pen.shadowColor='#062834';pen.shadowBlur=2.8
 pen.beginPath()
 for(let j of [0,1/3,2/3,1]){pen.moveTo(...lerp(pts[0],pts[3],j));pen.lineTo(...lerp(pts[1],pts[2],j));pen.moveTo(...lerp(pts[0],pts[1],j));pen.lineTo(...lerp(pts[3],pts[2],j))}
 pen.stroke();pen.shadowBlur=0
 if(!streaming)pts.forEach(([x,y],j)=>{pen.beginPath();pen.arc(x,y,r,0,Math.PI*2);pen.fillStyle='#f4c98a';pen.fill();pen.fillStyle='#0a2733';pen.font='bold '+r+'px sans-serif';pen.textAlign='center';pen.fillText(j+1,x,y+r*.36)})
 try{
  lastQuad=sample(source,pts)
  lastQuad.forEach((p,j)=>$('previewLocal').children[j].style.background='rgb('+p.join(',')+')')
 }catch{lastQuad=null;$('collect').disabled=true}
}
function defaults(){
 let x=source.width/2,y=source.height/2,s=Math.min(x,y)*.52
 return [[x-s,y-s],[x+s,y-s],[x+s,y+s],[x-s,y+s]]
}
async function example(){
 finishStream();const id=enc,img=new Image(),u=blob(bytes('sample'),'image/jpeg')
 img.src=u;await img.decode();URL.revokeObjectURL(u);if(id!==enc)return
 source=canvas(1040,850);source.getContext('2d',{willReadFrequently:true}).drawImage(img,240,710,1040,850,0,0,1040,850)
 pts=poseExample.pts.map(([x,y])=>[x-240,y-710]);preview()
 mini.textContent='单面实拍示例 · 已微调四角 · Cemrecan Yurtman'
}
function snapshot(){
 let k=Math.min(1,1280/Math.max(video.videoWidth,video.videoHeight))
 return blit(video,Math.round(video.videoWidth*k),Math.round(video.videoHeight*k))
}
async function infer(){
 let id=enc
 if(streaming)source=snapshot()
 try{
  const res=await detect(source)
  if(id!==enc)return
  if(res){pts=res.points;mini.textContent='四角置信度 '+Math.round(res.q*100)+'% · '+(streaming?'保持稳定后录入':'可拖动四角微调')}
  else{pts=streaming?null:defaults();mini.textContent=streaming?'未定位，试着正对一面或先定格':'请从左上角顺时针调校四角'}
  preview();if(streaming)wait=setTimeout(infer,60)
 }catch(e){console.error("Local pose inference",e.message);if(id===enc){finishStream();pts=defaults();preview();mini.textContent='已切换到手动定位，请拖动四角。'}}
}
on('startLocal',async()=>{
 wide(true)
 finishStream();const id=enc
 try{
  let t=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:1280}},audio:false})
  if(enc!==id){t.getTracks().forEach(a=>a.stop());return}
  track=t;video.playsInline=video.muted=true;video.srcObject=t;await video.play();if(id!==enc)return
  streaming=true;source=snapshot();pts=null;preview();$('freezeLocal').disabled=false;mini.textContent='正在载入本地角点模型…';infer()
 }catch(e){if(id===enc){finishStream();mini.textContent='摄像头不可用，请检查权限或载入照片。'}}
})
on('freezeLocal',()=>{finishStream();pts??=defaults();preview();mini.textContent='已定格 · 拖动四角校准，再录入'})
$('imageLocal').onchange=async e=>{
 let file=e.target.files[0];e.target.value='';if(!file)return
 finishStream();let id=enc
 try{
  let img=await createImageBitmap(file)
  if(id!==enc){img.close();return}
  let k=Math.min(1,1600/Math.max(img.width,img.height));source=blit(img,Math.round(img.width*k),Math.round(img.height*k));img.close()
  pts=null;preview();mini.textContent='正在载入本地角点模型…';infer()
 }catch{mini.textContent='无法读取图片，请换用 JPG 或 PNG。'}
}
function pointer(e){let b=$field.getBoundingClientRect(),s=Math.min(b.width/source.width,b.height/source.height)
 return [(e.clientX-b.x-b.width/2)/s+source.width/2,(e.clientY-b.y-b.height/2)/s+source.height/2]}
$field.onpointerdown=e=>{
 if(streaming||!pts)return
 let q=pointer(e),dist=pts.map(p=>distance(q,p))
 if(Math.min(...dist)>Math.min(source.width,source.height)*.145)return
 drag=dist.indexOf(Math.min(...dist));$field.setPointerCapture(e.pointerId)
}
$field.onlostpointercapture=()=>drag=-1
$field.onpointermove=e=>{if(drag<0||!pts)return;pts[drag]=pointer(e).map((v,i)=>Math.max(0,Math.min(v,i?source.height:source.width)));preview()}
function classify(){
 const feature=rgb=>{let l=rgb.reduce((a,b)=>a+b,0)+1;return [...rgb.map(v=>v/l),l/2400]}
 const ref=taken.map(f=>f?feature(f[4]):null)
 let chars=[...createEmptyState()]
 taken.forEach((f,i)=>f?.forEach((rgb,j)=>{
  if(j===4)return
  let a=feature(rgb),dist=ref.map(r=>r?Math.hypot(...r.map((x,k)=>x-a[k])):Infinity)
  chars[i*9+j]=faces[dist.indexOf(Math.min(...dist))]
 }))
 setFullCubeState(chars.join(''),{markAllScanned:false});scannedFaces=new Set(FACE_ORDER.filter((_,i)=>taken[i]))
 render2DNet();renderColorCounts()
}
on('collect',()=>{
 if(!pts||!lastQuad)return
 taken[selected]=lastQuad;classify()
 let n=taken.filter(Boolean).length
 if(n<6)selected=taken.indexOf(null)
 else {finishStream();wide(false)}
 faceButtons();mini.textContent='已采集 '+n+' / 6 面 · '+(n===6?'请核色后带入复原':'六面采齐后按中心色重新分类')
})
on('spinLocal',()=>{
 let r=[6,3,0,7,4,1,8,5,2],p=selected*9,arr=[...cubeState]
 if(taken[selected])taken[selected]=r.map(i=>taken[selected][i])
 arr.splice(p,9,...r.map(i=>cubeState[p+i]));setFullCubeState(arr.join(''),{markAllScanned:false});faceButtons()
})
on('localExample',example)
function resetCapture(){taken=Array(6).fill(null);selected=0;faceButtons()}
el.btnResetEmpty.addEventListener('click',resetCapture)
const useLocal=async yes=>{
 wide(yes);localActive=yes;parent.cubeBridge.mode(yes);document.body.classList.toggle('browser',yes);local.hidden=!yes;feed.hidden=yes
 if(yes){if(hostActive)await pauseHost();if(!source)await example();faceButtons()}
 else{finishStream();if(!paused)wakeHost()}
}
const BLANK_GIF='data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7'
let poll
function wakeHost(){
 if(hostActive||!engine)return
 hostActive=true
 if(latestCamStatus&&!latestCamStatus.camera_running){
  fetch('/api/camera/start',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}).catch(()=>{})
 }
 pollStatus();poll=setInterval(pollStatus,300)
}
async function pauseHost(){
 hostActive=false;clearInterval(poll)
 // Force Chrome to abort the underlying MJPEG TCP stream immediately instead of leaking sockets
 el.videoFeed.src=BLANK_GIF;el.videoFeed.removeAttribute('src')
 el.warpedFeed.src=BLANK_GIF;el.warpedFeed.removeAttribute('src')
 if(engine&&latestCamStatus?.camera_running)await fetch('/api/camera/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}).catch(()=>{})
}
window.scanPause=()=>{paused=true;stopPlayback();finishStream();cube3d.setPaused(true);pauseHost()}
window.scanResume=()=>{paused=false;cube3d.setPaused(false);if(!localActive)wakeHost();window.dispatchEvent(new Event('resize'))}
window.scanQuick=s=>{
 wide(false);finishStream()
 stopPlayback();resetCapture()
 if(textureModeEnabled)el.btnTextureMode.click()
 setFullCubeState(s)
}
window.scanState=()=>cubeState
window.scanExport=async()=>{
 stopPlayback()
 if(cube3d.isAnimating)throw Error('请等当前转层完成。')
 if(cubeState.includes('?'))throw Error('请先采齐六面，或点击「打乱」载入数字样例。')
 if(!localActive&&engine){
  const captured=cubeState
  let res=await apiPost('/api/solve',{state:captured,method:solverMethod})
  if(cubeState!==captured)throw Error('采集状态已更新，请再按一次带入复原。')
  if(!res.ok)throw Error(res.error||'请检查颜色和朝向。')
  let state=res.aligned_state||cubeState
  if(state!==cubeState)setFullCubeState(state)
  return {state,moves:(res.steps||[]).map(x=>x.notation),method:solverMethod==='lbl'?'层先法':'两阶段求解'}
 }
 return {state:cubeState,moves:null,method:'两阶段求解'}
}
on('switchScan',()=>useLocal(!localActive))
$('switchScan').hidden=!engine
for(let i=0;i<9;i++)$('previewLocal').append(document.createElement('span'))
addEventListener('pagehide',window.scanPause)
document.addEventListener('visibilitychange',()=>{if(document.hidden)window.scanPause();else if(parent.cubeBridge.isScanning())window.scanResume()})
if(!engine)solverMethod='kociemba'
else toggleSolverMethod()
useLocal(!engine)
parent.cubeBridge.connected()
