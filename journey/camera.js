import * as T from 'three'
import {$,bytes,blob,hand,photoPoints,render,resize,faces,cubeColors,pi,axes,vec,projected} from './core.js'
import rules from './data/rules.json'
const quad=[[1,2,0,6],[6,0,4,5],[0,2,3,4]],single=[[0,1,2,3]]
const lerp=(a,b,u)=>a.map((v,i)=>v+(b[i]-v)*u),distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])
const six=[0,1,2,3,4,5],labels=['上','右','前','下','左','后'],hex=n=>'#'+n.toString(16).padStart(6,'0')
const el=(n,t)=>$(n).textContent=t,on=(n,fn)=>$(n).onclick=fn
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
 sessions[mode]??=ort.InferenceSession.create(bytes(mode),{executionProviders:['wasm']})
 return [ort,await sessions[mode]]
}
const input=canvas(320,320).getContext('2d',{willReadFrequently:true})
async function detect(im,scan){
 const [ort,model]=await session(scan?'pose':'triface')
 let s=320/Math.max(im.width,im.height),w=Math.round(im.width*s),h=Math.round(im.height*s),l=(320-w)>>1,t=(320-h)>>1
 input.fillStyle='#727272';input.fillRect(0,0,320,320);input.drawImage(im,l,t,w,h)
 let p=input.getImageData(0,0,320,320).data,N=320*320,arr=new Float32Array(3*N)
 for(let i=0;i<N;i++){arr[i]=p[i*4]/255;arr[i+N]=p[i*4+1]/255;arr[i+2*N]=p[i*4+2]/255}
 const out=await model.run({rgb:new ort.Tensor('float32',arr,[1,3,320,320])})
 let {data,dims}=out[model.outputNames[0]],n=dims[2],best=0
 for(let i=1;i<n;i++)if(data[4*n+i]>data[4*n+best])best=i
 let a=i=>data[best+n*i],q=a(4)
 let points=Array.from({length:scan?4:7},(_,i)=>[(a(i*3+5)-l)/s,(a(i*3+6)-t)/s])
 if(q<.3||points.some(([x,y])=>x<0||x>im.width||y<0||y>im.height))return null
 for(let side of scan?single:quad){
  let ps=side.map(i=>points[i])
  for(let i=0;i<4;i++){
   let [x,y]=ps[i],[u,v]=ps[(i+1)%4],[m,k]=ps[(i+2)%4]
   if((u-x)*(k-y)-(v-y)*(m-x)<.0007*im.width*im.height)return null
  }
 }
 if(!scan&&Math.max(...projected(points).map((p,i)=>distance(p,points[i])))>distance(points[1],points[4])*.16)return null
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
export function setupCamera({worker,openLab}){
 let c=$('field'),g=c.getContext('2d'),video=document.createElement('video'),stream,live=false,active=false,scan=false,img=hand,points=photoPoints,edit=false,spin=0,epoch=0,task,source='实拍示例 · 手工标定',drag=-1,conf=0,box
 let fi=0,ink=0,cells=[],captured=[],sw=[],solution=null,position=0,revision=0
 let info=t=>el('notice',t)
 const isDemo=()=>img===hand
 function seed(){
  let x=img.width/2,y=img.height/2,k=Math.min(img.height,img.width)
  return scan?[[x-.26*k,y-.26*k],[x+.26*k,y-.26*k],[x+.26*k,y+.26*k],[x-.26*k,y+.26*k]]:photoPoints.map(([u,v])=>[x+(u-640)*k/880,y+(v-1110)*k/880])
 }
 function stop(){epoch++;live=false;clearTimeout(task);stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;$('freeze').disabled=true}
 function draw(){
  if(!active||!img||!c.clientWidth)return
  let scale=Math.min(devicePixelRatio,1.6,1440/c.clientWidth,1200/c.clientHeight),w=Math.round(c.clientWidth*scale),h=Math.round(c.clientHeight*scale)
  if(w!==c.width||h!==c.height){c.width=w;c.height=h}
  let s=isDemo()?Math.min(w/780,h/800):Math.min(w/img.width,h/img.height)
  let x=(w-img.width*s)/2,y=(h-img.height*s)/2
  box={s,x,y};g.fillStyle='#102422';g.fillRect(0,0,w,h);g.drawImage(img,x,y,img.width*s,img.height*s)
  let p=points?.map(([a,b])=>[x+a*s,y+b*s])
  if(p&&!scan&&!edit){
   let turn=new T.Quaternion().setFromAxisAngle(vec(1,1,1).normalize(),2*pi*(spin%3)/3)
   if(spin>=3)turn.multiply(new T.Quaternion().setFromAxisAngle(vec(1,0,-1).normalize(),pi))
   resize(w,h);g.drawImage(render({kind:'custom',ar:p,turn,level:+$('lift').value/100}),0,0)
   if(isDemo()){
    g.save();g.translate(x,y);g.scale(s*img.width/1152,s*img.height/2048)
    g.beginPath();g.moveTo(325,1069);g.bezierCurveTo(324,974,375,970,380,1023);g.bezierCurveTo(406,1110,473,1138,510,1179);g.lineTo(481,1226);g.lineTo(328,1215);g.closePath()
    g.moveTo(735,1154);g.bezierCurveTo(761,1093,739,1052,767,1007);g.bezierCurveTo(774,960,784,928,817,933);g.bezierCurveTo(868,943,833,1050,866,1140);g.lineTo(825,1192);g.closePath()
    g.clip();g.drawImage(hand,0,0,1152,2048);g.restore()
   }
  }
  if(p&&(scan||edit)){
   g.strokeStyle='#fff5b5';g.lineWidth=Math.max(1.5,scale*1.8);g.shadowColor='#172e29';g.shadowBlur=3
   for(let f of scan?single:quad){
    let v=f.map(i=>p[i])
    const line=(a,b)=>{g.beginPath();g.moveTo(...a);g.lineTo(...b);g.stroke()}
    for(let a of [0,1/3,2/3,1]){
     line(lerp(v[0],v[3],a),lerp(v[1],v[2],a));line(lerp(v[0],v[1],a),lerp(v[3],v[2],a))
    }
   }
   if(!live)p.forEach(([a,b],i)=>{
    g.beginPath();g.arc(a,b,scale*10,0,2*pi);g.fillStyle='#f3d394';g.fill()
    g.shadowBlur=0;g.fillStyle='#183c33';g.font='bold '+Math.round(12*scale)+'px Arial';g.textAlign='center';g.fillText(i+1,a,b+scale*4)
   })
   g.shadowBlur=0
  }
  el('readout',source+(conf?' · '+Math.round(conf*100)+'%':'')+(p?' · '+p.length+' 个角点':' · 等待识别'))
  el('adjust',edit?'完成调校':'调校角点')
  $('capture').disabled=!p||isDemo()
 }
 function demo(){
  stop();scan=false;spin=0;edit=false;img=hand;points=photoPoints.map(p=>p.slice());source='实拍示例 · 手工标定';conf=0;layout()
  info('地图选定的六站已装入。点换一面查看其他地点，或上传手持魔方的照片。')
  draw()
 }
 function layout(){
  $('arrow').hidden=!scan||!solution||position===solution.length
  $('arMode').classList.toggle('active',!scan);$('scanMode').classList.toggle('active',scan)
  $('arPanel').hidden=scan;$('solvePanel').hidden=!scan
  el('camTitle',scan?'从六面读回颜色':'把旅程放回手中')
  el('camInfo',scan?'先指定上面和前面。按提示将每面正对镜头，定格后可拖动四角。采齐六面后，可先选色再点格子纠正。':'让顶面和左右两面同时入镜，三面交点朝向镜头。识别后可定格并拖动七个角点。')
  if(scan)grid()
 }
 const snapshot=()=>{
  let s=Math.min(1,1280/Math.max(video.videoWidth,video.videoHeight))
  let a=canvas(Math.round(video.videoWidth*s),Math.round(video.videoHeight*s));a.getContext('2d',{willReadFrequently:true}).drawImage(video,0,0,a.width,a.height);return a
 }
 async function infer(){
  let id=epoch
  if(live)img=snapshot()
  const target=img
  try{
   let found=await detect(target,scan)
   if(epoch!==id||!active)return
   if(found){
    let prev=points;points=found.points
    if(live&&prev&&prev.length===points.length&&distance(points[0],prev[0])<.04*img.width)points=points.map((p,i)=>lerp(prev[i],p,.58))
    conf=found.q;source=live?'本机镜头 · 自动定位':'照片 · 自动定位'
    info(scan?'确认上边方向后采集。四角有偏差时，可先定格调校。':'已定位。让魔方留在画面中央，缓慢移动。')
   }else{
    points=live?null:seed();edit=!live;conf=0;source=live?'镜头':'照片 · 手动调校'
    info(live?'没有稳定识别。请调节角度或光线，也可定格手动标点。':'未自动识别，请拖动标记对准魔方。'+(scan?'从左上角顺时针排列。':'1 对准三面交点，2 对准最上端顶点，沿外轮廓顺时针放置其余点。'))
   }
   draw();if(live)task=setTimeout(infer,40)
  }catch(e){
   if(epoch!==id)return
   console.error('Inference',e.message.slice(0,160));stop();conf=0;points=seed();edit=true;source='手动调校';draw();info('角点模型无法启动，已保留本地画面，可拖动角点调校。')
  }
 }
 function freeze(){
  if(!live)return
  stop();source='已定格';if(!points){points=seed();edit=true}draw()
 }
 async function start(){
  stop();let id=epoch
  info('请允许浏览器使用摄像头。')
  try{
   let s=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:1280}},audio:false})
   if(epoch!==id){s.getTracks().forEach(t=>t.stop());return}
   stream=s;video.muted=true;video.playsInline=true;video.srcObject=s;await video.play()
   if(id!==epoch)return
   live=true;points=null;edit=false;conf=0;$('freeze').disabled=false;source='正在载入角点模型';img=snapshot();draw();info('本机推理中…');infer()
  }catch(e){if(epoch===id){stop();info('摄像头不可用。请检查浏览器权限，或用「打开照片」在本机调校。')}}
 }
 on('demo',demo);on('live',start);on('freeze',freeze)
 on('cycle',()=>{spin=(spin+1)%6;draw()})
 $('lift').oninput=draw
 on('adjust',()=>{let was=edit;freeze();edit=!was;if(!points)points=seed();info(edit?'1 对准三面交点，2 从最上端开始，沿外轮廓顺时针拖动。':'调校已应用。');draw()})
 $('upload').onchange=async e=>{
  let file=e.target.files[0];if(!file)return
  e.target.value='';stop();let id=epoch
  try{
   let im=await createImageBitmap(file)
   if(id!==epoch){im.close();return}
   let k=Math.min(1,1920/Math.max(im.width,im.height))
   img=canvas(Math.round(im.width*k),Math.round(im.height*k));img.getContext('2d',{willReadFrequently:true}).drawImage(im,0,0,img.width,img.height);im.close()
   source='载入角点模型';points=null;edit=false;conf=0;draw();info('正在本机定位…');infer()
  }catch{info('无法解码这张图片，请试用 JPEG 或 PNG。')}
 }
 const toggle=mode=>{
  if(scan===mode)return
  scan=mode;edit=false;layout();points=null;conf=0
  if(isDemo()&&!live){
   if(!scan)return demo()
   info('开启镜头或载入正面照片。也可以用样例试走一遍。');source='等待正面照片';draw();return
  }
  epoch++;clearTimeout(task);infer()
 }
 on('scanMode',()=>toggle(true));on('arMode',()=>toggle(false))
 function xy(e){let r=c.getBoundingClientRect();return [(e.clientX-r.x)*c.width/r.width,(e.clientY-r.y)*c.height/r.height].map((v,i)=>(v-(i?box.y:box.x))/box.s)}
 c.onpointerdown=e=>{
  if(!points||live||!(scan||edit))return
  let q=xy(e),d=points.map(p=>distance(p,q));if(Math.min(...d)*box.s>45*c.width/c.clientWidth)return
  drag=d.indexOf(Math.min(...d));c.setPointerCapture(e.pointerId)
 }
 c.onlostpointercapture=()=>drag=-1
 c.onpointermove=e=>{
  if(drag<0||!points)return
  points[drag]=xy(e).map((v,i)=>Math.max(0,Math.min(v,i?img.height:img.width)));conf=0;source='手动调校';draw()
 }
 on('shot',()=>{let a=document.createElement('a');a.href=c.toDataURL('image/png');a.download='方寸世界-掌中实景.png';a.click()})
 function invalidate(){revision++;solution=null;$('arrow').hidden=true;$('guide').hidden=true;$('solveScan').disabled=false}
 function reset(){
  invalidate();fi=0;ink=0;cells=Array.from({length:54},(_,i)=>i%9===4?i/9|0:null);captured=Array(6).fill(null);sw=cubeColors.map(hex);grid()
 }
 function add(parent,label,fn,style){
  let b=document.createElement('button');b.textContent=label;b.onclick=fn;if(style)b.style.background=style;$(parent).append(b);return b
 }
 function grid(){
  for(let id of ['facescan','swatches','grid9'])$(id).replaceChildren()
  for(let i of six){
   let b=add('facescan',faces[i],()=>{fi=i;grid()});b.classList.toggle('active',fi===i)
   if(captured[i])b.style.borderBottom='4px solid #a68a42'
   let d=add('swatches',faces[i],()=>{ink=i;grid()},sw[i]);d.classList.toggle('selected',ink===i)
  }
  el('tip',labels[fi]+'面 '+faces[fi]+' 朝镜头 · '+(fi===0?'后面 B':fi===3?'前面 F':'上面 U')+' 在画面上方')
  for(let j=0;j<9;j++){
   let k=fi*9+j,v=cells[k],b=add('grid9',v==null?'·':faces[v],()=>{if(j!==4){invalidate();cells[k]=ink;grid()}},sw[v]||'#e9e4d9')
   b.style.color=v===null?'#364742':'white';b.style.textShadow='0 1px 4px #222'
  }
 }
 function classify(){
  const feature=rgb=>{let avg=rgb.reduce((a,b)=>a+b,0)+1;return [...rgb.map(v=>v/avg),avg/2400]}
  const centers=captured.map(v=>v&&feature(v[4]))
  captured.forEach((face,i)=>face?.forEach((rgb,j)=>{
   if(j===4)return
   let f=feature(rgb),d=centers.map(c=>c?Math.hypot(...c.map((x,a)=>f[a]-x)):Infinity)
   cells[i*9+j]=d.indexOf(Math.min(...d))
  }))
 }
 on('capture',()=>{
  if(!points||isDemo())return
  try{
   invalidate();captured[fi]=sample(img,points);sw[fi]='rgb('+captured[fi][4].join(',')+')'
   classify();let a=captured.filter(Boolean).length
   info('已采集 '+a+' / 6 面。'+(a<6?'色块会随新中心更新。':'请核对六面方向和颜色，然后求解。'))
   if(a<6)fi=captured.findIndex(v=>!v)
   grid()
  }catch(e){info(e.message)}
 })
 on('rotate',()=>{invalidate();let a=cells.slice(fi*9,fi*9+9),r=[6,3,0,7,4,1,8,5,2];cells.splice(fi*9,9,...r.map(i=>a[i]));if(captured[fi])captured[fi]=r.map(i=>captured[fi][i]);grid()})
 on('resetScan',()=>{reset();info('已清空六面。')})
 on('sample',()=>{
  reset();cells=Array.from({length:54},(_,i)=>i/9|0)
  for(let m of "R U F2 D B' R2 U' L".split(' ')){let b=[];rules.m[m][0].forEach((j,i)=>b[j]=cells[i]);cells=b}
  grid();info('已装入数字样例。可切换六面查看颜色，再点求解。')
 })
 function prompt(){
  $('arrow').hidden=position===solution.length
  if(position<solution.length){
   let m=solution[position],d=m.endsWith("'")?-1:1,h=m.endsWith('2'),a=$('arrow').getContext('2d')
   a.clearRect(0,0,500,160);a.save();a.translate(94,80)
   let state=cells.slice()
   for(let j=0;j<position;j++){let b=[];rules.m[solution[j]][0].forEach((to,i)=>b[to]=state[i]);state=b}
   for(let j=0;j<9;j++){a.fillStyle=sw[state[faces.indexOf(m[0])*9+j]];a.fillRect(j%3*27-40,(j/3|0)*27-40,25,25)}
   a.scale(d,1);a.strokeStyle='#a44931';a.lineWidth=5;a.lineCap='round';a.beginPath();a.arc(0,0,65,h?-pi:-pi*.55,0);a.lineTo(56,-13);a.moveTo(65,0);a.lineTo(73,-13);a.stroke();a.restore()
   a.fillStyle='#193b34';a.font='bold 52px serif';a.fillText(m,206,76);a.font='24px sans-serif';a.fillText('正对'+labels[faces.indexOf(m[0])]+'面 · '+(h?'180°':d===1?'顺时针':'逆时针'),206,120)
  }
  if(position===solution.length){info('六面已走完。可返回拼图台查看复原状态。');return}
  let m=solution[position],dir=m.endsWith('2')?'转 180°':m.endsWith("'")?'逆时针 90°':'顺时针 90°'
  info('第 '+(position+1)+' / '+solution.length+' 步 · '+m+'。正对'+labels[faces.indexOf(m[0])]+'面，'+dir+'。其余面保持原朝向。')
 }
 on('solveScan',async()=>{
  if(six.some(i=>cells.filter(v=>v===i).length!==9)){info('每种颜色都应有九格。当前 U R F D L B 各有 '+six.map(i=>cells.filter(v=>v===i).length).join(' / ')+' 格。');return}
  let id=++revision;info('正在校验棱角并生成还原步骤…');$('solveScan').disabled=true
  try{
   let {moves}=await worker({colors:cells.map(v=>faces[v]).join('')})
   if(id!==revision)return
   solution=moves;position=0;$('guide').hidden=!moves.length
   if(!moves.length){$('arrow').hidden=true;info('六面已经同色。')}else prompt()
  }catch(e){if(id===revision)info(e.message)}finally{if(id===revision)$('solveScan').disabled=false}
 })
 on('guidePrev',()=>{position=Math.max(0,position-1);prompt()})
 on('guideNext',()=>{position=Math.min(solution.length,position+1);prompt()})
 on('guideLab',()=>openLab(solution.slice(),sw.slice(),position))
 reset();new ResizeObserver(draw).observe(c);window.addEventListener('pagehide',stop)
 return {enter(){active=true;demo()},leave(){active=false;stop()}}
}
