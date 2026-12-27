import * as T from 'three'
import {world,names,en,edges} from './worlds.js'
const faces='URFDLB',pi=Math.PI,{sin,cos}=Math,vec=(...a)=>new T.Vector3(...a)
const renderer=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true})
renderer.setClearColor(0,0)
renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFShadowMap
const scene=new T.Scene(), light=new T.DirectionalLight(0xffebcf,2.42)
light.castShadow=true
light.shadow.mapSize.set(1536,1536)
Object.assign(light.shadow.camera,{left:-2.5,right:2.5,bottom:-2.5,top:2.5,near:.3,far:23})
light.shadow.normalBias=.006;light.shadow.bias=-.00018
const fill=new T.DirectionalLight(0xbadfff,.9)
fill.position.set(5,3,-6)
scene.add(light,fill,new T.HemisphereLight(0xfff9f0,0xcad4ed,1.63))
const citymat=new T.MeshLambertMaterial({vertexColors:true})
function mesh(g,m){let x=new T.Mesh(g,m);x.castShadow=true;x.receiveShadow=true;return x}
function tex(canvas){let t=new T.CanvasTexture(canvas);t.colorSpace=T.SRGBColorSpace;t.anisotropy=4;return t}
const maps=[], towns=[],stats=[]
function surface(i,size=.982){
 const g=new T.PlaneGeometry(size,size),uv=g.attributes.uv
 for(let j=0;j<4;j++)uv.setXY(j,((uv.getX(j)-.5)*size+.5+i%3)/3,((uv.getY(j)-.5)*size+2.5-Math.floor(i/3))/3)
 return g
}
const saved=await Promise.all(PLANS.map(async src=>{
 const im=new Image();im.src=src;await im.decode();return im
}))
function generate(){
 renderer.setSize(1152,1152);light.position.set(-4,-3,8)
 const cam=new T.OrthographicCamera(-1.5,1.5,1.5,-1.5,.1,10);cam.position.z=6
 for(let id=0;id<6;id++){
   const {canvas,kit}=world(id),group=new T.Group()
   const floor=new T.MeshLambertMaterial({map:tex(canvas)})
   let pieces=[],tris=0
   for(let i=0;i<9;i++){
     let g=kit.geometry(i),o=mesh(g,citymat);o.position.set(i%3-1,1-Math.floor(i/3),0)
     let land=mesh(surface(i,1),floor);land.position.copy(o.position);land.castShadow=false
     group.add(o,land);pieces.push(o);tris+=g.attributes.position.count/3
   }
   stats.push([kit.count,kit.split,tris])
   scene.add(group);if(!saved.length)renderer.render(scene,cam)
   const top=document.createElement('canvas');top.width=top.height=1152;top.getContext('2d').drawImage(saved[id]||renderer.domElement,0,0)
   maps.push(top)
   towns.push({floor,pieces,plan:new T.MeshBasicMaterial({map:tex(top)})})
   scene.remove(group)
 }
}
generate()
window.atlas={stats,plan:i=>maps[i].toDataURL('image/png')}
import report from './data/trials.json'
const trials=report.trials.filter(t=>t.verified)
let trial=trials[0]
const screen=document.querySelector('#screen'),g=screen.getContext('2d',{alpha:false})
const camera=new T.PerspectiveCamera(28,16/9,.1,60)
const film=location.search.includes('film')
const Q=()=>new T.Quaternion(),axes=[vec(0,1,0),vec(1,0,0),vec(0,0,1),vec(0,-1,0),vec(-1,0,0),vec(0,0,-1)]
const rotations=[[-1,0],[0,1],[0,0],[1,0],[0,-1],[0,2]].map(([a,b])=>Q().setFromEuler(new T.Euler(a*pi/2,b*pi/2,0)))
const root=new T.Group(),stage=new T.Group(),cubes=[],tiles=[]
scene.add(root,stage)
const baseMat=new T.MeshLambertMaterial({color:0x1c2938}),baseGeo=new T.BoxGeometry(.976,.976,.976)
const baseThin=new T.BoxGeometry(.985,.985,.095),bandGeo=new T.BoxGeometry(.991,.991,.041)
for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++){
 const group=new T.Group(),base=mesh(baseGeo,baseMat),loc=vec(x,y,z)
 group.add(base);root.add(group)
 cubes.push({group,loc})
}
for(let f=0;f<6;f++){
 let bandMat=new T.MeshLambertMaterial({color:new T.Color(edges[f]).multiplyScalar(.43)})
 for(let i=0;i<9;i++){
   let local=vec(i%3-1,1-Math.floor(i/3),1),p=local.clone().applyQuaternion(rotations[f]).round()
   let parent=cubes.find(c=>c.loc.equals(p)),block=new T.Group(),land=mesh(surface(i),towns[f].floor),city=towns[f].pieces[i]
   city.position.set(0,0,0);land.castShadow=false
   let band=mesh(bandGeo,bandMat),slab=mesh(baseThin,baseMat)
   band.position.z=-.021;slab.position.z=-.084
   block.add(land,city,band,slab)
   parent.group.add(block)
   tiles.push({block,city,land,slab,parent,local,f,i})
 }
}
function transform(a,q,m,v=1){
 const axis=axes[faces.indexOf(m[0])]
 if(a.dot(axis)<.99)return false
 const turn=Q().setFromAxisAngle(axis,(m[1]==='2'?2:m[1]==="'"?-1:1)*(-pi/2)*v)
 a.applyQuaternion(turn);if(v===1)a.round()
 q.premultiply(turn);return true
}
function pose(moves=[],next='',t=0,split=0){
 let lift=.31*ease(t/.24)*ease((1-t)/.24)
 for(let {group,loc} of cubes){
   group.quaternion.identity();group.position.copy(loc)
   for(let m of moves)transform(group.position,group.quaternion,m)
   if(next&&transform(group.position,group.quaternion,next,ease((t-.16)/.68)))group.position.addScaledVector(axes[faces.indexOf(next[0])],lift)
   group.position.multiplyScalar(1+split)
 }
}
function verify(){
 for(let trial of trials){
   pose(trial.scramble)
   for(let [slot,id] of trial.ids.entries()){
     let {parent,f}=tiles[id],rot=parent.group.quaternion.clone().multiply(rotations[f])
     let other=tiles[slot],expected=rotations[other.f].clone().multiply(Q().setFromAxisAngle(axes[2],-trial.rot[slot]*pi/2))
     if(rot.angleTo(expected)>1e-5||!other.parent.loc.equals(parent.group.position))throw Error('sticker '+slot)
   }
   pose([...trial.scramble,...trial.moves])
   if(cubes.some(c=>!c.loc.equals(c.group.position)||c.group.quaternion.angleTo(Q())>1e-5)) throw Error('replay')
 }
 return trials.length
}
const clamp=x=>Math.max(0,Math.min(1,x)),ease=x=>clamp(x)**2*(3-2*clamp(x)),lerp=(a,b,t)=>a+(b-a)*t
window.atlas.checked=verify()
function display(f,rise,split,flat){
 root.visible=f<0;stage.visible=f>=0
 for(let piece of tiles){
   let {block,city,land,slab,parent,local,f:id}=piece
   if(id===f){
     stage.add(block);block.quaternion.identity();block.position.set(local.x*(1+split),local.y*(1+split),0)
   }else if(block.parent!==parent.group||!block.userData.placed){
     parent.group.add(block);block.quaternion.copy(rotations[id])
     block.position.copy(axes[id]).multiplyScalar(.53);block.userData.placed=true
   }
   slab.visible=f>=0
   land.material=flat?towns[id].plan:towns[id].floor
   city.visible=!flat&&rise>.001;city.scale.z=Math.max(.0001,rise)
 }
}
function draw3({f=-1,az=.68,el=.53,size=6.99,split=0,rise=1,flat=false,moves=[],next='',t=0,x=.6,y=.5,pan=0,manual=null}={}){
 display(f,rise,split,flat)
 if(f<0)pose(moves,next,t,split)
 const w=screen.width,h=screen.height
 const dist=size/(2*Math.tan(14*pi/180)),target=f<0?vec():vec(0,0,pan)
 let dir=f<0?vec(sin(az)*cos(el),sin(el),cos(az)*cos(el)):vec(sin(az)*cos(el),-cos(az)*cos(el),sin(el))
 if(manual)dir.applyQuaternion(manual)
 camera.position.copy(dir).multiplyScalar(dist).add(target)
 camera.up.copy(f<0?axes[0]:axes[2]);if(manual)camera.up.applyQuaternion(manual)
 camera.lookAt(target)
 camera.setViewOffset(w,h,(.5-x)*w,(.5-y)*h,w,h)
 light.position.copy(f<0?vec(3.5,7,5.4):vec(-4.6,-3.6,8))
 fill.position.copy(f<0?vec(-6,2,-3):vec(4.3,2,5))
 let range=f<0?3.9:2.4
 Object.assign(light.shadow.camera,{left:-range,right:range,top:range,bottom:-range})
 light.shadow.camera.updateProjectionMatrix()
 if(measuring){
   camera.updateMatrixWorld();scene.updateMatrixWorld()
   const pv=new T.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse)
   let lo=1,hi=0,left=1,right=0
   scene.traverseVisible(ob=>{
     if(!ob.geometry)return
     const m=new T.Matrix4().multiplyMatrices(pv,ob.matrixWorld).elements
     const v=ob.geometry.attributes.position.array
     for(let k=0;k<v.length;k+=3){
       let a=v[k],b=v[k+1],c=v[k+2],q=.5/(a*m[3]+b*m[7]+c*m[11]+m[15])
       let x=.5+q*(a*m[0]+b*m[4]+c*m[8]+m[12]),y=.5-q*(a*m[1]+b*m[5]+c*m[9]+m[13])
       lo=Math.min(lo,y);hi=Math.max(hi,y);left=Math.min(left,x);right=Math.max(right,x)
     }
   })
   bounds.push([time,lo,hi,left,right]);return
 }
 renderer.render(scene,camera)
 g.drawImage(renderer.domElement,0,0,1920,1080)
}
const white='#fff6e5',muted='#94aabd',aqua='#7ee3cf'
function line(x,y,u,v,c,w=1){g.strokeStyle=c;g.lineWidth=w;g.beginPath();g.moveTo(x,y);g.lineTo(u,v);g.stroke()}
function label(s,x,y,size,c=white,style='normal',font='sans-serif',space=0){
 g.fillStyle=c;g.font=style+' '+size+'px '+font;g.letterSpacing=space+'px';g.fillText(s,x,y);g.letterSpacing='0px'
}
const serif='"Noto Serif CJK SC","Songti SC",serif'
function title(head,sub,desc,code){
 label(code,106,384,19,aqua,'600','sans-serif',4)
 line(107,417,172,417,aqua,3)
 label(head,100,534,head.length>4?69:85,white,'700',serif,4)
 label(sub,105,599,22,'#bfd1d8','500','sans-serif',3)
 label(desc,105,679,24,'#acc2cb')
}
function background(){
 let gr=g.createRadialGradient(1160,420,40,1160,480,1300)
 gr.addColorStop(0,'#294b5b');gr.addColorStop(.48,'#182e42');gr.addColorStop(1,'#0a1220')
 g.fillStyle=gr;g.fillRect(0,0,1920,1080)
 g.save();g.translate(1190,943);g.scale(1,.12)
 gr=g.createRadialGradient(0,0,0,0,0,508);gr.addColorStop(0,'#030a1590');gr.addColorStop(1,'#05102100')
 g.fillStyle=gr;g.fillRect(-520,-520,1040,1040);g.restore()
}
function chrome(t,chap){
 label('方 寸 浮 城',105,90,23,white,'600',serif,2)
 line(271,68,271,92,'#6f8b93')
 label('SIX LITTLE WORLDS',300,88,17,muted,'600','sans-serif',4)
 g.textAlign='right';label(chap,1812,87,18,muted,'600','sans-serif',3);g.textAlign='left'
 line(108,1003,1812,1003,'#77949c59',2);line(108,1003,108+1704*t/end,1003,aqua,3)
}
const end=40
function draw(t){
 background()
 let chap='01    /    PROLOGUE'
 if(t<3.5){
   draw3({az:.19+.24*t,el:.506+.076*sin(t*.9),size:7.81-.14*t,x:.632,y:.52})
   title('方寸浮城','SIX LITTLE WORLDS','六座微缩世界，一枚图案魔方。','01   /   序 章')
 }else if(t<6.5){
   chap='02    /    OBSERVATION'
   draw3({az:.85-.18*(t-3.5),el:.512,size:6.48,x:.631,y:.476,moves:trial.scramble,flat:true,split:.055})
   title('读图盲拼','54  /  IMAGE TILES','仅输入打乱后的 54 张局部图。','02   /   观 测')
 }else if(t<9.5){
   chap='03    /    ASSEMBLY'
   let u=t-6.5
   for(let f=0;f<6;f++){
     let x=677+f%3*375,y=165+Math.floor(f/3)*401
     for(let i=0;i<9;i++){
       let id=f*9+i,j=trial.ids.indexOf(id),v=ease((u-.024*i-.048*f)/1.2),sx=677+Math.floor(j/9)%3*375+(j%3+.5)*110,sy=165+Math.floor(j/27)*401+(Math.floor(j%9/3)+.5)*110
       g.save();g.translate(lerp(sx,x+(i%3+.5)*110,v),lerp(sy,y+(Math.floor(i/3)+.5)*110,v))
       g.rotate(trial.rot[j]*pi/2*(1-v));let r=54.95-4*(1-v)-11*sin(v*pi)
       g.drawImage(maps[f],i%3*384,Math.floor(i/3)*384,384,384,-r,-r,r*2,r*2);g.restore()
     }
     label('0'+(f+1)+'   '+names[f],x,y+362,19,'#c1d8de')
   }
   title('六面归位','DINOv2   /   LI-MGC','拼合边缘，推断每一块的朝向。','03   /   重 排')
 }else if(t<13.5){
   chap='04    /    RECONSTRUCTION'
   let u=(t-9.5)/4,v=ease(u*1.93)
   draw3({f:0,az:-.52+1.12*u,el:1.46-.93*v,size:4.98-.31*v,pan:.36*v,rise:v,flat:u<.055,split:.244*ease((u-.42)/.23)*ease((1-u)/.25),x:.635,y:.483})
   g.save()
   for(let j=0;j<3;j++){
     let x=108+116*j,y=818,h=[.81,1.065,.741][j]
     for(let i=0;i<5;i++){
       let w=(48-i*5.2)*h
       g.fillStyle=i/5<v?'#76e0cb':'#456374'
       g.beginPath();g.moveTo(x+48-w,y-19*i);g.lineTo(x+48+w,y-19*i);g.lineTo(x+48+.44*w,y-19*i-10);g.lineTo(x+48-.44*w,y-19*i-10);g.fill()
       g.fillRect(x+48-w*.43,y-19*i-17,w*.86,8)
     }
     line(x+48,y-90,x+48,y-111,aqua,2)
   }
   g.restore()
   title('立体重建','16  /  SILHOUETTE VIEWS','从建筑轮廓重建，再沿格线切开。','04   /   成 形')
 }else if(t<23.5){
   chap='05    /    SUPER CUBE'
   let u=t-13.5,p=clamp((u-.55)/8.8)*trial.moves.length,i=Math.floor(p),m=trial.moves[i]
   draw3({az:.386+.67*sin(.296*u),el:.422+.15*cos(u*.6),size:8.24,x:.638,y:.521,moves:trial.scramble.concat(trial.moves.slice(0,i)),next:m,t:p-i})
   title(m?'逐层旋转':'复原完成','SUPER CUBE   /   3 × 3 × 3',m?'第 '+(i+1)+' 步     '+m:'54 / 54   位置与朝向全部吻合','05   /   复 原')
   trial.moves.forEach((a,j)=>label(a,106+j*53,760,30,j===i?aqua:j<i?white:'#688192','600','monospace'))
 }else if(t<37){
   let f=Math.floor((t-23.5)/2.25),u=(t-23.5)/2.25-f
   chap='06    /    COLLECTION'
   draw3({f,az:(u-.5)*1.27*(f%2?-1:1)+.14,el:.55+.19*cos(pi*u),pan:.341,size:4.55,x:.63,y:.45+.04*sin(pi*u)})
   title(names[f],en[f],['飞檐、樱树与朱红色的桥。','尖塔沿着城墙次第升起。','白帆驶过灯塔下的浅滩。','沙丘间，棕榈守着一湾水。','越过松林，风车面向河谷。','环线列车穿行于高楼之间。'][f],'0'+(f+1)+'   /   六 面 藏 景')
 }else{
   chap='07    /    FINALE'
   let u=(t-37)/3
   draw3({az:1.27-.87*u,el:.53,size:7.82-.4*u,x:.63,y:.513,split:.184*(1-ease(u*1.7))})
   title('方寸浮城','SIX LITTLE WORLDS','六面合一。','54 / 54   ·   SOLVED')
 }
 chrome(t,chap)
}
function resize(){
 screen.width=innerWidth;screen.height=innerHeight
 renderer.setSize(screen.width,screen.height)
 g.setTransform(screen.width/1920,0,0,screen.height/1080,0,0)
}
resize()
Object.assign(window.atlas,{end,draw,frame(t){draw(t);return screen.toDataURL('image/jpeg',.966)}})
let measuring=false,bounds=[],time=0
window.atlas.bounds=()=>{
 measuring=true;bounds=[]
 for(let i=0;i<end*24;i++){time=i/24;draw(time)}
 measuring=false
 return [0,3.5,9.5,13.5,23.5,25.75,28,30.25,32.5,34.75,37].map((a,j,l)=>{
   const sub=bounds.filter(b=>b[0]>=a&&b[0]<(l[j+1]||40))
   return [a,...[1,2,3,4].map(k=>{
     const pick=sub.reduce((p,q)=>(p[k]-q[k])*(k%2?1:-1)<0?p:q)
     return Math.round(1000*pick[k])+'@'+pick[0].toFixed(1)
   })]
 })
}
if(film)draw(0)
const $=id=>document.getElementById(id)
$('entry').hidden=true
if(!film){
 $('ui').hidden=false
 const ui=$('ui'),mobile=()=>innerWidth<=830||innerHeight<=590
 let f=-1,az=.665,el=.484,zoom=1,spin=false,split=false,flat=false,exp=0,rotation=Q(),queue=[],moves=[],active='',phase=0,
   paused=false,playing=false,show=false,elapsed=0,dirty=true,assembly=null,last=0,request=0
 function wake(){dirty=true;if(!request)request=requestAnimationFrame(loop)}
 function paint(){
   background()
   let m=mobile()&&innerHeight>innerWidth*.82
   let width=innerWidth/innerHeight
   let size=f<0?(flat?6.51:8.24):4.79
   let rise=assembly==null?1:ease(assembly)
   if(m)size*=Math.max(1.33,(f<0?.905:1.01)/width)
   else size*=Math.max(1,1.48/width)
   draw3({f,az,el,manual:f<0?rotation:null,rise,flat:flat||rise<=.006,moves,next:active,t:phase,
     size:size*(1+exp*.41)/zoom,pan:.315*rise,split:exp,x:m?.5:.62,y:m?.394:.46})
 }
 function loop(now){
   request=0;const dt=Math.min(.1,(now-last)/1000);last=now
   if(show){
     if(!paused)elapsed=Math.min(end,elapsed+dt)
     if(dirty||!paused){draw(elapsed);$('scrub').value=elapsed}
     if(elapsed>=end){paused=true;$('pause').textContent='重播'}
   }else{
     const target=split?.246:0
     if(exp!==target){exp+=Math.sign(target-exp)*Math.min(Math.abs(target-exp),dt*.57);dirty=true}
     if(spin){az+=dt*.29;dirty=true}
     if(assembly!==null){
       assembly+=dt*.59
       if(assembly>1)assembly=null
       dirty=true
     }
     if(!paused&&(active||queue.length)){
       if(!active){active=queue.shift();if(phase>=0)phase=0}
       phase+=dt*(playing&&trial.moves.length>15?2.9:1.37)
       let finished=false
       if(phase>=1){
         moves.push(active);active='';phase=0
         if(playing&&!queue.length){playing=false;finished=true;$('steps').textContent='54 / 54　位置与朝向已复原'}
       }
       if(playing)$('steps').textContent='第 '+(trial.moves.length-queue.length)+' / '+trial.moves.length+' 步　'+(active||moves.at(-1))
       else if(!finished)$('steps').textContent=moves.slice(-9).concat(active).join('  ')
       dirty=true;sync()
     }
     if(dirty)paint()
   }
   dirty=false
   if(show?!paused:spin||assembly!==null||exp!==(split?.246:0)||(!paused&&(active||queue.length)))request=requestAnimationFrame(loop)
 }
 function sync(){
   for(let [id,state] of [['flat',flat],['spin',spin],['split',split]])$(id).classList.toggle('active',state)
   $('flat').textContent=flat?'立体图':'俯视图';$('split').textContent=split?'合拢':'拆分'
   $('play').textContent=playing?(paused?'▶　继续':'Ⅱ　暂停'):'▶　盲拼回放'
   for(let b of $('turns').children)b.disabled=playing
   $('controls').hidden=f>=0;$('inspect').hidden=f<0
 }
 function stop(){
   playing=false;paused=false;queue=[];moves=[];active='';phase=0;assembly=null
   $('steps').textContent='已复原　·　54 / 54';sync();wake()
 }
 function home(){
   zoom=1;az=f<0?.665:.46;el=f<0?.484:.575;rotation.identity();spin=false
   sync();wake()
 }
 function select(id){
   f=id;flat=false;split=false;exp=0;stop();home()
   Array.from($('tabs').children).forEach((b,i)=>b.classList.toggle('active',id+1===i))
   $('name').textContent=f<0?'方寸浮城':names[f];$('sub').textContent=f<0?'SIX LITTLE WORLDS':en[f]
   $('tag').textContent=f<0?'01   /   立 体 图 案 魔 方':'0'+(f+1)+'   /   六 面 藏 景'
   $('info').textContent=f<0?'从 54 张打乱的图块出发，逐层复原六座微缩世界。选择一组记录，查看完整解法。':[
    '从侧面看五层挑檐，拆开九格，找到飞檐跨过格线的地方。','转到城堡背面，看看围墙怎样连接主楼和角塔。','从栈桥望向灯笼室，绕到岛后可以看到小屋和帆船。','沿着金字塔的石阶向上，绕一圈看棕榈与河湾。','从河谷到雪峰，转动视角观察风车叶片与塔身之间的距离。','沿着高架轨道环绕塔群，看看列车从哪几栋楼之间穿过。'][f]
   $('hint').textContent=f<0?'点击字母转层，按住 Shift 反向转动。':'拖动可绕到建筑背后，拆分后可查看切面。'
   sync();wake()
 }
 for(let id=-1;id<6;id++){
   const b=document.createElement('button')
   if(id<0){const icon=$('symbol').cloneNode(true);icon.removeAttribute('id');b.append(icon)}
   else{
     const c=document.createElement('canvas');c.width=c.height=104;c.getContext('2d').drawImage(maps[id],0,0,104,104);b.append(c)
   }
   b.append(id<0?'总览':names[id]);b.title=id<0?'魔方总览':names[id];b.onclick=()=>select(id);$('tabs').append(b)
 }
 for(let [i,t] of trials.entries())$('trials').add(new Option('记录 '+String(i+1).padStart(2,'0')+' · '+t.moves.length+' 步',i))
 $('trials').onchange=()=>{trial=trials[+$('trials').value];stop();moves=trial.scramble.slice();$('steps').textContent='已打乱　·　等待回放'}
 $('play').onclick=()=>{
   if(!playing){stop();moves=trial.scramble.slice();queue=trial.moves.slice();playing=true;phase=-.4}
   else paused=!paused
   sync();wake()
 }
 function turn(m){
   if(f!==-1||playing||show||queue.length>8)return
   queue.push(m);wake()
 }
 for(let m of faces){
   let b=document.createElement('button');b.textContent=m;b.onclick=e=>turn(m+(e.shiftKey?"'":''));$('turns').append(b)
 }
 $('reset').onclick=stop;$('home').onclick=home;$('fresh').onclick=()=>select(-1)
 $('grow').onclick=()=>{assembly=0;flat=false;sync();wake()}
 $('spin').onclick=()=>{spin=!spin;sync();wake()}
 $('split').onclick=()=>{split=!split;sync();wake()}
 $('flat').onclick=()=>{assembly=null;flat=!flat;sync();wake()}
 let mouse=null
 const fingers=new Map()
 function distance(){
   const [a,b]=fingers.values()
   return Math.hypot(a[0]-b[0],a[1]-b[1])
 }
 screen.onpointerdown=e=>{if(show)return;screen.setPointerCapture(e.pointerId);mouse=[e.clientX,e.clientY];fingers.set(e.pointerId,mouse);spin=false;sync()}
 screen.onpointermove=e=>{
   if(!mouse||show||!fingers.has(e.pointerId))return
   const before=fingers.size>1?distance():0
   fingers.set(e.pointerId,[e.clientX,e.clientY])
   if(before>0){
     zoom=Math.max(.54,Math.min(3.4,zoom*distance()/before));wake();return
   }
   let dx=(e.clientX-mouse[0])*.008,dy=(e.clientY-mouse[1])*.008;mouse=[e.clientX,e.clientY]
   if(f<0){
     let right=vec(1,0,0).applyQuaternion(camera.quaternion),up=vec(0,1,0).applyQuaternion(camera.quaternion)
     rotation.premultiply(Q().setFromAxisAngle(up,-dx)).premultiply(Q().setFromAxisAngle(right,-dy))
   }else{az-=dx;el=Math.max(.036,Math.min(1.568,el+dy))}
   wake()
 }
 screen.onlostpointercapture=screen.onpointerup=screen.onpointercancel=e=>{fingers.delete(e.pointerId);mouse=fingers.values().next().value||null}
 screen.ondblclick=home
 screen.onwheel=e=>{e.preventDefault();if(show)return;zoom=Math.max(.54,Math.min(3.4,zoom*Math.exp(-.0011*e.deltaY)));wake()}
 function layout(){
   let d=Math.min(2,devicePixelRatio),w=innerWidth,h=innerHeight
   if(show){w=Math.min(w,h*16/9);h=w*9/16}
   screen.style.cssText='width:'+w+'px;height:'+h+'px;margin:'+((innerHeight-h)/2)+'px auto'
   screen.width=w*d;screen.height=h*d;renderer.setSize(screen.width,screen.height)
   g.setTransform(screen.width/1920,0,0,screen.height/1080,0,0);wake()
 }
 window.onresize=layout
 $('film').onclick=()=>{select(-1);trial=trials[0];$('trials').value=0;show=true;paused=false;elapsed=0;$('pause').textContent='暂停';ui.hidden=true;$('progress').hidden=false;layout()}
 $('scrub').oninput=e=>{elapsed=+e.target.value;wake()}
 $('pause').onclick=()=>{if(elapsed>=end)elapsed=0;paused=!paused;$('pause').textContent=paused?'继续':'暂停';wake()}
 $('leave').onclick=()=>{show=false;ui.hidden=false;$('progress').hidden=true;select(-1);layout()}
 document.addEventListener('keydown',e=>{
   if(e.target.tagName==='SELECT')return
   let key=e.key.toUpperCase()
   if(show&&key==='ESCAPE')$('leave').click()
   else if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();$(show?'pause':'play').click()}
   else if(faces.includes(key))turn(key+(e.shiftKey?"'":''))
 })
 Object.assign(window.atlas,{state:()=>({f,az,el,zoom,flat,split,spin,playing,paused,moves,active,show,elapsed})})
 select(-1);layout()
}
import {glb} from './glb.js'
window.atlas.exportModel=id=>{
 display(id,1,0,false);pose()
 cubes.forEach(c=>c.group.name='Cubie '+c.loc.toArray().join(','))
 tiles.forEach(t=>t.block.name=faces[t.f]+'-'+(t.i+1))
 let arr=glb(id<0?root:stage,id<0?'Six Little Worlds':en[id],id>=0)
 let s='';for(let i=0;i<arr.length;i+=16384)s+=String.fromCharCode(...arr.subarray(i,i+16384))
 return btoa(s)
}
