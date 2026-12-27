import * as T from 'three'
const data=JSON.parse(document.querySelector('#capture').textContent)
document.querySelector('#capture').remove()
const {records:report,meta}=data
const names=['玉皇阁','塞利米耶清真寺','真德雷古桥','富丽敦大厦','底特律天文台','马里安曼庙']
const en=['Yuhuang Pavilion','Selimiye Mosque','Cendere Bridge','Fullerton Building','Detroit Observatory','Sri Mariamman Temple']
const places=['中国 · 河北','土耳其 · 埃迪尔内','土耳其 · 阿德亚曼','新加坡 · 河口','美国 · 安娜堡','新加坡 · 牛车水']
const edges=names.map(()=>'#b18e59')
const faces='URFDLB',pi=Math.PI,{sin,cos}=Math,vec=(...a)=>new T.Vector3(...a)
function bytes(b64){
 let s=atob(b64),a=new Uint8Array(s.length)
 for(let j=0;j<s.length;j++)a[j]=s.charCodeAt(j)
 return a
}
async function bitmap(b,mime='image/jpeg'){
 let url=URL.createObjectURL(new Blob([b],{type:mime})),im=new Image()
 im.src=url;await im.decode();URL.revokeObjectURL(url);return im
}
const [maps,photos]=await Promise.all([Promise.all(data.maps.map(b=>bitmap(bytes(b),'image/png'))),Promise.all(data.photos.map(b=>bitmap(bytes(b))))])
const renderer=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true})
renderer.setClearColor(0,0)
const scene=new T.Scene(),light=new T.DirectionalLight(0xfff5ec,.72),fill=new T.DirectionalLight(0xddefff,.46)
light.shadow.camera.near=.3;light.shadow.camera.far=24
scene.add(light,fill,new T.HemisphereLight(0xffffff,0xfff8ed,2.44))
function mesh(g,m){return new T.Mesh(g,m)}
function tex(im){let t=new T.Texture(im);t.needsUpdate=true;t.anisotropy=4;t.colorSpace=T.SRGBColorSpace;return t}
function surface(i,size=.987){
 let g=new T.PlaneGeometry(size,size),a=g.attributes.uv
 for(let j=0;j<4;j++)a.setXY(j,(a.getX(j)+i%3)/3,(a.getY(j)+2-Math.floor(i/3))/3)
 return g
}
let side
// The offline bundle contains our indexed glTF 2.0 cut meshes. Resolve only
// buffer views from these embedded binaries. No URL is read from the model.
async function loadSite(id){
 const bytes0=bytes(data.glb[id]),view=new DataView(bytes0.buffer)
 if(view.getUint32(0,true)!==0x46546c67)throw Error('GLB')
 const end=20+view.getUint32(12,true),obj=JSON.parse(new TextDecoder().decode(bytes0.subarray(20,end)))
 const offset=end+8
 function attrib(j){
   const a=obj.accessors[j],b=obj.bufferViews[a.bufferView],n={SCALAR:1,VEC2:2,VEC3:3}[a.type],Arr=a.componentType===5123?Uint16Array:Float32Array
   return new T.BufferAttribute(new Arr(bytes0.buffer,offset+b.byteOffset,n*a.count),n)
 }
 if(!side){
   const section=obj.bufferViews[obj.images[0].bufferView]
   const stone=tex(await bitmap(bytes0.subarray(offset+section.byteOffset,offset+section.byteOffset+section.byteLength)))
   stone.wrapS=stone.wrapT=T.RepeatWrapping;stone.flipY=false
   side=new T.MeshLambertMaterial({map:stone})
 }
 let b=obj.bufferViews[obj.images[1].bufferView]
 const map=tex(await bitmap(bytes0.subarray(offset+b.byteOffset,offset+b.byteOffset+b.byteLength)))
 map.flipY=false
 const mat=new T.MeshLambertMaterial({map})
 const pieces=obj.nodes[0].children.map(j=>{
   let group=new T.Group(),piece=obj.nodes[j]
   for(let primitive of obj.meshes[piece.mesh].primitives){
     let g=new T.BufferGeometry(),at=primitive.attributes
     g.setAttribute('position',attrib(at.POSITION));g.setAttribute('normal',attrib(at.NORMAL))
     g.setIndex(attrib(primitive.indices))
     if(at.TEXCOORD_0!==undefined)g.setAttribute('uv',attrib(at.TEXCOORD_0))
     group.add(mesh(g,primitive.material===1?side:mat))
   }
   return group
 })
 const raw=bytes(data.clouds[id]),n=raw.byteLength/9
 const pos=Float32Array.from(new Int16Array(raw.buffer,0,n*3),x=>x/10000)
 const col=Float32Array.from(new Uint8Array(raw.buffer,n*6),x=>x<11?x/3294.6:Math.pow((x/255+.055)/1.055,2.4))
 const geom=new T.BufferGeometry()
 geom.setAttribute('position',new T.BufferAttribute(pos,3))
 geom.setAttribute('color',new T.BufferAttribute(col,3))
 const cloud=new T.Points(geom,new T.PointsMaterial({size:1.48,vertexColors:true,sizeAttenuation:false}))
 scene.add(cloud);cloud.visible=false
 return {pieces,cloud,plan:new T.MeshBasicMaterial({map:tex(maps[id])})}
}
const towns=await Promise.all(meta.map((_,i)=>loadSite(i)))
for(let key of ['maps','glb','photos','clouds'])delete data[key]
window.atlas={stats:meta.map(m=>[m.cameras,m.points,m.triangles])}
const trials=report.trials.filter(t=>t.verified).sort((a,b)=>a.moves.length-b.moves.length)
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
   let parent=cubes.find(c=>c.loc.equals(p)),block=new T.Group(),land=mesh(surface(i),towns[f].plan),city=towns[f].pieces[i]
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
window.atlas.checked=verify();window.atlas.duration=[trial.scramble.length,trial.moves.length]
function display(f,rise,split,flat){
 root.visible=f<0;stage.visible=f>=0
 for(let piece of tiles){
   let {block,city,land,slab,parent,local,f:id}=piece
   if(id===f){
     stage.add(block);block.quaternion.identity();block.position.set(local.x*(1.008+split),local.y*(1.008+split),0)
   }else if(block.parent!==parent.group||!block.userData.placed){
     parent.group.add(block);block.quaternion.copy(rotations[id])
     block.position.copy(axes[id]).multiplyScalar(.53);block.userData.placed=true
   }
   slab.visible=f>=0
   land.visible=flat||rise<=.001
   city.visible=!flat&&rise>.001;city.scale.z=Math.max(.0001,rise)
 }
}
function draw3({f=-1,az=.68,el=.53,size=6.99,split=0,rise=1,flat=false,moves=[],next='',t=0,x=.6,y=.5,pan=0,manual=null,cloud=false}={}){
 display(f,rise,split,flat)
 stage.visible=f>=0&&!cloud
 towns.forEach((a,i)=>{a.cloud.visible=i===f&&cloud;a.cloud.material.size=screen.width/837})
 if(f<0)pose(moves,next,t,split+.017)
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
const white='#202c2c',muted='#5e6969',aqua='#a43f26'
function line(x,y,u,v,c,w=1){g.strokeStyle=c;g.lineWidth=w;g.beginPath();g.moveTo(x,y);g.lineTo(u,v);g.stroke()}
function label(s,x,y,size,c=white,style='normal',font='sans-serif',space=0){
 g.fillStyle=c;g.font=style+' '+size+'px '+font;g.letterSpacing=space+'px';g.fillText(s,x,y);g.letterSpacing='0px'
}
const serif='"Noto Serif CJK SC","Songti SC",serif'
const end=47
function background(){
 let gr=g.createRadialGradient(1150,435,0,1120,550,1290)
 gr.addColorStop(0,'#fdfbf2');gr.addColorStop(.64,'#f2eee3');gr.addColorStop(1,'#e7e3d8')
 g.fillStyle=gr;g.fillRect(0,0,1920,1080)
 for(let i=0;i<42;i++)for(let j=0;j<24;j++){
   g.fillStyle='#67452217';g.fillRect(6+48*i,5+48*j,1.4,1.4)
 }
}
function shadow(x=1185,y=912,w=440){
 g.save();g.translate(x,y);g.scale(1,.149)
 let gr=g.createRadialGradient(0,0,0,0,0,w)
 gr.addColorStop(0,'#392e2244');gr.addColorStop(.53,'#57483b1c');gr.addColorStop(1,'#584c3c00')
 g.fillStyle=gr;g.fillRect(-w,-w,2*w,2*w);g.restore()
}
function title(head,sub,desc,code,second=''){
 label(code,108,365,19,aqua,'600','sans-serif',3.5)
 line(109,401,168,401,aqua,3)
 label(head,101,512,head.length>=7?60:head.length>=5?71:90,white,'700',serif,2)
 label(sub.toUpperCase(),107,576,22,'#49605b','600','sans-serif',2.8)
 label(desc,107,665,25,muted,'400',serif,1)
 if(second)label(second,107,713,22,muted)
}
function chrome(t,chap){
 g.fillStyle=aqua;g.fillRect(109,67,28,28)
 line(118,68,118,94,'#f5efe2',1.6);line(127,68,127,94,'#f5efe2',1.6)
 line(110,76,136,76,'#f5efe2',1.6);line(110,85,136,85,'#f5efe2',1.6)
 label('世界遗迹',156,91,25,white,'600',serif,4)
 label('HERITAGE ATLAS',336,89,17,muted,'600','sans-serif',3.6)
 g.textAlign='right';label(chap,1810,89,18,muted,'600','sans-serif',3);g.textAlign='left'
 line(109,986,1811,986,'#596c5c51',1.5);line(109,986,109+1702*t/end,986,aqua,3)
 label('MULTI-VIEW   /   PHOTOGRAMMETRY',108,1027,14,muted,'600','sans-serif',3)
 g.textAlign='right';label('FUNES  ·  CC BY-NC 4.0',1810,1027,15,muted,'500','sans-serif',2.5);g.textAlign='left'
}
function draw(t){
 background()
 let chap
 if(t<3.5||t>=44){
   let start=t<3.5,u=start?t/3.5:(t-44)/3
   chap=start?'01    /    PROLOGUE':'07    /    EPILOGUE'
   shadow(1210,931,456)
   draw3({az:start?.21+.78*u:1.05-.65*u,el:.395+.144*sin(pi*u),size:8.55-.38*u,split:start?0:.183*(1-ease(u*1.6)),x:.631,y:.491})
   title('世界遗迹','Heritage Atlas',start?'六处实景，一枚三维魔方。':'六面归位，遗迹重合。',start?'01    /    影 像 与 空 间':'54    /    54     SOLVED')
 }else if(t<6.5){
   chap='02    /    CAPTURE'
   let u=t-3.5
   for(let j=0;j<6;j++){
     const x=648+(j%3)*391,y=211+Math.floor(j/3)*345
     const im=photos[j]
     g.save();g.beginPath();g.rect(x,y,374,282);g.clip()
     let h=288+u*6,w=h*im.width/im.height
     g.drawImage(im,x+187-w/2,y+141-h/2,w,h);g.restore()
     label('0'+(j+1)+'   /   '+'VIEW',x,y+312,16,muted,'600','monospace',1.8)
   }
   title('实景采集','Image capture','玉皇阁 · 河北','02    /    多 视 角','从标定照片中选取 216 个视角。')
 }else if(t<10.5){
   chap='03    /    RECONSTRUCTION'
   let u=(t-6.5)/4
   shadow(1210,871,475)
   draw3({f:0,az:-.73+1.45*u,el:.38+.12*u,size:4.5,pan:.55,x:.63,y:.436,cloud:u<.5})
   title(u<.5?'稠密点云':'实景网格',u<.5?'Multi-view stereo':'Textured mesh',u<.5?'交叉比对照片，估计表面深度。':'把实拍纹理投回屋顶与墙面。','03    /    三 维 重 建',u<.5?meta[0].points.toLocaleString('en-US')+' 个融合点':'玉皇阁 · 河北')
 }else if(t<13.5){
   chap='04    /    BLIND ASSEMBLY'
   let u=t-10.5
   for(let f=0;f<6;f++){
    let x=680+f%3*375,y=129+Math.floor(f/3)*420
    for(let i=0;i<9;i++){
     let id=f*9+i,j=trial.ids.indexOf(id),v=ease((u-.027*i-.065*f-.18)/1.25)
     let sx=680+Math.floor(j/9)%3*375+(j%3+.5)*114,sy=129+Math.floor(j/27)*420+(Math.floor(j%9/3)+.5)*114
     g.save();g.translate(lerp(sx,x+(i%3+.5)*114,v),lerp(sy,y+(Math.floor(i/3)+.5)*114,v))
     g.rotate(trial.rot[j]*pi/2*(1-v));let r=57-3*(1-v)-12*sin(pi*v)
     g.drawImage(maps[f],i%3*384,Math.floor(i/3)*384,384,384,-r,-r,2*r,2*r);g.restore()
    }
    if(u>1.9)label('0'+(f+1)+'    '+names[f],x,y+377,20,white,'500',serif)
   }
   title('图案盲拼','DINOv2  /  LI-MGC','从 54 张打乱的俯视图块推断','04    /    二 维 拼 图','每一块的位置和朝向。')
 }else if(t<16){
   chap='05    /    DISSECTION'
   let u=(t-13.5)/2.5
   shadow()
   draw3({f:2,az:-.56+.92*u,el:1.43-1.1*ease(u*1.7),size:4.76+.43*cos(u*pi),pan:.35*ease(2*u),split:.228*ease((u-.24)/.34)*ease((1-u)/.31),x:.63,y:.478})
   title('九格剖切','Mesh intersection','沿格线切开桥拱、河岸与桥面。','05    /    切 割 与 绑 定','每块独立封口，随魔方转动。')
 }else if(t<26){
   chap='05    /    RESTORATION'
   let u=t-16,p=clamp((u-.37)/8.91)*trial.moves.length,i=Math.floor(p),m=trial.moves[i]
   shadow(1206,923)
   draw3({az:.57+.32*sin(u*.51),el:.46+.092*cos(u*.54),size:8.94,x:.63,y:.496,moves:trial.scramble.concat(trial.moves.slice(0,i)),next:m,t:p-i})
   title(m?'逐层复原':'复原完成','Picture supercube',m?'第 '+(i+1)+' 步   /   '+m:'54 块的位置与朝向均已复原。','05    /    旋 转 与 复 原')
   trial.moves.forEach((a,j)=>label(a,108+j*52,750,29,j===i?aqua:j<i?white:'#8a918e','600','monospace'))
 }else{
   let f=Math.floor((t-26)/3),u=(t-26)/3-f
   chap='06    /    SITE 0'+(f+1)
   let az=[-.57,-.74,-.51,.63,-.63,.54][f]+[1.14,1.35,1.01,-1.24,1.19,-1.07][f]*u
   let el=[.34,.46,.25,.46,.42,.313][f]+.21*cos(pi*.5*u)
   shadow(1202,895,484)
   draw3({f,az,el,size:[4.46,4.88,4.22,4.68,4.62,4.58][f],pan:[.56,.615,.32,.46,.55,.56][f],x:.63,y:.421+.055*sin(u*pi)})
   title(names[f],en[f],places[f],'0'+(f+1)+'    /    实 景 档 案',meta[f].cameras+' 个视角    ·    '+(meta[f].points/10000).toFixed(1)+' 万个融合点')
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
 return [0,6.5,13.5,16,26,29,32,35,38,41,44].map((a,j,l)=>{
   const sub=bounds.filter(b=>b[0]>=a&&b[0]<(l[j+1]||47))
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
 let cloud=false,f=-1,az=.665,el=.484,zoom=1,spin=false,split=false,flat=false,exp=0,rotation=Q(),queue=[],moves=[],active='',phase=0,
   paused=false,playing=false,show=false,elapsed=0,dirty=true,assembly=null,last=0,request=0
 function wake(){dirty=true;if(!request)request=requestAnimationFrame(loop)}
 function paint(){
   background()
   let m=mobile()&&innerHeight>innerWidth*.82
   let width=innerWidth/innerHeight
   let size=f<0?(flat?6.51:8.85):4.85
   let rise=assembly==null?1:ease(assembly)
   if(m)size*=Math.max(1.33,(f<0?.905:1.01)/width)
   else size*=Math.max(1,1.48/width)
   if(!cloud)shadow(m?960:1192,m?633:905,m?680:447)
   draw3({f,az,el,cloud,manual:f<0?rotation:null,rise,flat:flat||rise<=.006,moves,next:active,t:phase,
     size:size*(1+exp*.41)/zoom,pan:(f===2?.34:.568)*rise,split:exp,x:m?.5:.62,y:m?.394:.46})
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
   $('cloud').classList.toggle('active',cloud)
   $('cloud').textContent=cloud?'网格':'点云'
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
   zoom=1;az=f<0?.665:.46;el=f<0?.484:f===2?.248:.453;rotation.identity();spin=false
   sync();wake()
 }
 function select(id){
   f=id;cloud=false;flat=false;split=false;exp=0;stop();home()
   Array.from($('tabs').children).forEach((b,i)=>b.classList.toggle('active',id+1===i))
   $('name').textContent=f<0?'世界遗迹':names[f];$('sub').textContent=f<0?'HERITAGE ATLAS':en[f].toUpperCase()
   $('tag').textContent=f<0?'VOL.  03    /    实 景 魔 方':'0'+(f+1)+'   /   实 景 档 案'
   $('info').textContent=f<0?'从 '+meta.reduce((a,m)=>a+m.cameras,0).toLocaleString('en-US')+' 张实拍照片重建六处建筑。选择一组盲拼记录，观看 54 块图案逐层归位。':places[f]+'　·　'+meta[f].cameras+' 个视角　·　'+(meta[f].points/10000).toFixed(1)+' 万个融合点'
   $('hint').textContent=f<0?'点击字母转层，按住 Shift 可反转。':'拖动看背面，拆分看切面。点云为实测点抽样。'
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
   if(!playing){stop();flat=false;split=false;moves=trial.scramble.slice();queue=trial.moves.slice();playing=true;phase=-.4}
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
 $('cloud').onclick=()=>{cloud=!cloud;flat=false;split=false;assembly=null;sync();wake()}
 $('grow').onclick=()=>{cloud=false;assembly=0;flat=false;sync();wake()}
 $('spin').onclick=()=>{spin=!spin;sync();wake()}
 $('split').onclick=()=>{cloud=false;split=!split;sync();wake()}
 $('flat').onclick=()=>{cloud=false;assembly=null;flat=!flat;sync();wake()}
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
 Object.assign(window.atlas,{state:()=>({f,az,el,zoom,cloud,flat,split,spin,playing,paused,moves,active,show,elapsed})})
 select(-1);layout()
}
