import {SHANGHAI} from './vault.js'
import sites from './atlas/catalog.json'
import land from '../postmark/land.json'
import {$,blob,bytes,preset,order,faces} from './core.js'
import {createGlobe} from './globe.js'

export function setupMap(refresh,done,flash){
 const canvas=$('geo'),ctx=canvas.getContext('2d'),pi=Math.PI,num=i=>String(i).padStart(2,'0'),roles=order.map(f=>faces[f]+' 面')
 const pics=new Map(),photo=id=>{
  if(!pics.has(id))pics.set(id,blob(bytes('shot'+id),'image/jpeg'))
  return pics.get(id)
 }
 const type=s=>s.kind==='designed'?'地图建模':s.kind==='laser'?'激光点云':s.kind==='mvs'?'摄影测量':s.views>1?'多图推断':'单图推断'
 const colorsFlat={designed:'#bc3636',mvs:'#e66e2a',laser:'#8f499f',inferred:'#126487'}
 const colorsGlobe={designed:'#ff5c66',mvs:'#ff9d3b',laser:'#c57eff',inferred:'#46d8f6'}
 const allowed=s=>(mode!=='real'||s.id<100)&&(mode!=='chosen'||ids.includes(s.id))&&(!$('sourceKind').value||s.kind===$('sourceKind').value)
 $('legend').textContent='◆ 摄影测量 15　■ 激光 38　● 推断 87　■ 地图建模 7'

 let ids=[],mode='all',near=[],hover=-1
 let viewMode='globe' // 'globe' | 'flat'
 let globe=null,rafId=0,lastTs=0

 const clamp=(x,l,h)=>Math.max(l,Math.min(x,h))
 const project=(lon,lat)=>[lon*Math.cos(lat*pi/340)**.72,9-lat*1.12]
 const world=new Path2D(),grid=new Path2D()
 for(const ring of land){ring.forEach(([x,y],i)=>world[i?'lineTo':'moveTo'](...project(x,y)));world.closePath()}
 for(let x=-180;x<=180;x+=30)for(let y=-60;y<=84;y+=2)grid[y===-60?'moveTo':'lineTo'](...project(x,y))
 for(let y=-60;y<=80;y+=20){grid.moveTo(...project(-180,y));grid.lineTo(...project(180,y))}

 let w=0,h=0,scale=1,k=1,tx=0,ty=0,dpr=1,points=[]

 function ensureGlobe(){
  if(!globe)globe=createGlobe(sites)
  return globe
 }

 function setViewMode(next){
  if(next===viewMode&&globe)return
  viewMode=next
  $('field').classList.toggle('globe-mode',viewMode==='globe')
  if($('viewGlobe'))$('viewGlobe').classList.toggle('sel',viewMode==='globe')
  if($('viewFlat'))$('viewFlat').classList.toggle('sel',viewMode==='flat')
  tooltip(-1)
  if(viewMode==='globe'){
   ensureGlobe()
   startLoop()
  }else{
   stopLoop()
   draw()
  }
 }

 function stopLoop(){
  if(rafId){cancelAnimationFrame(rafId);rafId=0}
 }
 function startLoop(){
  if(rafId||viewMode!=='globe')return
  lastTs=performance.now()
  const tick=ts=>{
   rafId=0
   if(viewMode!=='globe'||$('map').hidden)return
   const dt=Math.min(0.08,(ts-lastTs)/1000);lastTs=ts
   ensureGlobe().step(dt,!down&&hover===-1)
   draw()
   rafId=requestAnimationFrame(tick)
  }
  rafId=requestAnimationFrame(tick)
 }

 function resize(){
  if($('map').hidden||!canvas.clientWidth)return
  w=canvas.clientWidth;h=canvas.clientHeight;dpr=Math.min(devicePixelRatio,2)
  canvas.width=w*dpr;canvas.height=h*dpr
  scale=Math.min((w-15)/360,(h-35)/170)
  draw()
  if(ids.length&&$('map').offsetWidth)refresh(ids.slice())
 }

 function drawFlat(){
  let g=ctx,z=scale*k,cx=w/2+tx,cy=(h-18)/2+ty
  g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,w,h)
  g.save();g.translate(cx,cy);g.scale(z,z)
  g.strokeStyle='#1759802e';g.lineWidth=.65/z;g.stroke(grid)
  g.fillStyle='#94c868';g.fill(world);g.strokeStyle='#3d854b';g.lineWidth=.65/z;g.stroke(world);g.restore()
  points=sites.map(s=>{let [x,y]=project(s.lon,s.lat);return [cx+x*z,cy+y*z]})
  g.strokeStyle='#b55b21';g.lineWidth=1.35;g.setLineDash([4,4]);g.beginPath()
  ids.forEach((id,i)=>{let [x,y]=points[id];if(i===0)g.moveTo(x,y);else{let [a,b]=points[ids[i-1]];g.quadraticCurveTo((x+a)/2,(y+b)/2-Math.min(70,Math.abs(a-x)*.19),x,y)}})
  g.stroke();g.setLineDash([])
  for(let id=sites.length-1;id>=0;id--){
   if(!allowed(sites[id]))continue
   const [x,y]=points[id],hot=id===hover||near.includes(id)
   if(x< -20||y< -20||x>w+20||y>h+20)continue
   const kind=sites[id].kind;g.save();g.translate(x,y);g.fillStyle=colorsFlat[kind]
   if(hot){g.beginPath();g.arc(0,0,12,0,pi*2);g.fillStyle='#f1bd7842';g.fill();g.fillStyle='#ed7834'}
   g.beginPath();if(kind!=='inferred'){if(kind==='mvs')g.rotate(pi/4);g.rect(-4.1,-4.1,8.2,8.2)}else g.arc(0,0,hot?5:w<600?3:3.7,0,pi*2)
   g.fill();g.strokeStyle='#fffbee';g.lineWidth=1;g.stroke();g.restore()
  }
  const placed=[]
  ids.forEach((id,i)=>{
   let [x,y]=points[id],X=x,Y=y
   for(let n=0;n<20&&placed.some(([u,v])=>Math.hypot(u-X,v-Y)<22);n++){
    X=x+Math.cos(2.4*n)*(24+Math.floor(n/6)*22);Y=y+Math.sin(2.4*n)*(24+Math.floor(n/6)*22)
   }
   placed.push([X,Y]);g.beginPath();g.moveTo(x,y);g.lineTo(X,Y);g.stroke()
   g.beginPath();g.arc(X,Y,10,0,pi*2);g.fillStyle='#a65232';g.fill();g.strokeStyle='#fff8e8';g.stroke()
   g.fillStyle='#fff8e8';g.font='bold 12px Arial';g.textAlign='center';g.fillText(i+1,X,Y+4);g.strokeStyle='#b55b21'
  })
 }

 function drawGlobe(){
  const g=ctx
  g.setTransform(dpr,0,0,dpr,0,0)
  // Deep natural space backdrop
  const bg=g.createRadialGradient(w*.5,h*.48,Math.min(w,h)*.06,w*.5,h*.5,Math.max(w,h)*.75)
  bg.addColorStop(0,'#0c203a')
  bg.addColorStop(.52,'#061121')
  bg.addColorStop(1,'#020710')
  g.fillStyle=bg;g.fillRect(0,0,w,h)

  const gl=ensureGlobe()
  const projected=gl.render(w,h,dpr,ids)
  g.drawImage(gl.dom,0,0,w,h)

  points=projected.map(([x,y])=>[x,y])

  // Draw visible front-hemisphere markers
  for(let id=sites.length-1;id>=0;id--){
   if(!allowed(sites[id]))continue
   const [x,y,facing]=projected[id]
   if(Number.isNaN(x)||x<-20||y<-20||x>w+20||y>h+20)continue
   const hot=id===hover||near.includes(id),chosen=ids.includes(id)
   const alpha=clamp((facing-0.07)/0.28,0.18,1)
   const kind=sites[id].kind
   g.save();g.translate(x,y);g.globalAlpha=alpha
   if(hot||chosen){
    g.beginPath();g.arc(0,0,hot?13:9.5,0,pi*2)
    g.fillStyle=hot?'rgba(255,214,112,0.34)':'rgba(255,211,110,0.22)';g.fill()
   }
   g.fillStyle=hot?'#ffe07d':colorsGlobe[kind]
   g.beginPath()
   if(kind!=='inferred'){
    if(kind==='mvs')g.rotate(pi/4)
    const sz=hot?4.8:chosen?4.2:3.5
    g.rect(-sz,-sz,sz*2,sz*2)
   }else{
    g.arc(0,0,hot?5:chosen?4.2:3.3,0,pi*2)
   }
   g.fill()
   g.strokeStyle='rgba(255,252,240,0.92)';g.lineWidth=1.1;g.stroke()
   g.restore()
  }

  // Draw numbered badges for chosen 6 Memory Palace landmarks on the front hemisphere
  const placed=[]
  ids.forEach((id,i)=>{
   const [x,y,facing]=projected[id]
   if(Number.isNaN(x))return
   let X=x,Y=y
   for(let n=0;n<20&&placed.some(([u,v])=>Math.hypot(u-X,v-Y)<24);n++){
    X=x+Math.cos(2.4*n)*(24+Math.floor(n/6)*20)
    Y=y+Math.sin(2.4*n)*(24+Math.floor(n/6)*20)
   }
   placed.push([X,Y])
   g.save()
   g.globalAlpha=clamp((facing-0.07)/0.25,0.35,1)
   if(Math.hypot(X-x,Y-y)>2){
    g.strokeStyle='#ffd36e';g.lineWidth=1.4
    g.beginPath();g.moveTo(x,y);g.lineTo(X,Y);g.stroke()
   }
   g.beginPath();g.arc(X,Y,10.5,0,pi*2)
   g.fillStyle='#192a3d';g.fill()
   g.strokeStyle='#ffd36e';g.lineWidth=2;g.stroke()
   g.fillStyle='#fff6d6';g.font='bold 12px Arial';g.textAlign='center';g.fillText(i+1,X,Y+4)
   g.restore()
  })
 }

 function draw(){
  if(!w)return
  if(viewMode==='globe')drawGlobe()
  else drawFlat()
 }

 function zoom(next,x=w/2,y=(h-18)/2){
  if(viewMode==='globe'){
   ensureGlobe().zoomBy(k/next)
   tooltip(-1);draw()
   return
  }
  const r=clamp(next,1,1024)/k
  k*=r;tx=clamp((x-w/2)*(1-r)+tx*r,-w*(k-1)*.5,w*(k-1)*.5)
  ty=clamp((y-(h-18)/2)*(1-r)+ty*r,-h*(k-1)*.5,h*(k-1)*.5)
  tooltip(-1);draw()
 }

 $('fit').onclick=()=>{
  if(viewMode==='globe'){ensureGlobe().reset();filter('all');draw();return}
  tx=ty=0;k=1;filter('all');resize()
 }
 $('plus').onclick=()=>{if(viewMode==='globe')ensureGlobe().zoomBy(0.8);else zoom(k*1.75)}
 $('minus').onclick=()=>{if(viewMode==='globe')ensureGlobe().zoomBy(1.25);else zoom(k/1.75)}
 if($('viewGlobe'))$('viewGlobe').onclick=()=>setViewMode('globe')
 if($('viewFlat'))$('viewFlat').onclick=()=>setViewMode('flat')

 const coord=e=>{const r=canvas.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]}
 canvas.onwheel=e=>{
  e.preventDefault()
  if(viewMode==='globe'){
   ensureGlobe().zoomBy(Math.exp(e.deltaY*.0012))
   tooltip(-1);return
  }
  zoom(k*Math.exp(-e.deltaY*.0016),...coord(e))
 }

 function tooltip(id){
  hover=id
  const t=$('tooltip');t.hidden=id===-1
  if(id!==-1){
   const a=sites[id],[x,y]=points[id]||[NaN,NaN]
   if(Number.isNaN(x)){t.hidden=true;return}
   if(t.dataset.id!==String(id)){
    t.dataset.id=id
    t.innerHTML='<img alt=""><b></b><div></div>'
    t.firstChild.src=photo(id);t.firstChild.alt=a.n
    t.children[1].textContent=a.n
    t.lastChild.textContent=a.c+(a.aerial?' · 航拍':'')
    const caption=document.createElement('div')
    caption.textContent=type(a)+(a.views?' · '+a.views+' 张照片':a.points?' · '+(a.points/10000).toFixed(1)+' 万点':'')
    t.append(caption)
   }
   t.style.left=clamp(x+t.offsetWidth+18<w?x+15:x-t.offsetWidth-15,0,w-t.offsetWidth)+'px'
   t.style.top=clamp(y-t.offsetHeight*.6,1,h-t.offsetHeight)+'px'
  }
 }

 const around=(x,y,r)=>points
  .map(([a,b],id)=>({id,d:Number.isNaN(a)?Infinity:Math.hypot(a-x,b-y)}))
  .filter(p=>p.d<r&&allowed(sites[p.id]))
  .sort((a,b)=>a.d-b.d)
  .map(p=>p.id)

 let down=null
 canvas.onpointerdown=e=>{
  canvas.setPointerCapture(e.pointerId)
  const [x,y]=coord(e)
  down=[x,y,tx,ty,x,y]
  tooltip(-1)
 }
 canvas.onpointermove=e=>{
  const [x,y]=coord(e)
  if(down){
   if(viewMode==='globe'){
    ensureGlobe().rotate(x-down[4],y-down[5])
    down[4]=x;down[5]=y
   }else{
    tx=clamp(down[2]+x-down[0],-w*k*.48,w*k*.48)
    ty=clamp(down[3]+y-down[1],-h*k*.48,h*k*.48)
    draw()
   }
  }else{
   tooltip(around(x,y,viewMode==='globe'?13:11)[0]??-1)
   if(viewMode==='flat')draw()
  }
 }
 canvas.onpointerleave=()=>{tooltip(-1);if(viewMode==='flat')draw()}
 canvas.onpointercancel=()=>down=null
 canvas.onpointerup=e=>{
  if(!down)return
  let [x,y]=coord(e),tap=Math.hypot(down[0]-x,down[1]-y)<5;down=null
  if(!tap)return
  near=around(x,y,e.pointerType==='touch'?17:12)
  if(near.length===1){let id=near[0];near=[];toggle(id);tooltip(id)}
  else if(near.length){filter('near');if(innerWidth<=760)$('listTitle').scrollIntoView({behavior:'smooth',block:'center'})}
  else filter('all')
  draw()
 }

 function focusSite(id){
  if(viewMode==='globe'&&sites[id]){
   ensureGlobe().focus(sites[id].lat,sites[id].lon)
  }
 }

 function toggle(id){
  const i=ids.indexOf(id)
  if(i>=0)ids.splice(i,1)
  else if(ids.length<6){ids.push(id);focusSite(id)}
  else return flash('已选满六处记忆地标，请先移除一站。')
  update()
 }
 function filter(v){tooltip(-1);$('library').scrollTop=0;mode=v;if(v!=='near'){near=[];$('sourceKind').value=''}$('search').value='';list();draw()}
 for(let key of ['all','chosen','real'])$(key).onclick=()=>filter(key)
 $('sourceKind').onchange=()=>{near=[];if(mode==='near')mode='all';tooltip(-1);list();draw()}
 $('search').oninput=()=>{if(mode==='near')mode='all';near=[];list();draw()}
 function list(){
  const q=$('search').value.toLowerCase().trim()
  const entries=(mode==='near'?near:mode==='chosen'?ids:sites.map(a=>a.id)).map(i=>sites[i]).filter(a=>allowed(a)&&(a.n+a.c+a.en).toLowerCase().includes(q))
  for(let key of ['all','chosen','real'])$(key).classList.toggle('on',key===mode)
  $('listTitle').textContent=mode==='near'?'附近的建筑':'建筑名录'
  $('total').textContent=entries.length
  let lib=$('library'),scroll=lib.scrollTop
  lib.replaceChildren()
  for(let s of entries){
   const b=document.createElement('button'),i=ids.indexOf(s.id)
   b.dataset.id=s.id;b.className=i>=0?'picked':''
   b.innerHTML='<img loading=lazy alt="" src="'+photo(s.id)+'"><div class="list-text"><b>'+s.n+'</b><span class="tiny">'+s.c+' · '+type(s)+'</span></div><em>'+(i>=0?'✓':'＋')+'</em>'
   b.onclick=()=>{tooltip(-1);toggle(s.id)}
   b.onpointerenter=()=>{focusSite(s.id);tooltip(s.id);if(viewMode==='flat')draw()}
   b.onpointerleave=()=>{tooltip(-1);if(viewMode==='flat')draw()}
   b.onfocus=b.onpointerenter;b.onblur=b.onpointerleave;lib.append(b)
  }
  if(!entries.length)lib.textContent=mode==='chosen'?'在地球或名录中选择地点。':'没有匹配的建筑。'
  lib.scrollTop=scroll
 }
 function update(){
  $('count').textContent=num(ids.length)+' / 06';$('send').disabled=ids.length!==6
  $('help').textContent=ids.length===6?'六座殿堂已齐 · 可封存为记忆宫殿':'按顺序入选 · 点击下方移除'
  $('slots').replaceChildren()
  for(let i=0;i<6;i++){
   const id=ids[i],b=document.createElement('button')
   b.className='slot'+(id!=null?' ink':'');b.disabled=id==null
   b.innerHTML='<span>'+(id!=null?'×':'')+'</span><small>'+num(i+1)+' '+roles[i]+'</small><b>'+(sites[id]?.n||'待选择')+'</b>'
   b.onclick=()=>toggle(id);$('slots').append(b)
  }
  list();draw();refresh(ids.slice())
 }

 function applyPreset(listIds,name,fMode='all'){
  ids=listIds.slice()
  if($('cubeName'))$('cubeName').value=name
  filter(fMode)
  if(ids.length)focusSite(ids[0])
  update()
 }

 $('clear').onclick=()=>{ids=[];if($('cubeName'))$('cubeName').value='';filter('all');update()}
 $('shanghaiPreset').onclick=()=>applyPreset(SHANGHAI.ids,SHANGHAI.name)
 $('nycPreset').onclick=()=>applyPreset([136,135,77,139,137,138],'纽约 · 镜像宫殿')
 $('parisPreset').onclick=()=>applyPreset([109,116,110,114,119,112],'巴黎测绘宫殿')
 $('classic').onclick=()=>applyPreset([7,21,95,14,81,13],'世界奇观宫殿','real')
 $('example').onclick=()=>applyPreset(preset,'古桥与丝路宫殿')
 $('send').onclick=()=>{if(ids.length===6)done(ids.slice(),$('cubeName')?.value.trim()||'')}
 new ResizeObserver(resize).observe(canvas)
 list()
 setViewMode('globe')
 resize()
 return {
  open(){resize();update();if(viewMode==='globe')startLoop()},
  close(){stopLoop()},
  get:()=>ids.slice(),
  set(a,name=''){ids=a.slice(0,6);if($('cubeName'))$('cubeName').value=name;update()},
  setViewMode
 }
}
