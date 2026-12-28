import {SHANGHAI} from './vault.js'
import sites from './atlas/catalog.json'
import land from '../postmark/land.json'
import {$,blob,bytes,preset,order,faces} from './core.js'
export function setupMap(refresh,done,flash){
 const canvas=$('geo'),ctx=canvas.getContext('2d'),pi=Math.PI,num=i=>String(i).padStart(2,'0'),roles=order.map(f=>faces[f]+' 面')
 const pics=new Map(),photo=id=>{
  if(!pics.has(id))pics.set(id,blob(bytes('shot'+id),'image/jpeg'))
  return pics.get(id)
 }
 const type=s=>s.kind==='designed'?'地图建模':s.kind==='laser'?'激光点云':s.kind==='mvs'?'摄影测量':s.views>1?'多图推断':'单图推断'
 const colors={designed:'#bc3636',mvs:'#e66e2a',laser:'#8f499f',inferred:'#126487'}
 const allowed=s=>(mode!=='real'||s.id<100)&&(mode!=='chosen'||ids.includes(s.id))&&(!$('sourceKind').value||s.kind===$('sourceKind').value)
 $('legend').textContent='◆ 摄影测量 15　■ 激光 38　● 推断 87　■ 地图建模 7'
 let ids=[],mode='all',near=[],hover=-1
const clamp=(x,l,h)=>Math.max(l,Math.min(x,h))
const project=(lon,lat)=>[lon*Math.cos(lat*pi/340)**.72,9-lat*1.12]
const world=new Path2D(),grid=new Path2D()
for(const ring of land){ring.forEach(([x,y],i)=>world[i?'lineTo':'moveTo'](...project(x,y)));world.closePath()}
for(let x=-180;x<=180;x+=30)for(let y=-60;y<=84;y+=2)grid[y===-60?'moveTo':'lineTo'](...project(x,y))
for(let y=-60;y<=80;y+=20){grid.moveTo(...project(-180,y));grid.lineTo(...project(180,y))}
let w,h,scale=1,k=1,tx=0,ty=0,dpr,points=[]
function resize(){
 if($('map').hidden||!canvas.clientWidth)return
 w=canvas.clientWidth;h=canvas.clientHeight;dpr=Math.min(devicePixelRatio,2)
 canvas.width=w*dpr;canvas.height=h*dpr
 scale=Math.min((w-15)/360,(h-35)/170)
 draw()
 if(ids.length&&$('map').offsetWidth)refresh(ids.slice())
}
function draw(){
 if(!w)return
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
  const kind=sites[id].kind;g.save();g.translate(x,y);g.fillStyle=colors[kind]
  if(hot){g.beginPath();g.arc(0,0,hot?12:9,0,pi*2);g.fillStyle=hot?'#f1bd7842':'#f1bd7824';g.fill();g.fillStyle='#ed7834'}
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
function zoom(next,x=w/2,y=(h-18)/2){
 const r=clamp(next,1,1024)/k
 k*=r;tx=clamp((x-w/2)*(1-r)+tx*r,-w*(k-1)*.5,w*(k-1)*.5)
 ty=clamp((y-(h-18)/2)*(1-r)+ty*r,-h*(k-1)*.5,h*(k-1)*.5)
 tooltip(-1);draw()
}
$('fit').onclick=()=>{tx=ty=0;k=1;filter('all');resize()}
$('plus').onclick=()=>zoom(k*1.75);$('minus').onclick=()=>zoom(k/1.75)
const coord=e=>{const r=canvas.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]}
canvas.onwheel=e=>{e.preventDefault();zoom(k*Math.exp(-e.deltaY*.0016),...coord(e))}
function tooltip(id){
 hover=id
 const t=$('tooltip');t.hidden=id===-1
 if(id!==-1){
  const a=sites[id],[x,y]=points[id]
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
const around=(x,y,r)=>points.map(([a,b],id)=>({id,d:Math.hypot(a-x,b-y)})).filter(p=>p.d<r&&allowed(sites[p.id])).sort((a,b)=>a.d-b.d).map(p=>p.id)
let down
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);down=[...coord(e),tx,ty];tooltip(-1)}
canvas.onpointermove=e=>{
 const [x,y]=coord(e)
 if(down){tx=clamp(down[2]+x-down[0],-w*k*.48,w*k*.48);ty=clamp(down[3]+y-down[1],-h*k*.48,h*k*.48)}
 else tooltip(around(x,y,11)[0]??-1)
 draw()
}
canvas.onpointerleave=()=>{tooltip(-1);draw()};canvas.onpointercancel=()=>down=null
canvas.onpointerup=e=>{
 if(!down)return
 let [x,y]=coord(e),tap=Math.hypot(down[0]-x,down[1]-y)<5;down=null
 if(!tap)return
 near=around(x,y,e.pointerType==='touch'?16:10)
 if(near.length===1){let id=near[0];near=[];toggle(id);tooltip(id)}
 else if(near.length){filter('near');if(innerWidth<=760)$('listTitle').scrollIntoView({behavior:'smooth',block:'center'})}
 else filter('all')
 draw()
}
function toggle(id){
 const i=ids.indexOf(id)
 if(i>=0)ids.splice(i,1)
 else if(ids.length<6)ids.push(id)
 else return flash('已选满六处，请先移除一站。')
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
  b.onpointerenter=()=>{tooltip(s.id);draw()}
  b.onpointerleave=()=>{tooltip(-1);draw()}
  b.onfocus=b.onpointerenter;b.onblur=b.onpointerleave;lib.append(b)
 }
 if(!entries.length)lib.textContent=mode==='chosen'?'在地图或名录中选择地点。':'没有匹配的建筑。'
 lib.scrollTop=scroll
}
function update(){
 $('count').textContent=num(ids.length)+' / 06';$('send').disabled=ids.length!==6
 $('help').textContent=ids.length===6?'六站已齐 · 可装入魔方':'按顺序入选 · 点击下方移除'
 $('slots').replaceChildren()
 for(let i=0;i<6;i++){
  const id=ids[i],b=document.createElement('button')
  b.className='slot'+(id!=null?' ink':'');b.disabled=id==null
  b.innerHTML='<span>'+(id!=null?'×':'')+'</span><small>'+num(i+1)+' '+roles[i]+'</small><b>'+(sites[id]?.n||'待选择')+'</b>'
  b.onclick=()=>toggle(id);$('slots').append(b)
 }
 list();draw();refresh(ids.slice())
}
$('clear').onclick=()=>{ids=[];if($('cubeName'))$('cubeName').value='';filter('all');update()}
 $('shanghaiPreset').onclick=()=>{ids=SHANGHAI.ids.slice();$('cubeName').value=SHANGHAI.name;filter('all');update()}
 $('nycPreset').onclick=()=>{ids=[136,135,77,139,137,138];if($('cubeName'))$('cubeName').value='纽约 · 镜像空间';filter('all');update()}
 $('parisPreset').onclick=()=>{ids=[109,116,110,114,119,112];if($('cubeName'))$('cubeName').value='巴黎测绘';filter('all');update()}
 $('classic').onclick=()=>{ids=[7,21,95,14,81,13];if($('cubeName'))$('cubeName').value='世界奇观精选';filter('real');update()}
 $('example').onclick=()=>{ids=preset.slice();if($('cubeName'))$('cubeName').value='古桥与丝路';filter('all');update()}
 $('send').onclick=()=>{if(ids.length===6)done(ids.slice(),$('cubeName')?.value.trim()||'')}
 new ResizeObserver(resize).observe(canvas)
 list();resize()
 return {open(){resize();update()},get:()=>ids.slice(),set(a,name=''){ids=a.slice(0,6);if($('cubeName'))$('cubeName').value=name;update()}}
}
