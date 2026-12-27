import sites from './sites.json'
import land from './land.json'
import {makeViewer,stamp,secret} from './viewer.js'
const $=id=>document.getElementById(id), canvas=$('geo'),ctx=canvas.getContext('2d'),pi=Math.PI
const num=n=>String(n).padStart(2,'0'),roles=['启程','跨越','相遇','仰望','回首','归家']
const demo=[3,2,1,4,5,0], lines=sites.map(a=>a.t)
let ids=[],mode='all',near=[],hover=-1,chapter=0,viewer,notice,loadId=0
const trial=JSON.parse($('trail').textContent)
const sample=()=>ids.join()==demo.join()
function flash(s){$('feedback').textContent=s;$('feedback').hidden=false;clearTimeout(notice);notice=setTimeout(()=>$('feedback').hidden=true,2400)}
const clamp=(x,l,h)=>Math.max(l,Math.min(x,h))
const project=(lon,lat)=>[lon*Math.cos(lat*pi/340)**.72,9-lat*1.12]
const world=new Path2D(),grid=new Path2D()
for(const ring of land){ring.forEach(([x,y],i)=>world[i?'lineTo':'moveTo'](...project(x,y)));world.closePath()}
for(let x=-180;x<=180;x+=30)for(let y=-60;y<=84;y+=2)grid[y===-60?'moveTo':'lineTo'](...project(x,y))
for(let y=-60;y<=80;y+=20){grid.moveTo(...project(-180,y));grid.lineTo(...project(180,y))}
let w,h,scale=1,k=1,tx=0,ty=0,dpr,points=[]
function resize(){
 if($('map').hidden)return
 w=canvas.clientWidth;h=canvas.clientHeight;dpr=Math.min(devicePixelRatio,2)
 canvas.width=w*dpr;canvas.height=h*dpr
 scale=Math.min((w-15)/360,(h-35)/170)
 draw()
}
function draw(){
 if(!w)return
 let g=ctx,z=scale*k,cx=w/2+tx,cy=(h-18)/2+ty
 g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,w,h)
 g.save();g.translate(cx,cy);g.scale(z,z)
 g.strokeStyle='#63776b25';g.lineWidth=.65/z;g.stroke(grid)
 g.fillStyle='#c9d5c7';g.fill(world);g.strokeStyle='#90a69b';g.lineWidth=.65/z;g.stroke(world);g.restore()
 points=sites.map(s=>{let [x,y]=project(s.lon,s.lat);return [cx+x*z,cy+y*z]})
 g.strokeStyle='#b34e37';g.lineWidth=1.35;g.setLineDash([4,4]);g.beginPath()
 ids.forEach((id,i)=>{let [x,y]=points[id];if(i===0)g.moveTo(x,y);else{let [a,b]=points[ids[i-1]];g.quadraticCurveTo((x+a)/2,(y+b)/2-Math.min(70,Math.abs(a-x)*.19),x,y)}})
 g.stroke();g.setLineDash([])
 for(let id=99;id>=0;id--){
  const [x,y]=points[id],hot=id===hover||near.includes(id)
  if(x< -20||y< -20||x>w+20||y>h+20)continue
  g.save();g.translate(x,y);g.fillStyle=hot?'#cb6338':id<6?'#ae402b':'#23594e'
  if(hot||id<6){g.beginPath();g.arc(0,0,hot?12:9,0,pi*2);g.fillStyle=hot?'#ac452f42':'#ac452f24';g.fill();g.fillStyle='#ae402b'}
  g.beginPath();if(id<6){g.rotate(pi/4);g.rect(-4.1,-4.1,8.2,8.2)}else g.arc(0,0,hot?5:w<600?3:3.7,0,pi*2)
  g.fill();g.strokeStyle='#f6f2e9';g.lineWidth=1;g.stroke();g.restore()
 }
 const placed=[]
 ids.forEach((id,i)=>{
  let [x,y]=points[id],X=x,Y=y
  for(let n=0;n<20&&placed.some(([u,v])=>Math.hypot(u-X,v-Y)<22);n++){
   X=x+Math.cos(2.4*n)*(24+Math.floor(n/6)*22);Y=y+Math.sin(2.4*n)*(24+Math.floor(n/6)*22)
  }
  placed.push([X,Y]);g.beginPath();g.moveTo(x,y);g.lineTo(X,Y);g.stroke()
  g.beginPath();g.arc(X,Y,10,0,pi*2);g.fillStyle='#a7432b';g.fill();g.strokeStyle='#fff8e8';g.stroke()
  g.fillStyle='#fff8e8';g.font='bold 12px Arial';g.textAlign='center';g.fillText(i+1,X,Y+4);g.strokeStyle='#b34e37'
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
  t.textContent=a.n+' · '+a.c
  t.style.left=clamp(x+10,0,w-t.offsetWidth)+'px'
  t.style.top=clamp(y-41,1,h-t.offsetHeight)+'px'
 }
}
const around=(x,y,r)=>points.map(([a,b],id)=>({id,d:Math.hypot(a-x,b-y)})).filter(p=>p.d<r).sort((a,b)=>a.d-b.d).map(p=>p.id)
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
function filter(v){$('library').scrollTop=0;mode=v;if(v!=='near')near=[];$('search').value='';list();draw()}
for(let key of ['all','chosen','real'])$(key).onclick=()=>filter(key)
$('search').oninput=()=>{mode='all';near=[];list();draw()}
function list(){
 const q=$('search').value.toLowerCase().trim()
 const entries=(mode==='near'?near:mode==='chosen'?ids:sites.map(a=>a.id)).map(i=>sites[i]).filter(a=>(mode!=='real'||a.id<6)&&(a.n+a.c+a.en).toLowerCase().includes(q))
 for(let key of ['all','chosen','real'])$(key).classList.toggle('on',key===mode)
 $('listTitle').textContent=mode==='near'?'附近的建筑':'建筑名录'
 $('total').textContent=entries.length
 let lib=$('library'),scroll=lib.scrollTop
 lib.replaceChildren()
 for(let s of entries){
  const b=document.createElement('button'),i=ids.indexOf(s.id)
  b.dataset.id=s.id;b.className=i>=0?'picked':''
  b.innerHTML='<small class="'+(s.id<6?'red':'hint')+'">'+num(s.id+1)+'</small><div class="list-text"><b>'+s.n+'</b><span class="tiny">'+s.c+(s.id<6?'　◆ 实景':'')+'</span></div><em>'+(i>=0?'✓':'＋')+'</em>'
  b.onclick=()=>toggle(s.id)
  b.onpointerenter=()=>{tooltip(s.id);draw()}
  b.onpointerleave=()=>{tooltip(-1);draw()}
  lib.append(b)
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
 list();draw()
}
$('clear').onclick=()=>{ids=[];filter('all');update()}
$('example').onclick=()=>{ids=demo.slice();update();enter()}
$('send').onclick=enter
$('back').onclick=()=>{
 loadId++;viewer?.dispose();viewer=null
 $('stage').replaceChildren();$('map').hidden=$('send').hidden=$('example').hidden=false
 $('cube').hidden=$('back').hidden=true;tooltip(-1);filter('all');resize();window.scrollTo(0,0)
}
function show(i,focus=true){
 chapter=i;let s=sites[ids[i]]
 $('place').textContent=s.c+' · '+roles[i];$('line').value=lines[s.id];$('source').href=s.url
 Array.from($('chapters').children).forEach((b,j)=>b.classList.toggle('on',i===j))
 if(focus)viewer?.focus(i)
}
$('line').oninput=()=>lines[ids[chapter]]=$('line').value
async function enter(){
 let run=++loadId;$('reply').hidden=true
 $('map').hidden=$('send').hidden=$('example').hidden=true
 $('cube').hidden=$('back').hidden=false;window.scrollTo(0,0)
 $('opening').textContent='如果有一天你忘了来时的路，试着把这六枚邮戳拼回去。'
 $('chapters').replaceChildren()
 ids.forEach((id,i)=>{
  let b=document.createElement('button')
  b.innerHTML='<span>'+(id<6?'实景':'邮戳')+'</span><small>'+num(i+1)+'</small>'+sites[id].n
  b.onclick=()=>show(i);$('chapters').append(b)
 })
 show(0,false)
 $('stageNote').textContent='正在装入六面…'
 const buttons=Array.from($('actions').children);buttons.forEach(b=>b.disabled=true)
 try{
  let v=await makeViewer(ids.map(i=>sites[i]),trial,sample())
  if(run!==loadId){v.dispose();return}
  viewer=v;v.start()
 }catch(e){console.error(e);$('stageNote').textContent='无法启动 3D 视图。请开启 WebGL 2，仍可改写和保存信笺。'}
}
$('save').onclick=()=>{
 let c=document.createElement('canvas');c.width=1500;c.height=2200
 let g=c.getContext('2d');g.fillStyle='#f8f3e7';g.fillRect(0,0,c.width,c.height)
 function text(t,x,y,style,color='#203f39'){g.font=style;g.fillStyle=color;g.fillText(t,x,y)}
 text('S I X   P O S T M A R K S      /      0 1   —   0 6',110,116,'bold 26px Arial','#a3442e')
 text('写给未来的我',104,236,'bold 88px serif')
 text($('opening').textContent,110,324,'36px serif')
 ids.forEach((id,i)=>{
  let y=387+i*264,a=sites[id]
  g.drawImage(stamp(a,i),105,y,222,222)
  text(num(i+1)+'    '+a.n+'   /   '+a.c,382,y+47,'bold 34px serif','#a3442e')
  let s='',j=0;g.font='35px serif'
  for(let ch of lines[id]){if(ch==='\n')ch='　';if(g.measureText(s+ch).width>985){text(s,382,y+107+j*49,'35px serif');j++;s=''}s+=ch}
  text(s,382,y+107+j*49,'35px serif')
 })
 text('给十年后的你　／　'+secret.join(' ')+'。',110,2057,'bold 46px serif','#a3442e')
 text('寄往第六面     /     SIX POSTMARKS                                          NATURAL EARTH    ·    UNESCO    ·    FUNES.WORLD',110,2145,'21px sans-serif')
 const link=document.createElement('a');link.href=c.toDataURL();link.download='寄往第六面.png';link.click()
}
window.onresize=()=>{resize();viewer?.resize()}
update();resize()
new ResizeObserver(resize).observe(canvas)
