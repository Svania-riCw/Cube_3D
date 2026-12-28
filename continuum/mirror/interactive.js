import {city,reflect} from './world.js'
import {$,clamp,pi} from '../core.js'
import sites from '../atlas/catalog.json'

export function openMirror(ids,onClose){
 const modal=$('mirrorRoom'),canvas=$('cityView'),g=canvas.getContext('2d')
 const hall=city(ids,true)
 const play=$('flyCity'),slider=$('bendCity')
 let t=0,roll=0,last=0,lastPaint=0,run=!matchMedia('(prefers-reduced-motion: reduce)').matches,drag,dirty=true,closed=false,frame
 const prev=document.activeElement
 modal.showModal()
 $('cityNames').textContent=ids.map(id=>sites[id].n).join('  ·  ')
 slider.value=90
 function update(){play.textContent=run?'暂停穿行':'继续穿行';dirty=true}
 play.onclick=()=>{run=!run;update()}
 slider.oninput=()=>{dirty=true}
 $('spinCity').onclick=()=>{roll+=pi/2;dirty=true}
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=e}
 canvas.onpointermove=e=>{
  if(e.pointerId!==drag?.pointerId)return
  roll+=(e.clientX-drag.clientX)*.008
  t+=(e.clientY-drag.clientY)*.013
  drag=e;dirty=true
 }
 canvas.onlostpointercapture=()=>{drag=null}
 canvas.onwheel=e=>{e.preventDefault();t+=e.deltaY*.003;dirty=true}
 $('exitCity').onclick=()=>modal.close()
 modal.onclose=()=>{
  closed=true;cancelAnimationFrame(frame);hall.dispose()
  canvas.onwheel=canvas.onpointermove=canvas.onpointerdown=canvas.onlostpointercapture=null
  play.onclick=slider.oninput=$('spinCity').onclick=$('exitCity').onclick=modal.onclose=null
  prev?.focus();onClose()
 }
 let shown=0
 function draw(now){
  if(closed)return
  frame=requestAnimationFrame(draw)
  const dt=Math.min(.16,(now-last)/1000);last=now
  if(run&&!drag){t+=dt*.95;dirty=true}
  const w=innerWidth,h=innerHeight
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;dirty=true}
  if(Math.abs(roll-shown)>.0005){shown+=(roll-shown)*Math.min(1,dt*6);dirty=true}
  if(document.hidden||!dirty||now-lastPaint<32)return
  const sky=g.createRadialGradient(w/2,h/2,0,w/2,h/2,Math.max(w,h)*.6)
  for(const [v,c] of [[0,'#fffadc'],[.1,'#dbb278'],[.32,'#346578'],[1,'#0a182e']])sky.addColorStop(v,c)
  g.fillStyle=sky;g.fillRect(0,0,w,h)
  const s=Math.min(1,1440/w,900/h)
  reflect(g,hall.draw(w*s,h*s,t,shown+t*.16,+slider.value/90,3.1,66),w,h)
  const light=g.createRadialGradient(w/2,h/2,0,w/2,h/2,Math.min(w,h)*.5)
  light.addColorStop(0,'#ffedbce6');light.addColorStop(.24,'#fbe3b138');light.addColorStop(.64,'#05132100');light.addColorStop(1,'#06142b55')
  g.fillStyle=light;g.fillRect(0,0,w,h)
  dirty=false;lastPaint=now
 }
 update();frame=requestAnimationFrame(draw)
}
