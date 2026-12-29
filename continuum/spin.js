// Offline replay of scripts/export_spin_replay.py. Pose uses the whole clip.
import record from './spin_replay.json'
const faces='URFDLB',names=['白','红','绿','黄','橙','蓝']
const palette=['#fffdf3','#db3832','#249d68','#ffd138','#ff822d','#3876d4']
const {frames,history,result}=record
const $=id=>document.getElementById(id)
function trace(event){
 const ctx=$('spinTrace').getContext('2d')
 ctx.setTransform(2,0,0,2,0,0)
 ctx.clearRect(0,0,320,320)
 if(!event)return
 const {quad:q,hidden}=event
 const point=(x,y)=>q[0].map((_,i)=>(1-y)*((1-x)*q[0][i]+x*q[1][i])+y*((1-x)*q[3][i]+x*q[2][i]))
 function line([x,y],[u,v],color,width){
  ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v)
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()
 }
 for(let i=0;i<4;i++){
  line(q[i],q[(i+1)%4],'#fffbe4',1.5)
  const [x,y]=q[i]
  ctx.fillStyle='#173a36';ctx.fillRect(x-4,y-4,8,8)
  ctx.fillStyle='#89ffce';ctx.fillRect(x-2.5,y-2.5,5,5)
 }
 for(const j of hidden){
  const [x,y]=point((j%3+.5)/3,(Math.floor(j/3)+.5)/3)
  for(const d of [-9,9]){
   line([x-9,y-d],[x+9,y+d],'#3b2012',6)
   line([x-9,y-d],[x+9,y+d],'#ffdf69',3)
  }
 }
}
export function setupSpin(use){
 const modal=$('spinLab'),slider=$('spinTime'),play=$('spinPlay'),solve=$('spinSolve')
 const count=frames.length,stops=[0,...history.map(h=>h.t),count]
 slider.max=count
 let timer=0
 const boards=[...faces].map((f,i)=>{
  const face=document.createElement('section'),grid=document.createElement('div'),label=document.createElement('b')
  label.textContent=f+' · '+names[i]
  face.append(grid,label)
  for(let j=0;j<9;j++)grid.append(document.createElement('i'))
  $('spinGrid').append(face)
  return face
 })
 function paint(k){
  const done=k===count
  slider.value=k
  $('spinFrame').src=frames[Math.min(k,count-1)]
  const n=history.findLastIndex(h=>h.t<=k),event=history[n]
  const key=event?.t===k
  trace(key?event:null)
  const state=done?result.state:event?.state??'?'.repeat(54)
  boards.forEach((board,i)=>{
   board.classList.toggle('picked',!done&&event?.f===i)
   Array.from(board.firstChild.children).forEach((el,b)=>{
    el.style.background=palette[faces.indexOf(state[i*9+b])]||'#695441'
   })
  })
  $('spinStamp').textContent=done?'复原核验通过':String(k+1).padStart(3,'0')+' / '+count
  $('spinCount').textContent=done?'54 格已对齐':state.replaceAll('?','').length+' / 54 格'
  $('spinProgress').textContent=done?'棱块、角块与转向检查通过':'关键帧 '+(n+1)+' / '+history.length+'　·　统一朝向'
  $('spinNote').textContent=done?'原始打乱状态已通过 '+result.moves.length+' 步复原验证。可带入第 02 章逐步回放。':
   key?names[event.f]+'色面 · 顺时针 '+event.rot*90+'°'+(event.hidden.length?' · 遮挡 '+event.hidden.length+' 格':''):
   event?'跟踪整颗转动，保留已识别的格子。':'正在定位魔方，等待首个清晰视角。'
  solve.disabled=!done
  $('spinPrev').disabled=k===0
  $('spinNext').disabled=done
  return key
 }
 function stop(){
  clearTimeout(timer);timer=0
  play.textContent=+slider.value===count?'重播':'继续'
 }
 function start(){
  if(+slider.value===count)paint(0)
  play.textContent='暂停'
  function tick(){
   const key=paint(+slider.value+1)
   if(+slider.value===count)stop()
   else timer=setTimeout(tick,key?250:55)
  }
  timer=setTimeout(tick,70)
 }
 function seek(k){paint(k);stop()}
 slider.oninput=()=>seek(+slider.value)
 $('spinPrev').onclick=()=>seek(stops.findLast(t=>t<+slider.value))
 $('spinNext').onclick=()=>seek(stops.find(t=>t>+slider.value))
 play.onclick=()=>timer?stop():start()
 $('spinClose').onclick=()=>modal.close()
 solve.onclick=()=>{modal.close();use(result.state,result.moves)}
 modal.onclose=stop
 return ()=>{stop();paint(0);modal.showModal();start()}
}
