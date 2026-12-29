import {record,order,names,eventAt,drawScene,loadFrames,timeline} from './vlm_scene.js'
import {drawResults} from './vlm_results.js'
const $=id=>document.getElementById(id)
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms))
const positions=record.history.map(h=>h.t)
const clock=k=>k<75?4.7*k/75:k===75?4.7:k<151?6.55+(k-76)*4/75:10.55
async function api(action,token='',body=null){
 const r=await fetch('/api/vlm/'+action,{method:'POST',headers:{'X-Cube-View':'spatial','X-Session':token},
  body,keepalive:action==='stop',signal:AbortSignal.timeout(15000)})
 if(!r.ok)throw Error('服务连接异常，请先检查项目端口。')
 const data=await r.json()
 if(data.error)throw Error(data.error)
 return data
}
export function setupVlm(use){
 const preferQwen=new URLSearchParams(location.search).get('memory')==='1'
 let independent=preferQwen,enabled=false
 const direct=$('vlmDirect')
 const dlg=$('vlmLab'),canvas=$('vlmScene'),note=$('vlmNote'),play=$('vlmPlay'),bar=$('vlmSeek')
 const summary=$('vlmSummary')
 const camera=$('vlmCam'),bring=$('vlmBring'),controls=$('vlmControls')
 let images,loading,raf,version=0,media,session='',result=null,live=false
 function pause(){
  cancelAnimationFrame(raf);raf=0
  play.textContent=+bar.value===151?'重播':'继续'
 }
 function paint(k){
  bar.value=k
  drawScene(canvas,images[k],k)
  const e=eventAt(k)
  result=k===151?record:null;bring.disabled=!result
  $('vlmPrev').disabled=k===0;$('vlmNext').disabled=k===151
  note.textContent=k===0?'第一轮 · 空白记忆，已读出 0 格。':result?'第二轮结束，54 格与仿真真值一致。可带入第 02 章回放 '+record.moves.length+' 步解法。':
   k===75?'第一轮还缺蓝色面。系统请求补看后，会把第二轮证据写回同一份记忆。':
   (k<76?'第一':'第二')+'轮 · 当前估计为'+names[e.face]+'色中心面，面内旋转 '+e.roll*90+'°。已读出 '+(54-e.board.split('?').length+1)+' 格。'
 }
 function seek(k){paint(k);pause()}
 function run(){
  pause()
  const start=performance.now()+([0,151].includes(+bar.value)?700:0)-1000*clock(+bar.value===151?0:+bar.value)
  play.textContent='暂停'
  function tick(now){
   const t=Math.max(0,(now-start)/1000),k=timeline(t)
   if(+bar.value!==k)paint(k)
   if(k===151)pause()
   else raf=requestAnimationFrame(tick)
  }
  raf=requestAnimationFrame(tick)
 }
 function release(){
  version++;pause()
  media?.getTracks().forEach(track=>track.stop());media=null
  if(session)api('stop',session).catch(()=>{})
  session=''
 }
 function replay(){
  release();live=false;controls.hidden=false;camera.textContent=independent?'Qwen 独立试拍':'常规试拍'
  direct.hidden=enabled&&independent
  $('yoloFootage').hidden=$('vlmFootage').hidden=false
  summary.hidden=false;summary.textContent='精选实拍';summary.setAttribute('aria-pressed','false')
  $('vlmAsk').disabled=false;seek(0);run()
 }
 summary.onclick=()=>{
  if(live||!images)return
  if(controls.hidden){replay();return}
  pause();controls.hidden=true;result=null;bring.disabled=true
  summary.textContent='返回仿真';summary.setAttribute('aria-pressed','true')
  drawResults(canvas)
  note.textContent='10 段精选录像中，7 段直接读对，3 段经规则纠错，最终均与参考状态一致。01 参与过模型选择。图中为录像进度，现场表现仍需独立盲测。'
 }
 play.onclick=()=>raf?pause():run()
 bar.oninput=()=>seek(+bar.value)
 $('vlmNext').onclick=()=>seek(positions.find(v=>v>+bar.value)??151)
 $('vlmPrev').onclick=()=>seek(positions.findLast(v=>v<+bar.value)??0)
 $('vlmAsk').onclick=()=>seek(75)
 $('vlmClose').onclick=()=>dlg.close()
 dlg.onclose=release
 window.addEventListener('pagehide',release)
 bring.onclick=()=>{
  if(!result)return
  dlg.close()
  use(result.state,[...result.moves],live?(result.source==='spatial54'?'VLM 空间确认':'相机多帧确认'):'VLM 仿真回放')
 }
 async function start(){
  release();const id=version
  $('yoloFootage').hidden=$('vlmFootage').hidden=true
  direct.hidden=true;summary.hidden=true;controls.hidden=true;live=true;result=null;bring.disabled=true
  camera.textContent='返回回放';$('vlmAsk').disabled=true
  const video=document.createElement('video'),snap=document.createElement('canvas')
  video.muted=video.playsInline=true;snap.width=snap.height=480
  const ctx=snap.getContext('2d')
  note.textContent='正在连接空间模型，首次加载需要稍候。'
  const empty={engine:independent?'QWEN3-VL':'CPU',board:'?'.repeat(54),face:-1,label:'等待取景',stage:'等待观测',guide:'请保持各层不动，只翻转整颗魔方。'}
  drawScene(canvas,null,0,empty)
  try{
   if(!navigator.mediaDevices?.getUserMedia)throw Error('请使用支持摄像头的本机浏览器。')
   let hello
   while(id===version){
    hello=await api(independent?'start-token':'start')
    if(hello.ready)break
    if(independent)note.textContent='正在加载 Qwen 视觉编码器，首次启动约需一分钟。'
    await sleep(900)
   }
   if(id!==version){if(hello?.session)api('stop',hello.session).catch(()=>{});return}
   session=hello.session
   note.textContent='请允许摄像头权限。只传输画面供本次推理，关闭后停止。'
   const stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720}},audio:false})
   if(id!==version){stream.getTracks().forEach(t=>t.stop());return}
   media=stream;video.srcObject=stream;await video.play()
   if(independent){
    const scale=Math.min(1,640/Math.max(video.videoWidth,video.videoHeight))
    snap.width=Math.round(video.videoWidth*scale)
    snap.height=Math.round(video.videoHeight*scale)
   }
   let missed=0,batch=1
   const queue=[]
   async function capture(){
    const size=Math.min(video.videoWidth,video.videoHeight)
    if(independent)ctx.drawImage(video,0,0,snap.width,snap.height)
    else ctx.drawImage(video,(video.videoWidth-size)/2,(video.videoHeight-size)/2,size,size,0,0,480,480)
    return await new Promise(ok=>snap.toBlob(ok,'image/jpeg',.85))
   }
   async function collect(){
    while(id===version){
     const t=performance.now(),image=await capture()
     if(image&&id===version){
      queue.push(image)
      while(queue.length>batch||queue.length>1&&queue.reduce((s,b)=>s+b.size,0)>511*1024)queue.shift()
     }
     await sleep(Math.max(5,1000/14-(performance.now()-t)))
    }
   }
   if(independent)collect().catch(()=>{if(id===version){release();note.textContent='摄像头取帧失败，请重新试拍。'}})
   while(id===version){
    if(independent&&!queue.length){await sleep(10);continue}
    let body
    if(independent){
     const frames=queue.splice(0)
     if(frames.length===1)body=frames[0]
     else{
      const tail=new DataView(new ArrayBuffer(4*frames.length+5))
      frames.forEach((frame,i)=>tail.setUint32(4*i,frame.size,true))
      tail.setUint8(4*frames.length,frames.length)
      tail.setUint32(4*frames.length+1,0x51425552)
      body=new Blob([...frames,tail])
     }
    }else body=await capture()
    if(id!==version)return
    let r
    try{
     r=await api('frame',session,body)
     missed=0
    }catch(err){
     if(id!==version)return
     if(!['TypeError','TimeoutError','AbortError'].includes(err.name)||++missed>2)throw err
     // The server may already have incorporated this view. Keep the session
     // but sample a fresh frame so the same view does not get a second vote.
     note.textContent='画面传输暂时中断，保留本局记忆，正在重连（'+missed+'/2）…'
     await sleep(500*missed)
     continue
    }
    if(id!==version)return
    const s=r.spatial
    if(independent)batch=Math.min(6,s.batch||1)
    result=r.solution;bring.disabled=!result
    const source=result?.source==='spatial54'?'VLM 空间确认':'相机多帧确认'
    const label=result?source:s.errors?'空间模型异常':s.busy?'空间模型分析中':'已分析 '+s.views+' 个视角'
    const stage=result?'解法核验通过':r.memoryBoard?'空间记忆':'相机预览'
    drawScene(canvas,snap,0,{engine:independent?'QWEN3-VL':'CPU',face:order.indexOf(r.target||'-'),label,stage,board:result?.state||r.memoryBoard||r.board,
       guide:r.guide,done:!!result})
    note.textContent=k===0?'第一轮 · 空白记忆，已读出 0 格。':result?source+'，共 '+result.moves.length+' 步。可带入第 02 章。':
      stage+' · '+r.guide+'  已分析 '+s.windows+(independent?' 帧。':' 个窗口。')+(s.errors?'空间分析异常，当前仅使用相机投票。':'')
    if(result){release();break}
    if(!independent)await sleep(35)
   }
  }catch(err){
   if(id!==version)return
   release()
   note.textContent=err.name==='NotAllowedError'?'摄像头权限未开启，请在浏览器中允许访问。':
    err.name==='NotFoundError'?'没有找到可用摄像头。':err.name==='TimeoutError'?'连接超时，请检查项目端口再重试。':err.message
  }
 }
 camera.onclick=()=>live?replay():start()
 direct.onclick=()=>{
  if(!enabled){
   window.open('http://127.0.0.1:8876/cube?memory=1#vlm','_blank','noopener,noreferrer')
   return
  }
  independent=true
  $('vlmTitle').textContent='Qwen · 独立六面识别'
  $('vlmIntake').hidden=true
  start()
 }
 return async mode=>{
  independent=preferQwen||mode==='qwen'
  $('vlmTitle').textContent=independent?'Qwen · 独立六面识别':'VLM · 翻过一面，记住一面'
  direct.hidden=true
  $('vlmIntake').hidden=true
  dlg.showModal()
  note.textContent='正在载入推理回放…'
  camera.disabled=true
  loading??=loadFrames()
  images=await loading
  if(!dlg.open)return
  replay()
  direct.hidden=true
  enabled=location.protocol!=='file:'&&location.pathname!=='/exhibit'&&
    await fetch('/api/health',{signal:AbortSignal.timeout(5000)}).then(r=>r.json()).then(d=>d.spatial).catch(()=>false)
  if(!dlg.open)return
  camera.hidden=!enabled;camera.disabled=!enabled
  direct.hidden=enabled&&independent
  if(enabled){
   $('vlmIntake').hidden=!independent
   $('vlmIntake').href='/cube#vlm'
   $('vlmIntake').textContent='常规试拍'
   if(independent)$('vlmTitle').textContent='Qwen · 独立六面识别'
  }
  $('vlmPrivacy').textContent=enabled?'试拍会将画面送到项目服务器推理，不保存录像。':'离线回放可直接观看。「Qwen 独立试拍」需本机 8876 端口已连接模型服务。'
  if(enabled&&independent)$('vlmPrivacy').textContent='不录制。请先打乱，扫描时只翻整颗魔方，按提示逐面停稳。'
  if(mode==='qwen'&&enabled)await start()
  if(location.pathname==='/exhibit'&&sessionStorage.getItem('cubeKey')){
   $('vlmIntake').hidden=false;$('vlmPrivacy').textContent='进入原采集页，选择 Qwen 空间记忆模式。'
  }
 }
}
