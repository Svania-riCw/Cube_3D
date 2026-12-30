import {setupVlm} from './vlm.js'
import {setupSpin} from './spin.js'
import realCase from './real_case.json'
import {displayCase} from './display.js'
import {openMirror} from './mirror/interactive.js'
import {$,faces,pi,vec,clamp,mix,ease,pic,bytes,blob,sets,select,gallery,setArtDepthEngine,getArtDepthInfo,palette,render,resize,photos,order,rot,ensureSites,setJourney,exportCube,heritage,captureFaces,captureClayFaces,captureGeoFaces,surveyViews,renderThumb} from './core.js'
import {net,drawBlindStep,state,approach,sample,rectified,a100} from './sequence.js'
import {setupMap} from './map.js'
import {SHANGHAI,renameCustomCube,getVault,addCustomCube,removeCustomCube,findVaultCube,siteShot,getCubeThumb,setCubeThumb} from './vault.js'
import {observe,observeDegraded,observeGeometry} from '../journey/observe.js'
import sites from './atlas/catalog.json'
import photoCredits from './atlas/credits.json'
import trials from '../heritage/data/trials.json'

const icons={
 play:'M6 4l13 8-13 8Z',layers:'M2 8l10-5 10 5-10 5ZM2 12l10 5 10-5M2 16l10 5 10-5',
 expand:'M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5',x:'M6 6l12 12M6 18 18 6',prev:'M6 5v14M18 5 8 12l10 7Z',next:'M18 5v14M6 5l10 7-10 7Z',
 orbit:'M3 10C8-5 23 8 21 16S5 20 3 10Zm0 4C4 6 22-1 21 10S1 25 3 14Z',plus:'M4 12h16M12 4v16',minus:'M4 12h16',
 spread:'M3 3h7v7H3ZM14 3h7v7h-7ZM3 14h7v7H3ZM14 14h7v7h-7Z',focus:'M3 9V4h6m6 0h6v5M3 15v5h6m6 0h6v-5M7 12h10m-5-5v10',download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
 scan:'M2 8V3h6m8 0h6v5M2 16v5h6m8 0h6v-5M1 12h22M6 9V7h12v2M6 15v2h12v-2',
 cube:'M12 2 22 7v10l-10 5-10-5V7ZM2 7l10 5 10-5M12 12v10M7 4.5l10 5v10M7 19.5v-10l10-5M2 12l10 5 10-5',
 art:'M2 3h20v18H2ZM2 17l6-7 5 6 3-4 6 6M15 7a1.4 1.4 0 1 0 0 .01',
 arch:'M2 20h20M3 20V8l9-5 9 5v12M7 20v-6a5 5 0 0 1 10 0v6M3 9h18',
 world:'M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0M2 12h20M12 2q-9 10 0 20 9-10 0-20Z'}
const svg=n=>'<svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+icons[n]+'"/></svg>'
for(let b of document.querySelectorAll('[data-icon]'))b.insertAdjacentHTML('afterbegin',svg(b.dataset.icon))

const chapters=[['识别魔方','CAPTURE','scan'],['颜色复原','SOLVE','cube'],['图案盲拼','PATTERN','art'],['立体浮雕','RELIEF','layers'],['建筑重建','REBUILD','arch'],['六面世界','WORLDS','world']]
function button(p,t,fn,css=''){
 let b=document.createElement('button');b.className=css;b.innerHTML=t;b.onclick=fn;p.append(b);return b
}
const tabs=chapters.map(([n,en,i],j)=>button($('chapters'),svg(i)+'<div><small>0'+(j+1)+'　'+en+'</small><b>'+n+'</b></div>',()=>go(j+1)))
const show=(id,v)=>$(id).hidden=!v,txt=(id,v)=>$(id).textContent=v,on=(id,fn)=>$(id).onclick=fn
let timer
function flash(msg){clearTimeout(timer);txt('notify',msg);show('notify',true);timer=setTimeout(()=>show('notify',false),3800)}

const empty=()=>({steps:[],route:[],pos:0,note:''}),sessions=[empty(),null,empty(),empty(),null,empty(),empty()]
sessions[4]=sessions[3]
const modes={bridge:'古桥实拍',edo:'浮世绘',art:'世界名画',photo:'自然摄影'},thumbs={edo:sets.edo[2],bridge:sets.bridge[2],art:await pic('art2'),photo:await pic('photo2')}

let ch=0,s=sessions[0],theme='bridge',depth=1,sub='cube',one=-1,ids=[],papers,customViews=null,customGeo=null,customClay=null,preview=false,finale=false
let activeCubeId=null,activeCubeName=''
// Innovation 2 (Ch03 degradation PK), Innovation 1 (Ch06 clay/3D geo), & Ch04 Zero-Weight Classical 2.5D Depth state
let degBezel=false,degLight=false,artSolver='li_mgc_ecc'
let clayMode=false,geoSolver='geo_only'
let reliefEngine='distill'
let az=.68,el=.47,zoom=1,spin=true,spread=false,dirty=true,playing=false,frac=0,job=null,epoch=0,
 filmOpen=false,loading=false,ready=false,map,viewIndex=0,recordIndex=0

// === Free-Roam 3D Explorer State ===
const roam={
 active:false,
 faceIdx:2,
 siteId:2,
 pos:vec(0,-2.2,0.72),
 yaw:0,
 pitch:-0.22,
 xray:0,
 introP:1,
 startPos:vec(0,-3.6,2.1),
 targetPos:vec(0,-2.2,0.72),
 startPitch:-0.55,
 targetPitch:-0.22,
 archAuto:false,
 archP:0,
 keys:new Set()
}
const xrayLabels=['实景 · Tab','线框剖切 · Tab','空间点云 · Tab']

const canvas=$('orbit'),g=canvas.getContext('2d'),scanner=()=>$('scanner').contentWindow
const sampleMoves=a100.scramble,solved=faces.split('').map(x=>x.repeat(9)).join('')
const colorString=m=>state(m).map(([k])=>faces[k/9|0]).join('')
const inverse=m=>m.slice().reverse().map(t=>t.endsWith('2')?t:t.length===1?t+"'":t[0])
function randomMoves(n){
 let a=[];while(a.length<n){let f=faces[Math.random()*6|0];if(a.at(-1)?.[0]!==f)a.push(f+['','2',"'"][Math.random()*3|0])}return a
}
let origin=sampleMoves,replay=null,revision=0
let worker,url,queue=Promise.resolve()
function solve(data){
 let run=()=>new Promise((resolve,reject)=>{
  url??=blob(bytes('worker'),'text/javascript')
  worker??=new Worker(url)
  worker.onmessage=({data:a})=>a.error?reject(Error(a.error)):resolve(a)
  worker.onerror=e=>{worker.terminate();worker=null;reject(Error(e.message))}
  worker.postMessage(data)
 })
 const p=queue.then(run);queue=p.catch(()=>{});return p
}

const engine=location.protocol.startsWith('http')&&/^\/cube\/?$/.test(location.pathname)
window.cubeBridge={bytes,blob,engine,isScanning:()=>ch===1&&!filmOpen,
 connected(){ready=true;if(ch!==1||filmOpen)scanner().scanPause()},
 mode(local){txt('scanStat',local?'浏览器识别 · 单面':'原版识别 · 相机服务')},
 async post(url,body){
  try{
   if(url==='/api/scramble')return {ok:true,state:colorString(randomMoves(12))}
   if(url==='/api/solve'){
    let {moves}=await solve({colors:body.state})
    return {ok:true,already_solved:!moves.length,steps:moves.map((notation,i)=>({notation,index:i+1,zh:notation})),stages:[]}
   }
   return {ok:true}
  }catch(e){return {ok:false,error:e.message}}
 }}
on('quick',()=>{if(ready){scanner().scanQuick(colorString(sampleMoves));flash('已载入六面数字样例，可直接带入复原。')}})
function verifyColors(a,route){
 const steps=inverse(route)
 if(a!==colorString(steps)||colorString(steps.concat(route))!==solved)throw Error('状态与转层不一致，请检查六面。')
 return steps
}
async function bring(){
 if(!ready||loading){if(!ready)flash("正在启动识别工作台…");return}
 loading=true;$('bring').disabled=true;txt('bring','校验中…')
 let token=epoch
 try{
  let {state:a,moves,method}=await scanner().scanExport()
  const route=moves??(await solve({colors:a})).moves,steps=verifyColors(a,route)
  if(token!==epoch)return
  sessions[2]={steps,route,pos:0,original:[...steps],note:route.length?'识别台 · '+method:'六面同色 · 已复原',source:a}
  origin=steps.length?[...steps]:sampleMoves;replay=null;sessions[3]=sessions[4]=empty();sessions[5]=empty()
  go(2,true)
 }catch(e){flash(e.message)}
 finally{loading=false;$('bring').disabled=false;txt('bring','带入复原 →')}
}
on('bring',bring)
function loadRecordedCube(a,route,label='自由翻转仿真'){
 try{
  const steps=verifyColors(a,route)
  sessions[2]={steps,route,pos:0,original:[...steps],note:label+' · 已核验 '+route.length+' 步',source:a}
  origin=[...steps];replay=null;sessions[3]=empty();sessions[4]=empty();sessions[5]=empty()
  go(2,true)
 }catch(e){flash(e.message)}
}
function loadLiveResult(){
 try{
  const {state,moves}=JSON.parse(sessionStorage.getItem('cubeScan')||'{}')
  if(!/^[URFDLB]{54}$/.test(state)||!Array.isArray(moves)||moves.length>80||
    !moves.every(m=>typeof m==='string'&&/^[URFDLB][2']?$/.test(m)))throw Error()
  verifyColors(state,moves)
  loadRecordedCube(state,moves,'实时扫描')
 }catch{flash('请先用实时扫描台完成六面识别。')}
}
const openSpin=setupSpin(loadRecordedCube)
const openVlm=setupVlm(loadRecordedCube)
function openQwen(){
 if(location.protocol==='file:'||location.pathname==='/exhibit'||location.port==='8765'){
  window.open('http://127.0.0.1:8876/cube?memory=1#vlm','_blank','noopener,noreferrer')
 }else openVlm('qwen')
}

const museum=trials.trials.filter(t=>t.verified).sort((a,b)=>a.moves.length-b.moves.length)
const isArt=()=>ch===3||ch===4
const cinema=()=>document.documentElement.dataset.theme==='cinema'
const opening=inverse("U B' R L2 D R2 D F L' B' U2 R2 U2 D F2 D R2 D2 L2 F2".split(" "))
const kind=()=>!ch?(cinema()?'color':'cover'):ch<3?'color':ch<5?'art':ch===5?'real':preview?'paper':'custom'
const level=()=>ch===3?0:ch===4?depth:1
const remain=()=>s.steps.length&&(s.route.length===0||s.pos<s.route.length)
const activeMoves=()=>s.steps.concat(s.route.slice(0,s.pos))
const intro=()=>ch===5&&sub!=='cube'

function activeSiteIds(){
 return ch===5?[0,1,2,3,4,5]:ids.length===6?ids:[3,2,1,4,5,0]
}
function faceToSite(f){
 if(ch===5)return f
 const idx=order.indexOf(f)
 return idx>=0&&ids[idx]!=null?ids[idx]:0
}
function siteLabel(siteId){
 const a=sites[siteId]
 if(!a)return ''
 if(a.kind==='designed')return '地图建模 · 楼高与外观含估算 · © OpenStreetMap contributors'
 return a.kind==='inferred'?a.views+' 张实拍推断 · 前向自由漫游':a.kind==='laser'?'机载激光点云 · 360° 自由飞行':a.views+' 张实拍多视角重建 · 360° 自由飞行'
}

function homeView(){
 zoom=1;az=one>=0||intro()?.23:.65;el=one>=0||intro()?.58:.44
 if(ch===6&&one>=0&&!preview&&sites[ids[order.indexOf(one)]]?.kind==='inferred'){az=.18;el=.32}
 dirty=true
}
function dissolve(){
 let c=$('after');if(!canvas.width||$('studio').hidden)return
 c.width=canvas.width;c.height=canvas.height;c.getContext('2d').drawImage(canvas,0,0)
 c.hidden=false;c.getAnimations().forEach(x=>x.cancel())
 c.animate([{opacity:1},{opacity:0}],{duration:370,fill:'forwards'}).onfinish=()=>c.hidden=true
}
function stop(){playing=false;frac=0;job=null;epoch++;dirty=true}

// === Mirror Dimension Fold-into-Cube Ritual ===
function triggerFold(label='封存记忆宫殿 · 六处建筑收束入掌心…'){
 stop()
 if(roam.active)exitRoam(false)
 one=-1;spread=false;spin=false;preview=false
 az=.65;el=.44;zoom=1
 job={type:'fold',p:0,label}
 updateControls()
}

// === Free-Roam 3D Explorer Functions ===
const campusId=sites.find(s=>s.model==='ShanghaiTech').id
const campusStops=[
 ['全景',0,0,2.25],['图书馆',.496,-.531,.41],['教学中心',.154,-.44,.4],
 ['信息学院',.058,.141,.46],['物质学院',-.585,.042,.53],['会议中心',.746,.824,.45],['体育馆',.852,-.173,.42]
]
let tourTime=null
function campusView(i){
 const [,x,y,h]=campusStops[i]
 return vec(x+.16*h,y-.88*h,h)
}
function campusStop(i){
 tourTime=null
 roam.startPos=roam.pos.clone();roam.startPitch=roam.pitch
 roam.targetPos=campusView(i);roam.yaw=-.18;roam.targetPitch=-.82
 roam.introP=0;dirty=true;updateRoamHud()
}
function resetRoamPose(){
 tourTime=null
 const a=sites[roam.siteId]
 roam.archAuto=false;roam.archP=0
 if(roam.siteId===campusId){
  roam.targetPos=campusView(0);roam.yaw=-.18;roam.targetPitch=-.82
 }else if(a?.kind==='designed'){
  const tall=[140,141,142,143].includes(roam.siteId)
  roam.targetPos=vec(.61,-3.27,tall?1.55:1.84);roam.yaw=-.18;roam.targetPitch=tall?-.13:-.43
 }else if(roam.siteId===2){
  roam.targetPos=vec(-0.07,-1.96,0.34);roam.yaw=0.04;roam.targetPitch=0.05
 }else if(a?.kind==='inferred'){
  roam.targetPos=vec(0,-2.28,0.72);roam.yaw=0;roam.targetPitch=-0.24
 }else{
  roam.targetPos=vec(0.32,-2.32,0.82);roam.yaw=-0.14;roam.targetPitch=-0.25
 }
 roam.startPos=roam.targetPos.clone().add(vec(0,-1.15,1.25))
 roam.startPitch=roam.targetPitch-0.32
 roam.pos.copy(roam.startPos)
 roam.pitch=roam.startPitch
 roam.introP=0
 dirty=true
}
function updateRoamHud(){
 const a=sites[roam.siteId]
 txt('roamTitle',a?a.n:'三维漫游')
 txt('roamMeta',siteLabel(roam.siteId))
 txt('roamClay',clayMode?'纯白模 · M':'白模 · M')
 $('roamClay').classList.toggle('sel',clayMode)
 txt('roamXray',a?.kind==='designed'&&!roam.xray?'模型 · Tab':xrayLabels[roam.xray])
 $('roamXray').classList.toggle('sel',roam.xray>0)
 show('roamArch',roam.siteId===2)
 $('roamArch').classList.toggle('sel',roam.archAuto)
 const listEl=$('roamWorlds');listEl.replaceChildren()
 show('campusTour',roam.siteId===campusId)
 txt('campusTour',tourTime===null?'校园航线':'停止航线')
 if(roam.siteId===campusId){
  campusStops.forEach(([name],i)=>button(listEl,name,()=>campusStop(i)))
  if(!standaloneCampus)button(listEl,'切换世界',()=>enterRoam(order[ids.findIndex(id=>id!==campusId)]))
  return
 }
 for(let i=0;i<6;i++){
  const f=ch===6?order[i]:i
  const sid=ch===6?ids[i]:i
  if(sid==null||!sites[sid])continue
  button(listEl,(i+1)+' '+sites[sid].n,()=>enterRoam(f),roam.faceIdx===f?'sel':'')
 }
}
function enterRoam(faceIdx){
 if(ch!==5&&ch!==6)return
 stop()
 if(ch===5&&sub!=='cube')sub='cube'
 preview=false;spread=false;spin=false
 const f=faceIdx>=0?faceIdx:(ch===6?order[0]:2)
 roam.active=true
 roam.faceIdx=f
 roam.siteId=faceToSite(f)
 roam.xray=0
 roam.keys.clear()
 one=f
 resetRoamPose()
 $('studio').classList.add('roaming')
 show('roamHud',true)
 updateRoamHud()
 dirty=true
}
let standaloneCampus=false
on('campusTour',()=>{
 if(tourTime===null){roam.introP=1;tourTime=0}
 else tourTime=null
 updateRoamHud()
})
function exitRoam(withFold=false){
 if(!roam.active)return
 roam.active=false
 tourTime=null
 if(standaloneCampus){
  standaloneCampus=false
  $('studio').classList.remove('roaming')
  show('roamHud',false)
  one=-1
  go(0)
  if(withFold)loadVaultCube(campusCube)
  return
 }
 roam.archAuto=false
 roam.xray=0
 roam.keys.clear()
 $('studio').classList.remove('roaming')
 show('roamHud',false)
 one=-1;homeView()
 if(withFold){
  triggerFold('空间折叠 · 将「'+(activeCubeName||'六面世界')+'」封入掌中魔方…')
 }else{
  buildUI()
 }
}
function interruptFlight(){
 if(tourTime!==null)txt('campusTour','校园航线')
 tourTime=null
 roam.archAuto=false
 roam.introP=1
}
function toggleRoamClay(){
 if(!roam.active)return
 clayMode=!clayMode
 updateRoamHud()
 dirty=true
}
function cycleXray(){
 if(!roam.active)return
 roam.xray=(roam.xray+1)%3
 updateRoamHud()
 dirty=true
}
on('roamClay',toggleRoamClay)
on('roamXray',cycleXray)
on('roamReset',()=>{if(roam.active){resetRoamPose();updateRoamHud()}})
on('roamFold',()=>exitRoam(true))
on('roamExit',()=>exitRoam(false))
on('roamArch',()=>{
 if(!roam.active||roam.siteId!==2)return
 roam.archAuto=!roam.archAuto;roam.archP=0;roam.introP=1
 updateRoamHud();dirty=true
})

// === Multi-Cube Vault ===
function updateVaultBadge(){
 txt('vaultCount',String(getVault().length))
}
function renderVaultStrip(){
 const el=$('vaultStrip')
 const visible=ch===6&&finale&&!roam.active&&!job&&!playing
 show('vaultStrip',visible)
 if(!visible)return
 el.replaceChildren()
 for(let c of getVault()){
  button(el,'',()=>loadVaultCube(c,{fold:true}),c.id===activeCubeId?'sel':'').textContent=c.name
 }
 button(el,'＋ 地球新建宫殿',()=>go(6,false,false))
}
let shelf
function renderVaultModal(){
 shelf?.dispose()
 const grid=$('vaultGrid');grid.replaceChildren()
 shelf=displayCase(grid)
 for(let c of getVault()){
  const card=document.createElement('div')
  card.className='vCard'+(c.id===activeCubeId?' active':'')
  const previewEl=document.createElement('div');previewEl.className='vPreview'
  const cached=getCubeThumb(c.id)
  if(cached){
   const im=document.createElement('img');im.className='cubeShot';im.src=cached;im.alt=c.name
   previewEl.append(im)
  }else{
   const mos=document.createElement('div');mos.className='mosaic'
   for(let sid of c.ids){
    const im=document.createElement('img');im.src=siteShot(sid);im.alt=sites[sid]?.n||''
    mos.append(im)
   }
   previewEl.append(mos)
  }
  const tag=document.createElement('span');tag.className='vTag';tag.textContent=c.tag
  previewEl.append(tag)
  if(c.custom){
   const del=document.createElement('button');del.className='vDel';del.textContent='删除'
   del.onclick=e=>{
    e.stopPropagation()
    try{removeCustomCube(c.id)}catch{flash('浏览器无法更新收藏');return}
    updateVaultBadge();renderVaultModal();renderVaultStrip()
    flash('已移除自定义魔方「'+c.name+'」')
   }
   previewEl.append(del)
  }
  const h3=document.createElement('h3');h3.textContent=c.name
  const p=document.createElement('p');p.textContent=c.sub
  const act=document.createElement('div');act.className='vActions'
  button(act,'折叠入掌心 →',()=>{closeVault();loadVaultCube(c,{fold:true})},'main')
  button(act,'直接游览',()=>{closeVault();loadVaultCube(c,{roamFirst:true})})
  if(c.custom)button(act,'改名',()=>{
   const name=prompt('魔方名称（最多 20 字）',c.name)
   if(!name?.trim())return
   try{
    const updated=renameCustomCube(c.id,name)
    if(c.id===activeCubeId){activeCubeName=updated;if(ch===6&&finale)txt('title',updated)}
    renderVaultModal();renderVaultStrip()
   }catch{flash('浏览器无法更新收藏')}
  })
  card.append(previewEl,h3,p,act)
  shelf.add(card,c,previewEl)
  grid.append(card)
 }
 const add=document.createElement('div');add.className='vCard addCard'
 add.innerHTML='<b>＋ 构筑新记忆宫殿</b><span>转动 3D 地球或地图任选 6 处地标，命名后永久收藏在本机。</span>'
 add.onclick=()=>{closeVault();go(6,false,false)}
 grid.append(add)
}
function openVault(){
 if(roam.active)exitRoam(false)
 renderVaultModal()
 show('vaultModal',true)
}
function closeVault(){shelf?.dispose();shelf=null;show('vaultModal',false);dirty=true}
const campusCube={id:'campus',name:'张江 · 从校园到浦江',ids:[campusId,...SHANGHAI.ids.slice(0,5)]}
async function visitCampus(){
 closeVault()
 const version=++revision
 try{await ensureSites([campusId])}catch{flash('校园模型载入失败');return}
 if(version!==revision)return
 ids=campusCube.ids.slice()
 setJourney([campusId])
 go(6,false,true)
 standaloneCampus=true
 enterRoam(order[0])
 txt('roamFold','折入上海魔方')
}
on('campusVisit',visitCampus)
on('vaultBtn',openVault)
on('closeVault',closeVault)
on('vaultNew',()=>{closeVault();go(6,false,false)})
on('vaultModal',e=>{if(e.target===$('vaultModal'))closeVault()})

async function loadVaultCube(cube,{fold=true,roamFirst=false}={}){
 const version=++revision
 flash('正在展开「'+cube.name+'」的六处三维世界…')
 try{
  await ensureSites(cube.ids)
 }catch{
  if(version===revision)flash('模型载入失败，请确认使用 ./run_cube.sh 启动服务。')
  return
 }
 if(version!==revision)return
 ids=cube.ids.slice()
 activeCubeId=cube.id
 activeCubeName=cube.name
 papers=setJourney(ids)
 customViews=captureFaces('custom',papers)
 customGeo=null;customClay=null
 setCubeThumb(cube.id,renderThumb('custom',240))
 sessions[6]=empty()
 go(6,false,true)
 if(roamFirst){
  const heroIdx=ids.includes(2)?ids.indexOf(2):0
  enterRoam(order[heroIdx])
 }else if(fold){
  triggerFold('「'+cube.name+'」· 镜像空间折叠中…')
 }
}

function go(n,fromScan=false,assembled=false){
 revision++
 standaloneCampus=false
 txt('roamFold','封入魔方 ✦')
 if(roam.active)exitRoam(false)
 if(ch===1&&n===2&&!fromScan){
  if(!ready||scanner().scanState().replaceAll('?','').length>6)return bring()
  flash(sessions[2].source?'已返回上次带入的状态。':'未录入六面，先用数字样例演示。')
 }
 if(ch===1&&ready)scanner().scanPause()
 const shared=isArt()&&(n===3||n===4)
 if(!$('studio').hidden&&n!==1&&n!==6)dissolve()
 const previous=ch
 stop();document.body.classList.toggle('capturing',n===1);ch=n;s=sessions[ch];finale=assembled;preview=false
 if(!shared){one=-1;spread=false;sub='cube';homeView();spin=ch===0}
 if(!ch){az=.49;el=.56}
 if(n===3&&!shared&&(previous===2||!s.started)){
  theme='bridge';replay=null
  Object.assign(s,empty(),{started:true,steps:[...origin],note:sessions[2].source===solved?'实体已复原 · 采用样例打乱':previous===2?'沿用上一局 · 等待接缝匹配':'样例打乱 · 等待接缝匹配'})
 }
 if(ch===5)sub='cube'
 if(ch===2&&!s.initialized&&!s.source){s.initialized=true;s.steps=sampleMoves;s.route=inverse(sampleMoves);s.note='数字样例'}
 for(let [i,b] of tabs.entries()){b.classList.toggle('sel',i===n-1);b.setAttribute('aria-current',i===n-1?'step':'false')}
 if(n===2&&fromScan)show('notify',false)
 show('studio',n!==1&&(n!==6||assembled));show('old',n===1);show('map',n===6&&!assembled)
 $('studio').classList.toggle('home',!ch)
 window.scrollTo(0,0)
 if(n===1){
  if(ready)scanner().scanResume()
  else if(!$('scanner').srcdoc)$('scanner').srcdoc=new TextDecoder().decode(bytes('originalScanner'))
  return
 }
 if(n!==6||assembled)map?.close()
 if(n===6&&!assembled){map??=setupMap(updateMap,assemble,flash);map.open();return}
 palette(!ch&&cinema()?filmColors:n===2?['#f8fafc','#dc2626','#16a34a','#facc15','#f97316','#2563eb']:undefined)
 if(isArt())select(theme)
 buildUI()
}
const filmColors=['#fffdf4','#df1835','#00b080','#ffce24','#ff621c','#195ef0']
$('guideBtn').href=blob(bytes('guideData'),'text/html;charset=utf-8')
const themeLabel=()=>txt('themeToggle',cinema()?'像素版':'电影版')
themeLabel()
on('themeToggle',()=>{
 window.setCubeTheme(cinema()?'pixel':'cinema')
 const skin=document.documentElement.dataset.theme
 try{localStorage.setItem('cube-skin',skin)}catch{}
 themeLabel()
 if(ready)$('scanner').contentDocument.documentElement.dataset.theme=skin
 if(!ch){palette(cinema()?filmColors:undefined);buildUI()}
 dirty=true
})
on('spinDemo',openSpin);on('campusHome',visitCampus)
function openVlmArch(){const d=$('vlmArchModal');if(d&&!d.open)d.showModal()}
on('vlmArchClose',()=>$('vlmArchModal')?.close())
$('vlmArchModal')?.addEventListener('click',e=>{if(e.target===$('vlmArchModal'))$('vlmArchModal').close()})
function openUnetArch(){const d=$('unetArchModal');if(d&&!d.open)d.showModal()}
on('unetArchClose',()=>$('unetArchModal')?.close())
$('unetArchModal')?.addEventListener('click',e=>{if(e.target===$('unetArchModal'))$('unetArchModal').close()})
document.addEventListener('click',e=>{if(!e.target.closest('#more summary'))$('more').open=false})
on('brand',()=>go(0));on('leaveScan',()=>go(0))

async function updateMap(a){
 const version=++revision
 ids=a
 try{await ensureSites(a)}catch{if(version===revision)flash('场景载入失败，请检查模型文件或使用新版浏览器。');return}
 if(version!==revision||ch!==6||finale)return
 papers=setJourney(a)
 const c=$('mCube'),r=c.getBoundingClientRect();if(!r.width||!r.height)return
 c.width=Math.round(r.width*1.6);c.height=Math.round(r.height*1.6)
 resize(c.width,c.height)
 let ctx=c.getContext('2d')
 ctx.drawImage(render({kind:'custom',az:.51,el:.38,turn:a.length?rot[order[a.length-1]].clone().invert():null,span:7.05}),0,0)
}
async function assemble(a,customName=''){
 const version=++revision
 flash('正在构筑六处三维世界…')
 try{await ensureSites(a)}catch{flash('模型载入失败，请检查文件完整性。');return}
 if(version!==revision||ch!==6||finale)return
 let cube=findVaultCube(a)
 if(!cube||(customName&&customName!==cube.name)){
  try{cube=addCustomCube(customName,a)}catch{flash('收藏写入失败，请检查浏览器存储空间');return}
  updateVaultBadge()
  flash('已封入收藏台「'+cube.name+'」')
 }
 ids=a.slice()
 activeCubeId=cube.id
 activeCubeName=cube.name
 papers=setJourney(ids)
 customViews=captureFaces('custom',papers)
 customGeo=null;customClay=null
 setCubeThumb(cube.id,renderThumb('custom',240))
 sessions[6]=empty()
 go(6,false,true)
 triggerFold('「'+cube.name+'」· 镜像空间折叠中…')
}

function buildUI(){
 const curCubeName=activeCubeName||'我的六面世界'
 const headlines=[
  ['COMPUTER VISION　 /　 CUBE 3 × 3','方寸世界','从一颗魔方出发，用计算机视觉重构 '+sites.length+' 处真实建筑。\n在三维空间中自由穿行，将珍藏的六处风景封存进你的「记忆宫殿」。'],[],
  ['02　/　SOLVE','先拼回颜色','相机把真实魔方读成 54 格颜色。播放解法，看看每一面如何归位——这一局转层将直接驱动后续的整座三维世界。'],
  ['03　/　PATTERN',theme==='bridge'?'拼回一座桥':'拼回一幅画','同色的两格看起来一样，画布或石桥上的两块却各有位置和朝向。点击「现场盲拼」，分步观看算法如何不看原图拼回六面并复原魔方。'],
  ['04　/　RELIEF',theme==='bridge'?'桥洞在哪儿？':'让画面起伏',theme==='bridge'?'用单目深度估计让照片隆起，再切成九块。拖到侧面看，桥洞背后仍是一层封闭表面——要真正穿过去，还缺什么？':'用单目相对深度让整幅画隆起为 2.5D 浮雕。拖动高度滑杆，对照平面与浮雕。'],
  ['05　/　REBUILD','穿过一座桥','多视角立体几何与遮挡感知纹理烘焙恢复了桥拱背后的真实空间。点「进入游览」直接飞入河床穿桥，按 Tab 透视切缝与点云。'],
  ['06　/　WORLDS',curCubeName,'六处真实三维建筑已封存为一座「记忆宫殿」。可自由步入漫游、重演折叠封存、分步展示三维盲拼，或在收藏台切换你的多座记忆宫殿。']
 ][ch]
 let [over,title,lead]=headlines
 if(!ch&&cinema()){
   over='COMPUTER VISION     /     3 × 3'
   title='CUBE'
   lead='从 54 格颜色，走进 '+sites.length+' 处三维建筑。'
 }
 if(intro()){
  title=({photo:'环视古桥',cloud:'从照片到点云',arch:'桥拱之下',fly:'穿过桥洞'})[sub]
  lead=({photo:'真德雷古桥的 135 张实拍照片中，这六个视角记录了桥面、石拱和河床。',cloud:'不同视角下匹配到的同一个点，能帮我们估计相机位置与空间坐标。拖动点云，看看桥洞。',arch:'把空间采样连成三角网格，再从照片中取回石头的颜色。现在可以从下方看见拱顶。',fly:'沿河床穿过拱门，再退回魔方，看看整座桥怎样被切成九块。'})[sub]
 }
 txt('over',over);txt('title',title);txt('lead',lead)
 const opts=$('options'),work=$('work');opts.replaceChildren();work.replaceChildren()
 work.className='row'+(ch?' smallBtn':'')
 if(!ch){
  button(work,'YOLO 逐面识别',()=>go(1),'main').id='enter'
  button(work,'Qwen 独立试拍',openQwen).id='qwenTrial'
  button(work,'VLM 空间记忆',openVlm).id='vlmDemo'

 }
 if(isArt()){
  let block=document.createElement('div');block.id='themes';opts.append(block)
  for(let [k,v] of Object.entries(modes)){
   let b=button(block,v,async()=>{
    if(k===theme)return
    stop();const token=epoch;txt('status','载入整面图像…')
    await gallery(k);if(token!==epoch)return
    dissolve();select(k);theme=k
    if(ch===4)setArtDepthEngine(theme,reliefEngine)
    dirty=true
    if(s.steps.length){replay=null;s.steps=activeMoves();s.pos=0;s.route=[];s.note='';if(state(s.steps).every(([id,r],i)=>id===i&&!r))s.steps=[]}
    buildUI()
   },theme===k?'sel':'')
   b.dataset.theme=k
   let c=document.createElement('canvas');c.width=224;c.height=120;c.getContext('2d').drawImage(thumbs[k],0,-52,224,224);b.prepend(c)
  }
  if(ch===3){
   const lab=document.createElement('div');lab.className='cvLab';opts.append(lab)
   const r1=document.createElement('div');r1.className='cvLabRow';r1.innerHTML='<small>退化压力</small>';lab.append(r1)
   button(r1,'+6px 物理黑缝',()=>{degBezel=!degBezel;applyLabSwitch()},degBezel?'sel':'').id='toggleBezel'
   button(r1,'+跨面光照偏移',()=>{degLight=!degLight;applyLabSwitch()},degLight?'sel':'').id='toggleLight'
   const r2=document.createElement('div');r2.className='cvLabRow';r2.innerHTML='<small>求解算法</small>';lab.append(r2)
   button(r2,'自研 LI-MGC + ECC',()=>{artSolver='li_mgc_ecc';applyLabSwitch()},artSolver==='li_mgc_ecc'?'sel':'').id='algLiMgc'
   button(r2,'基线 RGB L2 (无纠错)',()=>{artSolver='baseline_l2';applyLabSwitch()},artSolver==='baseline_l2'?'sel danger':'').id='algBaseL2'
  }
  if(ch===4){
   setArtDepthEngine(theme,reliefEngine)
   opts.insertAdjacentHTML('beforeend','<label class="rail">浮雕高度<input id="height" type="range" min="0" max="125" value="'+Math.round(depth*100)+'"><output id="percent">'+Math.round(depth*100)+'%</output></label>')
   $('height').oninput=e=>{depth=+e.target.value/100;txt('percent',e.target.value+'%');dirty=true}
   const lab=document.createElement('div');lab.className='cvLab';opts.append(lab)
   const r1=document.createElement('div');r1.className='cvLabRow';r1.innerHTML='<small>深度引擎</small>';lab.append(r1)
   const variants={
    distill:['蒸馏 v3','engDistill','TinyDepthNet v3 · DA2-S 蒸馏','192×192 · 281 万参数 · 预计算'],
    scratch:['自训 v3','engScratch','TinyDepthNet v3 · 从零训练','192×192 · 建筑与传感器 · 预计算'],
    tiny_unet:['自训 v2','engTinyNet','TinyDepthNet v2 · 从零训练','80×80 · 30 万参数 · 浏览器推理'],
    classical:['传统 CV','engClassical','传统 CV · 无训练参数','明暗恢复 · 暗通道 · 引导滤波'],
    da2:['DA2','engDa2','Depth Anything V2','预训练参考深度 · 预计算']
   }
   for(const [key,[label,id]] of Object.entries(variants)){
    button(r1,label,()=>{reliefEngine=key;dirty=true;buildUI()},reliefEngine===key?'sel':'').id=id
   }
   const cmpEngine=reliefEngine==='da2'?'distill':reliefEngine
   const info=getArtDepthInfo(theme,cmpEngine,one>=0?one:2)
   if(info){
    const cmp=document.createElement('div');cmp.className='depthCmp';lab.append(cmp)
    const mkBox=(title,src,active)=>{
     const b=document.createElement('div');b.className='depthThumb'+(active?' active':'')
     const c=document.createElement('canvas');c.width=c.height=64;c.getContext('2d').drawImage(src,0,0,64,64)
     const sp=document.createElement('span');sp.textContent=title
     b.append(c,sp);return b
    }
    cmp.append(mkBox('DA2 (335M)',info.da2Canvas,reliefEngine==='da2'))
    cmp.append(mkBox(variants[cmpEngine][0],info.altCanvas,reliefEngine!=='da2'))
    const meta=document.createElement('div');meta.className='depthMeta'
    const [,,head,subLine]=variants[reliefEngine]
    meta.innerHTML='<b>'+head+'</b>'
     +'<small>'+subLine+'</small>'
     +'<small>'+variants[cmpEngine][0]+' 与 DA2 的相关系数 r = '+info.corr.toFixed(2)+(info.ms!=null?' · '+info.ms+' ms':'')+'</small>'
    cmp.append(meta)
   }
  }
 }
 if(ch===6){
  const lab=document.createElement('div');lab.className='cvLab';opts.append(lab)
  const r1=document.createElement('div');r1.className='cvLabRow';r1.innerHTML='<small>表面形态</small>';lab.append(r1)
  button(r1,'实景纹理',()=>{clayMode=false;applyLabSwitch()},!clayMode?'sel':'').id='surfTex'
  button(r1,'剥离纹理 · 纯白模',()=>{clayMode=true;applyLabSwitch()},clayMode?'sel':'').id='surfClay'
  const r2=document.createElement('div');r2.className='cvLabRow';r2.innerHTML='<small>三维盲拼</small>';lab.append(r2)
  button(r2,'纯 3D 几何 (高程+法向)',()=>{geoSolver='geo_only';applyLabSwitch()},geoSolver==='geo_only'?'sel':'').id='algGeoOnly'
  button(r2,'3D+2D 联合',()=>{geoSolver='geo_hybrid';applyLabSwitch()},geoSolver==='geo_hybrid'?'sel':'').id='algGeoHybrid'
  button(r2,'基线 2D RGB',()=>{geoSolver='baseline_l2';applyLabSwitch()},geoSolver==='baseline_l2'?'sel danger':'').id='algGeoBase'
 }
 if(ch===5){
  let row=document.createElement('div');row.className='row smallBtn';opts.append(row)
  for(let [k,t] of Object.entries({photo:'实拍',cloud:'点云',arch:'网格',fly:'穿行',cube:'建筑魔方'})){
   button(row,t,()=>changeSub(k),sub===k?'sel':'').dataset.view=k
  }
  if(sub==='photo')for(let i=0;i<6;i++)button(work,'0'+(i+1),()=>{viewIndex=i;dirty=true;buildUI()},i===viewIndex?'sel':'')
  if(sub==='fly')button(work,'再次穿行',()=>changeSub('fly'))
 }
 if(ch&&!intro()){
  button(work,ch===5?'打乱 · 实验记录':'随机打乱',shuffle,'main').id='shuffle'
  button(work,ch===2?'计算解法':ch===5?'回放求解':ch===6?'三维盲拼':'现场盲拼',compute).id='solve'
  if(ch===2)button(work,'Qwen 独立试拍',openQwen,'main').id='qwenTrial'
  if(ch===2)button(work,'VLM 空间记忆',openVlm).id='vlmDemo'
  if(ch===2)button(work,'VLM 架构介绍',openVlmArch).id='vlmArchBtn'
  if(ch===4)button(work,'U-Net 架构介绍',openUnetArch).id='unetArchBtn'
  if(ch===2)button(work,'实拍双片复原',()=>loadRecordedCube(realCase.state,[...realCase.moves],'两段实拍 · 54 格一致')).id='realCapture'
  if(ch===2&&location.pathname==='/exhibit'){
   button(work,'实时扫描',()=>location.assign('/')).id='openLive'
   if(sessionStorage.getItem('cubeScan'))button(work,'本次扫描',loadLiveResult).id='liveResult'
  }
  if(ch===5||ch===6){
   button(work,'进入游览',()=>enterRoam(one>=0?one:(ch===6?order[0]:2)),'main').id='roamBtn'
   button(work,'折叠演示',()=>triggerFold('镜像空间折叠 · 六处世界收束入掌心…')).id='foldBtn'
   if(ch===6)button(work,'镜像长廊',()=>openMirror(activeSiteIds(),()=>{dirty=true})).id='cityBtn'
   const btn=button(work,ch===5&&replay?'复用图案解法':'沿用同一局',()=>{
    stop();one=-1;spin=spread=false;preview=false;homeView()
    const steps=replay?.steps||origin
    const data=ch===5?(replay||{moves:inverse(steps),note:'逆转演示'}):null
    Object.assign(s,empty(),{steps:[...steps],data,note:ch===6?'同局打乱 · 三维正射接缝盲拼':data.note})
    buildUI();compute()
   })
   btn.id='reuse'
  }
  if(ch===6){
   button(work,'记忆宫殿收藏台',openVault).id='openVaultBtn'
  }
  if(ch===3&&sessions[2].source&&sessions[2].source!==solved)
   button(work,'沿用识别状态',()=>{stop();replay=null;Object.assign(s,empty(),{steps:[...sessions[2].original],note:'沿用六面配色 · 中心朝向由转层确定'});one=-1;homeView();buildUI()})
  if(s.slots&&s.route.length)button(work,'分步回看盲拼',()=>startPipeline(s.slots,0,false,s.pipeMeta||{})).id='replaySteps'
  if(s.steps.length)button(work,'重置',()=>{stop();Object.assign(s,empty());buildUI()},'clean').id='reset'
 }
 const next=[null,null,'用同一局拼照片', '从平面到浮雕', theme==='bridge'?'从浮雕走进古桥':'看看古桥的浮雕', '转动地球选六处世界', '返回地球新建记忆宫殿'][ch]
 show('advance',ch>0)
 const orderView={photo:'cloud',cloud:'arch',arch:'fly',fly:'cube'}
 txt('advance',(intro()?{photo:'定位空间点',cloud:'查看纹理网格',arch:'穿过桥洞',fly:'装回建筑魔方'}[sub]:next)+'　→')
 on('advance',()=>{if(ch===3&&remain()&&!s.route.length){if(!job)compute();return}if(intro())changeSub(orderView[sub]);else{if(ch===4&&theme!=='bridge'){
   stop();dissolve();theme='bridge';select(theme);spread=spin=false;one=2;homeView()
   if(!remain()){Object.assign(s,empty())}
   else one=-1
   viewIndex=3;buildUI();return
  }
  if(ch===3&&theme==='bridge'&&!remain()){spin=spread=false;one=2;homeView()}
  if(ch===4)viewIndex=3
  go(Math.min(6,ch+1));if(ch===5)changeSub('photo')}})
 updateControls()
}

function changeSub(k){
 stop();dissolve();one=-1;spread=false;sub=k;homeView();spin=k==='cloud'||k==='arch'
 if(k==='arch'||k==='cloud'){el=.33;az=-.42}
 if(k==='fly')job={type:'fly',p:0}
 buildUI()
}

function faceBar(){
 let row=$('faces');row.replaceChildren()
 const visible=ch>=3&&!intro()&&!remain()&&!job&&!playing&&!roam.active
 show('faces',visible);show('stageHint',!visible&&sub!=='fly'&&sub!=='photo'&&!job&&!roam.active)
 if(!visible)return
 for(let i=-1;i<6;i++){
  let f=i<0?-1:ch===6?order[i]:i
  let b=button(row,i<0?'全景':ch===5?sites[f].n:ch===6?sites[ids[i]].n:faces[i]+' 面',()=>{
   dissolve();one=f;homeView();spin=false
   if(ch===4)buildUI();else updateControls()
  },one===f?'sel':'')
  b.dataset.face=f
  if(f>=0&&(ch===5||ch===6)){
   b.ondblclick=()=>enterRoam(f)
   b.title='单击查看单面 · 双击进入自由游览'
  }
 }
 if(one>=0&&(ch===5||ch===6)){
  button(row,'游览此场景 →',()=>enterRoam(one),'main')
 }
}

const stepMeta=[
 {short:'1. 54 张乱图',next:'下一步：接缝匹配 →',label:'步骤 1 / 4 · 观测 54 张乱图，提取 216 条有向边界'},
 {short:'2. 接缝匹配',next:'下一步：拼回六面 →',label:'步骤 2 / 4 · 4⁶ 中心朝向枚举 + 匈牙利接缝匹配与群约束校验'},
 {short:'3. 拼回六面',next:'下一步：三维魔方复原 →',label:'步骤 3 / 4 · 按匹配结果无原图重建 6 面完整目标图（54 / 54）'},
 {short:'4. 魔方复原',next:'',label:'步骤 4 / 4 · 驱动三维魔方逐层复原'}
]
function stepLabel(step,meta={}){
 if(step===2&&meta?.failed)return '步骤 3 / 4 · 退化/无纹理基线错配（'+(meta.exactCount??0)+' / 54 · 群约束失败）'
 return stepMeta[step]?.label||''
}
function startPipeline(slots,step=0,auto=false,meta={},initP=0){
 playing=false;frac=0;one=-1;spread=false;spin=false
 job={type:'pipeline',step,p:initP,auto,hold:0,slots,meta,label:stepLabel(step,meta)}
 updateControls()
}
function applyLabSwitch(){
 // If already inside the 4-step 54-tile pipeline, re-observe & re-solve IN-PLACE on the EXACT SAME step & scramble!
 if(job?.type==='pipeline'&&s.steps.length){
  job.auto=false
  const keepStep=job.step
  buildUI()
  compute(keepStep,true)
  return
 }
 // Otherwise we are on the 3D cube view: reset stale route (except pure visual clay toggle when already solved)
 if(ch===3||(ch===6&&s.steps.length)){
  s.route=[];s.slots=null;s.pos=0
 }
 dirty=true
 buildUI()
}
function setPipelineStep(step){
 if(step>=3){
  if(job?.meta?.failed){
   // One-click upgrade from failed baseline to our self-developed algorithm on the EXACT SAME scramble & stay on Step 3!
   if(ch===3)artSolver='li_mgc_ecc'
   else if(ch===6)geoSolver='geo_only'
   buildUI();compute(2,true)
   return
  }
  finishPipelineTo3D();return
 }
 if(!job||job.type!=='pipeline')return
 job.step=step;job.p=0;job.hold=0;job.label=stepLabel(step,job.meta)
 updateControls()
}
function finishPipelineTo3D(){
 job=null;s.pos=0;frac=0;one=-1;playing=true
 buildUI()
}
function renderCvStepBar(){
 const active=job?.type==='pipeline'
 show('cvStepBar',active)
 if(!active)return
 const live=$('cvLiveLab');live.replaceChildren()
 const showLive=ch===3||ch===6
 show('cvLiveLab',showLive)
 if(ch===3){
  const l1=document.createElement('small');l1.textContent='退化';live.append(l1)
  button(live,'+6px 物理黑缝',()=>{degBezel=!degBezel;applyLabSwitch()},degBezel?'sel':'')
  button(live,'+跨面光照偏移',()=>{degLight=!degLight;applyLabSwitch()},degLight?'sel':'')
  const sep=document.createElement('span');sep.className='cvSep';live.append(sep)
  const l2=document.createElement('small');l2.textContent='算法';live.append(l2)
  button(live,'自研 LI-MGC + ECC',()=>{artSolver='li_mgc_ecc';applyLabSwitch()},artSolver==='li_mgc_ecc'?'sel':'')
  button(live,'基线 RGB L2 (无纠错)',()=>{artSolver='baseline_l2';applyLabSwitch()},artSolver==='baseline_l2'?'sel danger':'')
 }else if(ch===6){
  const l1=document.createElement('small');l1.textContent='表面';live.append(l1)
  button(live,'实景纹理',()=>{clayMode=false;applyLabSwitch()},!clayMode?'sel':'')
  button(live,'剥离纹理 · 纯白模',()=>{clayMode=true;applyLabSwitch()},clayMode?'sel':'')
  const sep=document.createElement('span');sep.className='cvSep';live.append(sep)
  const l2=document.createElement('small');l2.textContent='盲拼';live.append(l2)
  button(live,'纯 3D 几何',()=>{geoSolver='geo_only';applyLabSwitch()},geoSolver==='geo_only'?'sel':'')
  button(live,'3D+2D 联合',()=>{geoSolver='geo_hybrid';applyLabSwitch()},geoSolver==='geo_hybrid'?'sel':'')
  button(live,'基线 2D RGB',()=>{geoSolver='baseline_l2';applyLabSwitch()},geoSolver==='baseline_l2'?'sel danger':'')
 }
 const pills=$('cvPills');pills.replaceChildren()
 stepMeta.forEach((m,i)=>{
  const cls=i===job.step?'sel':i<job.step?'done':''
  const lbl=i===3&&job.meta?.failed?'4. 切自研算法对比':m.short
  button(pills,lbl,()=>setPipelineStep(i),cls)
 })
 txt('cvAuto',job.auto?'暂停自动':'自动演示')
 $('cvAuto').classList.toggle('sel',job.auto)
 const nextTxt=job.step===2&&job.meta?.failed?(ch===6?'切换纯 3D 几何盲拼对比 →':'切换自研 LI-MGC+ECC 对比 →'):stepMeta[job.step].next
 txt('cvNext',nextTxt)
}
on('cvNext',()=>{
 if(job?.type!=='pipeline')return
 job.auto=false
 setPipelineStep(job.step+1)
})
on('cvAuto',()=>{
 if(job?.type!=='pipeline')return
 job.auto=!job.auto;job.hold=0
 renderCvStepBar()
})

function updateControls(){
 const n=s.route.length,pos=s.pos,busy=!!job,transport=!!n&&!intro()&&!busy
 show('work',!!$('work').childElementCount)
 show('playerBar',transport);show('moves',transport);show('status',ch>0)
 if($('solve')){
  $('solve').disabled=busy||playing||!s.steps.length||!!n
  $('shuffle').disabled=busy||playing
  if($('reuse'))$('reuse').disabled=busy||playing
  if($('roamBtn'))$('roamBtn').disabled=busy||playing
  if($('cityBtn'))$('cityBtn').disabled=busy||playing
  if($('foldBtn'))$('foldBtn').disabled=busy||playing
  if($('replaySteps'))$('replaySteps').disabled=busy||playing
  if(ch===3&&remain()&&!n){$('shuffle').classList.remove('main');$('solve').classList.add('main')}
  if(ch===3&&remain())txt('advance',(n?'查看浮雕进度':'先用接缝盲拼')+'　→')
  if(ch===3&&!remain())txt('advance','从平面到浮雕　→')
 }
 show('export',!!ch&&!intro());show('explode',!intro())
 $('rotate').classList.toggle('on',spin);$('explode').classList.toggle('on',spread)
 $('stage').classList.toggle('flat',sub==='photo'||sub==='fly'||job?.type==='net'||job?.type==='pipeline')
 document.querySelector('.toolbox').hidden=['photo','fly'].includes(sub)||job?.type==='net'||job?.type==='pipeline'||roam.active
 faceBar()
 renderVaultStrip()
 renderCvStepBar()
 if(!ch)return
 if($('solve'))$('solve').hidden=!!n
 let message=job?.label||s.note
 if(!message)message=ch===2?'六面已复原':ch===5?'6 处实景重建 · 点「进入游览」可第一人称穿行与点云透视':ch===6?'6 处三维建筑已封入魔方 · 点上方切换世界，或进入任意场景自由游览。':ch===4?'拖动魔方，或点选一面观察侧影。':'先打乱魔方，再用 54 块图案做盲拼。'
 if(intro())message={photo:'实拍视角　0'+(viewIndex+1)+' / 06',cloud:'真德雷古桥　·　彩色点云',arch:'真德雷古桥　·　纹理三角网格',fly:'沿桥拱中央穿行　·　实时渲染'}[sub]
 if(transport){
  message=pos===n?(ch===2?'六面同色 · 已复原':'54 / 54　位置与朝向均已复原'):s.note+'　·　'+pos+' / '+n+' 步'
  $('prev').disabled=!pos;$('next').disabled=pos===n
  txt('start',playing?'暂停':pos===n?'重新播放':pos?'继续':'播放复原')
  let box=$('moves')
  if(box.dataset.moves!==s.route.join(' ')){
   box.dataset.moves=s.route.join(' ');box.replaceChildren()
   s.route.forEach((m,i)=>button(box,m,()=>seek(i+1)))
  }
  Array.from(box.children).forEach((b,i)=>b.className=i===pos?'sel':i<pos?'past':'')
  let b=box.children[pos]||box.lastChild
  if(b)box.scrollTop+=b.getBoundingClientRect().top-box.getBoundingClientRect().top-3
 }
 if(ch===6&&one>=0&&!preview){
  const a=sites[ids[order.indexOf(one)]]
  message=a.n+' · '+siteLabel(a.id)+'（双击或点「游览此场景」步入）'
 }
 txt('status',message)
 dirty=true
}

function seek(i){playing=false;frac=0;one=-1;s.pos=Math.max(0,Math.min(s.route.length,i));updateControls()}
on('prev',()=>seek(s.pos-1));on('next',()=>seek(s.pos+1))
on('start',()=>{if(s.pos===s.route.length)seek(0);playing=!playing;updateControls()})

function shuffle(){
 stop();one=-1;spread=false;preview=false;homeView();spin=false
 let data=ch===5?museum[recordIndex++%museum.length]:null
 Object.assign(s,empty(),{data})
 job={type:'shuffle',p:0,target:data?.scramble||randomMoves(ch===2?12:8),label:'正在打乱三维世界…'}
 buildUI()
}

async function compute(stayStep=0,inPlace=false){
 if(typeof stayStep!=='number')stayStep=0
 const token=++epoch
 preview=false
 const waitMsg=ch===2?'正在计算合法转层…':ch===5?'核对转层记录…':ch===6?(geoSolver==='geo_only'?'正在提取 54 块三维高程/法向剖面并求解 216 条几何接缝…':geoSolver==='baseline_l2'?'正在运行纯 2D RGB 基线对比…':'正在联合三维几何与正射纹理求解 216 条接缝…'):(artSolver==='baseline_l2'?'正在运行纯 RGB L2 基线（无纠错）…':'正在运行 LI-MGC 光照不变接缝 + 超魔方群论 ECC…')
 if(inPlace&&job?.type==='pipeline'){
  job.label='正在实时切换条件并重算…'
  txt('status',waitMsg)
 }else{
  job={type:'wait',label:waitMsg}
  updateControls()
 }
 try{
  let a,pipeMeta={}
  const actual=state(s.steps)
  if(ch===5){
   a=s.data
  }else if(ch===2){
   a=await solve({colors:colorString(s.steps)})
  }else if(ch===6){
   // Innovation 1: 3D Geometry-Aware Blind Solving (Pure Monochrome Clay or Textured)
   if(!customViews)customViews=captureFaces('custom',papers)
   if(!customGeo)customGeo=captureGeoFaces('custom')
   if(clayMode&&!customClay)customClay=captureClayFaces('custom')
   const steps=s.steps
   const matches=result=>result?.moves?.length>=0&&state(steps.concat(result.moves)).every(([id,r],i)=>id===i&&r===0)
   if(geoSolver==='baseline_l2'){
    const srcImgs=clayMode?customClay:customViews
    if(inPlace&&job?.type==='pipeline'){job.meta={...job.meta,isGeo3D:false,clay:clayMode,displayImages:srcImgs};dirty=true}
    a=await solve({mode:'baseline_l2',borders:observe(srcImgs,steps)})
    pipeMeta={isGeo3D:false,clay:clayMode,displayImages:srcImgs,method:'基线 2D RGB L2'}
   }else if(geoSolver==='geo_only'){
    const dispImgs=clayMode?customGeo.visCanvases:customViews
    if(inPlace&&job?.type==='pipeline'){job.meta={...job.meta,isGeo3D:true,clay:clayMode,displayImages:dispImgs};dirty=true}
    const geoBorders=observeGeometry(customGeo.facesData,steps)
    a=await solve({mode:'geo_only',geoBorders})
    pipeMeta={isGeo3D:true,clay:clayMode,displayImages:dispImgs,method:'纯 3D 几何 (高程+坡度+TBN法向+ECC)'}
   }else{
    const dispImgs=clayMode?customGeo.visCanvases:customViews
    if(inPlace&&job?.type==='pipeline'){job.meta={...job.meta,isGeo3D:clayMode,clay:clayMode,displayImages:dispImgs};dirty=true}
    const geoBorders=observeGeometry(customGeo.facesData,steps)
    const srcImgs=clayMode?customClay:customViews
    try{
     a=await solve({mode:'geo_hybrid',geoBorders,borders:observe(srcImgs,steps)})
    }catch{
     a=null
    }
    if(token!==epoch)return
    if(!a||!matches(a)){
     if(clayMode){
      a=await solve({mode:'geo_only',geoBorders})
     }else{
      if(!inPlace){job.label='弱纹理区域 · 切换纯 3D 几何+测绘复核接缝';updateControls()}
      const survey=surveyViews(customViews,papers)
      a=await solve({mode:'geo_hybrid',geoBorders,borders:observe(survey,steps)})
     }
    }
    pipeMeta={isGeo3D:clayMode,clay:clayMode,displayImages:clayMode?customGeo.visCanvases:customViews,method:'3D 几何 + 2D 联合盲拼'}
   }
  }else if(ch===3){
   // Innovation 2: Physical Degradation Stress-Test (6px Bezel + Cross-Face Lighting) + Baseline vs LI-MGC+ECC
   const obs=observeDegraded(sets[theme],s.steps,{bezel:degBezel,lighting:degLight})
   if(inPlace&&job?.type==='pipeline'){
    job.meta={...job.meta,scrambledTiles:obs.tiles,bezel:degBezel,lighting:degLight}
    dirty=true
   }
   if(artSolver==='baseline_l2'){
    a=await solve({mode:'baseline_l2',borders:obs.rawEdges})
    pipeMeta={scrambledTiles:obs.tiles,bezel:degBezel,lighting:degLight,method:'基线 RGB L2 (无纠错)'}
   }else{
    a=await solve({mode:'li_mgc_ecc',rawEdges:obs.rawEdges,inEdges:obs.inEdges,deepEdges:obs.deepEdges,bezel:degBezel,lighting:degLight})
    pipeMeta={scrambledTiles:obs.tiles,bezel:degBezel,lighting:degLight,method:'自研 LI-MGC + 曝光归一化 + ECC'}
   }
  }else{
   a=await solve({borders:observe(sets[theme],s.steps)})
  }
  if(token!==epoch)return

  const initP=inPlace?(stayStep===0?1:0.25):0
  // Compute exact sticker accuracy vs ground truth for honest live CV diagnostics
  let exactCount=54,failed=false
  if(a.res){
   exactCount=0
   for(let i=0;i<54;i++)if(a.res[i]===4*actual[i][0]+actual[i][1])exactCount++
   const validSolve=!!a.valid&&exactCount===54&&state(s.steps.concat(a.moves)).every(([id,r],i)=>id===i&&r===0)
   failed=!validSolve
   if(failed){
    // NEVER kick user out to the 3D cube with a cryptic error: stay in the 54-tile view & show honest diagnostics!
    const slots=a.res.map(x=>[x>>2,x&3])
    s.slots=slots;s.route=[];s.note=(pipeMeta.method||'盲拼')+'（'+exactCount+'/54）'
    s.pipeMeta={...pipeMeta,gtSlots:actual,exactCount,valid:!!a.valid,failed:true}
    startPipeline(slots,stayStep,false,s.pipeMeta,initP)
    return
   }
  }

  let full=s.steps.concat(a.moves)
  if(ch===2?colorString(full)!==solved:!state(full).every(([id,r],i)=>id===i&&r===0))throw Error('校验未通过，请重新打乱。')
  if(a.res&&!actual.every(([k,r],i)=>a.res[i]===4*k+r))throw Error('图案朝向不唯一，请重新打乱或换一组建筑。')
  if(ch===3||ch===4)replay={steps:[...s.steps],moves:[...a.moves],note:'图案解法 · 同步转层'}
  s.route=a.moves;s.note=ch===5?(s.data.note||'A100 · 实验回放'):ch===2?'两阶段求解':pipeMeta.method||'接缝盲拼'
  if(a.res){
   s.slots=a.res.map(x=>[x>>2,x&3])
   s.pipeMeta={...pipeMeta,gtSlots:actual,exactCount,valid:true,failed:false}
   startPipeline(s.slots,stayStep,false,s.pipeMeta,initP)
  }else{
   job=null;playing=true;buildUI()
  }
 }catch(e){if(token===epoch){if(!inPlace||job?.type!=='pipeline')job=null;s.note=e.message;flash(e.message);updateControls()}}
}

let prev=0
function frame(t){
 requestAnimationFrame(frame)
 if(t-prev<15.5)return
 const dt=Math.min(.12,(t-prev)/1000);prev=t
 if(document.hidden||filmOpen||$('vlmLab').open||$('vlmArchModal')?.open||$('unetArchModal')?.open||$('studio').hidden||$('mirrorRoom').open||!$('vaultModal').hidden)return
 let v=+$('speed').value

 // Free-Roam 3D Explorer physics & dive-in camera
 if(roam.active){
  if(tourTime!==null){
   tourTime+=dt
   const a=tourTime*.21
   const distance=1.38+.67*Math.cos(a)
   roam.pos.set(Math.sin(a)*distance,-Math.cos(a)*distance,1.14+.7*Math.cos(a))
   roam.yaw=-a;roam.pitch=-Math.atan2(roam.pos.z-.05,distance)
   dirty=true
  }else if(roam.introP<1){
   roam.introP=clamp(roam.introP+dt/.75)
   const u=ease(roam.introP)
   roam.pos.lerpVectors(roam.startPos,roam.targetPos,u)
   roam.pitch=mix(roam.startPitch,roam.targetPitch,u)
   dirty=true
  }else if(roam.archAuto&&roam.siteId===2){
   roam.archP=clamp(roam.archP+dt/5.5)
   dirty=true
   if(roam.archP>=1){roam.archAuto=false;updateRoamHud()}
  }else if(roam.keys.size){
   const boost=roam.keys.has('ShiftLeft')||roam.keys.has('ShiftRight')?2.1:1
   const spd=(roam.siteId===campusId?.49:1.65)*boost*dt
   const fwdX=Math.sin(roam.yaw),fwdY=Math.cos(roam.yaw)
   const rightX=Math.cos(roam.yaw),rightY=-Math.sin(roam.yaw)
   let dx=0,dy=0,dz=0
   if(roam.keys.has('KeyW')||roam.keys.has('ArrowUp')){dx+=fwdX;dy+=fwdY}
   if(roam.keys.has('KeyS')||roam.keys.has('ArrowDown')){dx-=fwdX;dy-=fwdY}
   if(roam.keys.has('KeyD')||roam.keys.has('ArrowRight')){dx+=rightX;dy+=rightY}
   if(roam.keys.has('KeyA')||roam.keys.has('ArrowLeft')){dx-=rightX;dy-=rightY}
   if(roam.keys.has('KeyE')||roam.keys.has('Space'))dz+=1
   if(roam.keys.has('KeyQ')||roam.keys.has('KeyC'))dz-=1
   const hLen=Math.hypot(dx,dy)
   if(hLen>1e-4){roam.pos.x+=dx/hLen*spd;roam.pos.y+=dy/hLen*spd}
   if(dz)roam.pos.z+=dz*spd*.85
   // Smart spatial bounds
   roam.pos.z=Math.max(roam.siteId===campusId?.025:.08,Math.min(3.2,roam.pos.z))
   const rad=Math.hypot(roam.pos.x,roam.pos.y)
   if(rad>4.2){roam.pos.x*=4.2/rad;roam.pos.y*=4.2/rad}
   if(sites[roam.siteId]?.kind==='inferred'){
    roam.pos.y=Math.min(.32,roam.pos.y)
   }
   dirty=true
  }
  if(dirty){dirty=false;paint()}
  return
 }

 if(job?.type==='shuffle'){
  job.p+=dt*v*6
  if(job.p>=job.target.length){
   s.steps=job.target;if(ch===2){origin=[...s.steps];replay=null}if(isArt())replay=null;job=null;s.note=ch===5?'按 A100 实验打乱 · 可回放求解':'三维打乱完成 · '+s.steps.length+' 次转层';buildUI()
  }
  dirty=true
 }else if(job?.type==='pipeline'){
  const dur=job.step===2?2.6:job.step===1?1.9:1.6
  if(job.p<1){
   job.p=clamp(job.p+dt/dur)
   dirty=true
  }else if(job.auto){
   job.hold+=dt
   if(job.hold>=(job.step===2?1.2:1.45)){
    if(job.step<2)setPipelineStep(job.step+1)
    else finishPipelineTo3D()
   }
  }
 }else if(job?.type==='net'){
  job.p+=dt/2.4
  if(job.p>=1){job=null;playing=true;updateControls()}
  dirty=true
 }else if(job?.type==='fold'){
  job.p=clamp(job.p+dt/3.45)
  dirty=true
  if(job.p>=1){
   job=null
   if(ch===6&&activeCubeId){
    setCubeThumb(activeCubeId,renderThumb('custom',240))
   }
   updateControls()
  }
 }else if(job?.type==='fly'){
  job.p=clamp(job.p+dt/6);dirty=true
  if(job.p===1){
   changeSub('cube')
   if(!remain()){job={type:'pull',p:0,label:'真德雷古桥，回到魔方的正面。'};updateControls()}
  }
 }else if(job?.type==='pull'){
  job.p=clamp(job.p+dt/2.25);dirty=true
  if(job.p===1){job=null;updateControls()}
 }else if(playing){
  frac+=dt*v*1.52
  if(frac>=1){frac-=1;s.pos++;if(s.pos===s.route.length){playing=false;frac=0}updateControls()}
  dirty=true
 }
 if(spin&&!job&&!playing){az=ch?az+dt*.19:.51+.22*Math.sin(t*.00029);dirty=true}
 if(dirty){dirty=false;paint()}
}

function drawMirrorSigil(ctx,w,h,p){
 const alpha=Math.sin(p*pi)*.94
 if(alpha<=.01)return
 const cx=w*.5,cy=h*.48,R=Math.min(w,h)*mix(.44,.27,ease(p))
 ctx.save()
 ctx.translate(cx,cy)
 ctx.globalAlpha=alpha
 const glow=ctx.createRadialGradient(0,0,0,0,0,R*1.65)
 glow.addColorStop(0,'#103b53ee');glow.addColorStop(.62,'#0a344caa');glow.addColorStop(1,'#0a344c00')
 ctx.fillStyle=glow;ctx.fillRect(-w,-h,w*2,h*2)
 ctx.strokeStyle='#ffcf52'
 ctx.shadowColor='#ffd08a';ctx.shadowBlur=7
 for(let j=0;j<6;j++){
  const start=j*pi/3+p*pi*.74
  ctx.beginPath()
  for(let k=0;k<=48;k++){
   const a=start+k*.024,r=R*(1.37-.014*k)
   ctx.lineTo(r*Math.cos(a),r*Math.sin(a))
  }
  ctx.stroke()
  ctx.fillStyle='#fff6cf';ctx.fillRect(R*1.37*Math.cos(start)-3,R*1.37*Math.sin(start)-3,6,6)
 }
 ctx.lineWidth=Math.max(1.5,w/720)
 // Outer compass circle + rotating Mirror Dimension squares
 ctx.beginPath();ctx.arc(0,0,R,0,pi*2);ctx.stroke()
 ctx.beginPath();ctx.arc(0,0,R*.82,0,pi*2);ctx.stroke()
 for(let k=0;k<2;k++){
  ctx.save()
  ctx.rotate((k?1:-1)*p*pi*.85+k*pi/4)
  const s=R*.64
  ctx.strokeRect(-s,-s,s*2,s*2)
  ctx.restore()
 }
 // Radial folding ticks
 for(let i=0;i<24;i++){
  const a=i*pi/12+p*.4
  const r0=R*.82,r1=R*(i%3===0?1.04:.93)
  ctx.beginPath();ctx.moveTo(Math.cos(a)*r0,Math.sin(a)*r0);ctx.lineTo(Math.cos(a)*r1,Math.sin(a)*r1);ctx.stroke()
 }
 ctx.restore()
}

function paint(){
 const r=canvas.getBoundingClientRect(),d=Math.min(2,Math.max(1.2,devicePixelRatio),1500/Math.max(1,r.width))
 const w=Math.round(r.width*d),h=Math.round(r.height*d)
 if(w<2||h<2)return
 if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
 g.clearRect(0,0,w,h)

 // Free-Roam 3D Viewport
 if(roam.active){
  const sky=g.createLinearGradient(0,0,0,h)
  if(roam.xray>0){
   sky.addColorStop(0,'#08141c');sky.addColorStop(.55,'#112a36');sky.addColorStop(1,'#071118')
  }else{
   sky.addColorStop(0,'#749fb4');sky.addColorStop(.58,'#e7dec9');sky.addColorStop(1,'#476067')
  }
  g.fillStyle=sky;g.fillRect(0,0,w,h)
  let opts
  if(roam.archAuto&&roam.siteId===2){
   const ap=approach(ease(roam.archP))
   opts={kind:roam.xray===0?'arch':kind(),f:roam.xray===0?-1:roam.faceIdx,eye:ap.eye,look:ap.look,fov:ap.fov,xray:roam.xray,siteId:2,clay:clayMode}
  }else{
   const lookDir=vec(Math.sin(roam.yaw)*Math.cos(roam.pitch),Math.cos(roam.yaw)*Math.cos(roam.pitch),Math.sin(roam.pitch))
   opts={kind:kind(),f:roam.faceIdx,eye:roam.pos,look:roam.pos.clone().add(lookDir),fov:54,xray:roam.xray,siteId:roam.siteId,y:.5,clay:clayMode}
  }
  resize(w,h);g.drawImage(render(opts),0,0)
  return
 }

 if(job?.type==='pipeline'){
  const faceNames=ch===6?faces.split('').map((_,f)=>sites[ids[order.indexOf(f)]]?.n||faces[f]+' 面'):null
  const displayImgs=job.meta?.displayImages||(ch===6?(customViews||papers):sets[theme])
  const boxH=(ch===3||ch===6)?h*.765:h*.835
  drawBlindStep(g,displayImgs,job.slots,job.step,job.p,[w*.022,h*.022,w*.956,boxH],{...job.meta,faceNames,method:job.meta?.method||s.note,movesCount:s.route.length})
  return
 }
 if(job?.type==='net'){
  net(g,ch===6?(customViews||papers):sets[theme],job.slots,clamp((job.p-.14)/.7),[w*.035,h*.06,w*.93,h*.88],true)
  return
 }
 if(sub==='photo'){
  let im=photos[viewIndex],k=Math.min(w*.92/im.width,h*.84/im.height)
  g.drawImage(im,(w-im.width*k)/2,(h-im.height*k)/2,im.width*k,im.height*k);return
 }
 const solo=one>=0,natural=ch>=5&&!preview
 const base=!ch?(cinema()?6.26:7.05):intro()?4.15:solo?(natural?5.1:4.5):natural?7.95:6.5
 let opts={kind:intro()?sub:kind(),f:one,az,el,span:base*Math.max(1,h/w*1.06)/zoom*(spread?1.12:1),
  pan:natural?.39:.1,spread:spread?.22:0,level:level(),y:solo?.465:.48,moves:!ch&&cinema()?opening:activeMoves(),next:s.route[s.pos],portion:frac,fold:1,clay:ch===6&&clayMode}
 if(job?.type==='shuffle')Object.assign(opts,{moves:job.target.slice(0,job.p|0),next:job.target[job.p|0],portion:job.p%1})
 if(job?.type==='fold'){
  const u=ease(job.p)
  drawMirrorSigil(g,w,h,job.p)
  opts.fold=job.p
  opts.az=.65-1.23*(1-u)
  opts.el=.44+.12*(1-u)
  opts.span*=mix(1.97,1,u)
  opts.moves=[];opts.next=''
 }
 if(job?.type==='pull'){
  const u=ease(job.p)
  opts.az=.65*u;opts.el=.44*u;opts.span*=mix(.56,1,u)
 }
 if(job?.type==='fly'){
  const sky=g.createLinearGradient(0,0,0,h)
  sky.addColorStop(0,'#86abb8');sky.addColorStop(.64,'#ede2c9');sky.addColorStop(1,'#4d676d')
  g.fillStyle=sky;g.fillRect(0,0,w,h);opts=approach(ease(job.p))
 }
 resize(w,h);g.drawImage(render(opts),0,0)
 if(job?.type==='fold'){
  const pulse=Math.max(0,1-Math.abs(job.p-.895)*10)
  if(pulse){
   g.save();g.globalAlpha=pulse*.32;g.fillStyle='#fff0be'
   g.fillRect(0,0,w,h);g.restore()
  }
 }
}

new ResizeObserver(()=>{dirty=true}).observe(canvas)
function scale(k){zoom=Math.max(.6,Math.min(3,zoom*k));dirty=true}
on('plusZ',()=>scale(1.16));on('minusZ',()=>scale(1/1.16))
on('focus',()=>{homeView();spin=spread=false;updateControls()})
on('rotate',()=>{spin=!spin;updateControls()})
on('explode',()=>{spread=!spread;updateControls()})
canvas.onwheel=e=>{
 e.preventDefault()
 if(roam.active){
  interruptFlight()
  roam.pos.z=Math.max(.025,Math.min(3.2,roam.pos.z-e.deltaY*(roam.siteId===campusId?.0004:.0012)))
  dirty=true;return
 }
 scale(Math.exp(-e.deltaY*.001))
}
canvas.ondblclick=()=>{if(roam.active)resetRoamPose();else homeView()}
let pointer
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);pointer=e;spin=false;$('rotate').classList.remove('on')}
canvas.onpointermove=e=>{
 if(e.pointerId!==pointer?.pointerId)return
 const dx=e.clientX-pointer.clientX,dy=e.clientY-pointer.clientY
 if(roam.active){
  interruptFlight()
  roam.yaw+=dx*.0062
  roam.pitch=Math.max(-1.22,Math.min(1.12,roam.pitch-dy*.0055))
  pointer=e;dirty=true;return
 }
 az-=dx*.009;el=Math.min(1.56,Math.max(-1.56,el+dy*.008))
 pointer=e;dirty=true
}
canvas.onlostpointercapture=()=>pointer=null

on('export',()=>{
 const a=document.createElement('a')
 a.href=blob(exportCube(kind(),level()),'model/gltf-binary');a.download='CUBE-'+(isArt()?theme+'-'+Math.round(level()*100):kind())+'.glb'
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000);dirty=true;flash('已导出复原态模型 · GLB')
})
on('fullscreen',async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}catch{flash('请使用浏览器的全屏模式。')}})

const notes=[
 ['方寸世界 · 计算机视觉与记忆宫殿','从一颗实体魔方出发，沿 2D 感知 → 无原图分步盲拼 → 2.5D 单目深度 → 多视角 3D 重建的视觉链路，将 '+sites.length+' 处真实建筑装进方寸之间；每一颗由你挑选并收藏下来的世界魔方，都是一座随身携带的「记忆宫殿」。','现场操作','底栏直达六章，顶栏随时打开「记忆宫殿」收藏台切换多座宫殿。第 03/06 章盲拼支持四步拆解演示（54 张乱图 → 接缝匹配 → 拼回六面 → 魔方复原）；进入任意三维建筑后可用 WASD + 鼠标自由飞行，按 Tab 实时透视实景 / 3×3 切缝线框 / 三维点云。'],
 ['01 物理钥匙 · 从像素到 54 格','识别工作台支持相机实时录入、6 色校准与手动修色，已在单屏内集成所有核心控件。在线模式支持 YOLO-Pose 与三面检测；离线模式运行项目导出的单面角点 ONNX 模型，在浏览器本地推理。','识别和校验','四个角点确定单应变换，把透视四边形校正为正方形并读出 9 格颜色。按 U、R、F、D、L、B 排列 54 格空间槽位。','示例图','实拍示例来自 Cemrecan Yurtman（Unsplash），六面样例为独立合法状态。'],
 ['02 空间秩序 · 从 54 格到群论转层','检查棱块、角块的置换奇偶性与朝向合法性后，通过层先法或两阶段算法（Cube.js / Kociemba）求解。','状态交接','用求解动作逆序重建三维姿态。单色中心自转角无法由纯色确定，切换为图像与三维建筑后以同一串刚体转层精准同步。'],
 ['03 记忆碎片 · 无原图 3D 超魔方盲拼','不给原图，仅给打乱后的 54 块贴片。右侧实验室支持实时开启 +6px 物理黑缝（真实裁除跨缝 12.5% 像素并绘制实体塑料黑框）与跨面光照偏移，并在同一组打乱下对比「基线 RGB L2 (无纠错)」与「自研 LI-MGC + ECC」。','核心原创算法与消融基准','我们自研了仿射光照不变梯度接缝 LI-MGC（感知对立色空间 + Z-norm + 内向梯度黑缝外推）与 O(1) 4-不变量超魔方 ECC（中心自转和奇偶 ≡ 棱块置换奇偶）。Python 后端 50 轮消融评测显示：6px 黑边场景将基线 L2 的 0% 提升至 100%，黑边+跨面光照偏移场景从 12.0% 提升至 94.0%。'],
 ['04 单目纵深 · 从一张照片到浮雕','选择同一张图，分别观察桥拱、树梢和前景轮廓在不同深度图中的变化。亮处更靠近观察者。深度只记录每条视线上的一个表面，因此桥洞背后的空间还需要多视角重建。','TinyDepthNet v3','192×192 的残差 U-Net 同时学习相对深度、多尺度梯度和表面法向。自训版从随机权重开始，使用 112 处建筑的 7,168 张渲染图和 1,800 张传感器图。蒸馏版在此基础上加入 9,469 张由 DA2-S 标注的照片。两版均加载已计算的展图深度，可随时切回浏览器推理的 v2 或传统 CV。','如何读对照图','在留出的 27 座建筑、270 个视角上，v2、自训 v3、蒸馏 v3 与渲染深度的平均相关系数分别为 0.846、0.918、0.917。面板里的 r 只描述当前画面与 DA2 参考图的一致程度，无法验证真实距离。'],
 ['05 构筑殿堂 · 多视角 MVS 与手写纹理烘焙','真德雷古桥由 135 张已标定实拍照片经 PatchMatch 稠密立体匹配融合出 373 万彩色点云（ETH3D 基准定量评测误差 10.63 mm），再经 Poisson 曲面重建生成水密网格。','原创 C++ 纹理烘焙与重心坐标剖切','我们手写了 C++17 多视角软件 Z-Buffer 遮挡感知纹理烘焙器（bake.cpp），防止墙体穿透采样；随后将建筑精确剖切为 9 块三维魔方切片，并用三角形重心坐标（cut.py）无损传递 UV 贴图，让整座古桥可随魔方旋转且支持第一人称穿桥与点云透视。','数据来源','FUNES.WORLD Research Team · Open 3D Architecture Dataset，CC BY-NC 4.0。'],
 ['06 记忆宫殿 · '+sites.length+' 处地标与 3D 地球','支持在真实 3D 地球仪与平面地图间一键切换，从 '+sites.length+' 处全球建筑（含上海科技大学校园与浦江两岸）中挑选 6 座构筑并永久收藏你的专属记忆宫殿。','原创突破 · 无纹理纯 3D 几何盲拼（0 RGB · 0 预训练权重）','剥离纹理后，沿 216 条有向边采样高程、坡度与表面法向。在每条切缝的局部坐标系中比较相邻曲面，再用匈牙利算法与魔方群约束核对 26 个块的位置和朝向。也可以选择「3D+2D 联合」，把纹理线索加入匹配。','多源三维重建构成','15 处多视角摄影测量（MVS），38 处 IGN / USGS 实测机载激光点云（LiDAR），87 处 DA3-LARGE 深度估计 + SegFormer 语义分割实体化补全，上海 7 处采用 OpenStreetMap 建筑轮廓与程序化建模。']
]
function tech(){
 let [title,...a]=notes[ch];txt('techTitle',title)
 let b=$('techBody');b.innerHTML=a.map((x,i)=>i%2?'<h3>'+x+'</h3>':'<p>'+x+'</p>').join('')
 if(ch===6){
  const credits=document.createElement('details');credits.innerHTML='<summary>照片与测绘来源</summary>'
  for(const s of sites)for(const shot of s.refs||[s.shot]){
   const c=photoCredits[shot],link=document.createElement('a')
   link.href=c?.source||(s.aerial?'https://geoservices.ign.fr/bdortho':s.url)
   link.target='_blank';link.rel='noreferrer';link.textContent=s.n+' · '+(s.kind==='designed'?'© OpenStreetMap contributors · ODbL 1.0':c?[c.author,c.license].filter(Boolean).join(' · ')||'Wikimedia Commons':s.aerial?'© IGN · Licence Ouverte 2.0':'FUNES.WORLD · CC BY-NC 4.0')
   credits.append(link,document.createElement('br'))
  }
  credits.insertAdjacentHTML('afterbegin','<a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap 数据许可</a><br>')
  b.append(credits)
 }
 if(ch===1){
  const c=document.createElement('canvas');c.width=720;c.height=310;const p=c.getContext('2d')
  p.drawImage(sample,240,710,1040,850,0,0,380,310);p.drawImage(rectified,410,5,300,300);b.prepend(c)
 }
 $('drawer').scrollTop=0;show('scrim',true);$('closeTech').focus()
}
on('scanTech',tech);on('tech',tech);on('closeTech',()=>show('scrim',false));on('scrim',e=>{if(e.target===$('scrim'))show('scrim',false)})

const film=$('movie'),filmSection=$('filmSection')
const filmChapters=[
 [0,'Worlds Within'],[6,'YOLO · Photos'],[13,'VLM · Video'],[20,'Selected clips'],[25,'20 moves'],[32,'Picture cube'],[38,'Lighting test'],
 [44,'Depth'],[52,'Two views'],[57,'Point cloud'],[65,'Selimiye'],[71,'Geometry'],
 [80.5,'Edge profiles'],[86,'Tile matching'],[90,'Reassembly'],[95,'Credits']
]
const filmTime=t=>[Math.floor(t/60),Math.floor(t%60)].map(n=>String(n).padStart(2,'0')).join(':')
for(const [t,name] of filmChapters)filmSection.add(new Option(filmTime(t)+'  '+name,String(t)))
filmSection.onchange=()=>{
 const start=Number(filmSection.value)
 // Seek just beyond the cut so a paused demonstration lands on a visible frame.
 film.currentTime=start+(start===71?.8:start===95?1.1:.52)
 revealPlayer()
}
let fadeTimer
function revealPlayer(){
 $('player').classList.remove('fade')
 clearTimeout(fadeTimer)
 if(!film.paused)fadeTimer=setTimeout(()=>$('player').classList.add('fade'),2100)
}
function playMovie(){
 film.play().catch(e=>{
  if(filmOpen&&e.name!=='AbortError')flash('短片无法播放，请检查视频文件或浏览器格式支持。')
 })
}
$('yoloFootage').onclick=()=>{
 $('vlmLab').close()
 openFilm(6)
}
$('vlmFootage').onclick=()=>{
 $('vlmLab').close()
 openFilm(13)
}
function openFilm(at=0){
 if(roam.active)exitRoam(false)
 if(ch===1&&ready)scanner().scanPause()
 filmOpen=true;show('theater',true)
 if(!film.hasChildNodes()&&!film.src){
  if($('filmData'))film.src=blob(bytes('filmData'),'video/webm')
  else for(const ext of ['mp4','webm']){
   const source=document.createElement('source')
   source.src='/cube/CUBE.'+ext+(film.dataset.version?'?v='+film.dataset.version:'')
   source.type=ext==='mp4'?'video/mp4; codecs="avc1.640028, mp4a.40.2"':'video/webm; codecs="vp9, opus"'
   film.append(source)
  }
 }
 film.currentTime=typeof at==='number'?at:0
 playMovie()
}
function toggleFilm(){if(film.paused)playMovie();else film.pause()}
function exitFilm(){
 filmOpen=false;film.pause();show('theater',false);dirty=true
 if(ch===1&&ready)scanner().scanResume()
}
film.onloadedmetadata=()=>{if(Number.isFinite(film.duration)&&film.duration>0)$('timeline').max=film.duration}
film.ontimeupdate=()=>{
 const t=film.currentTime
 $('timeline').value=t
 txt('clock',filmTime(t))
 const i=filmChapters.findLastIndex(([start])=>start<=t)
 if(i>=0&&filmSection.selectedIndex!==i)filmSection.selectedIndex=i
}
film.onplay=()=>{txt('pauseFilm','Pause');revealPlayer()}
film.onpause=()=>{txt('pauseFilm','Play');revealPlayer()}
film.onended=()=>txt('pauseFilm','Replay')
$('theater').onpointermove=revealPlayer
film.onclick=toggleFilm
on('filmBtn',openFilm);on('pauseFilm',toggleFilm);on('exitFilm',exitFilm)
on('mute',()=>{film.muted=!film.muted;txt('mute',film.muted?'Unmute':'Mute')})
$('timeline').oninput=e=>film.currentTime=+e.target.value

const roamNavKeys=new Set(['KeyW','KeyA','KeyS','KeyD','KeyQ','KeyE','KeyC','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space','ShiftLeft','ShiftRight'])
addEventListener('keydown',e=>{
 if($('mirrorRoom').open||$('spinLab').open||$('vlmLab').open)return
 if(e.key==='Escape'){
  if($('more').open){$('more').open=false;return}
  if(filmOpen)exitFilm()
  else if(!$('vaultModal').hidden)closeVault()
  else if(roam.active)exitRoam(false)
  else show('scrim',false)
  return
 }
 if(e.target.matches('input,select,textarea')||!$('scrim').hidden||!$('vaultModal').hidden)return
 if(roam.active){
  if(e.code==='Tab'){e.preventDefault();cycleXray();return}
  if(e.code==='KeyM'){e.preventDefault();toggleRoamClay();return}
  if(e.code==='KeyR'){e.preventDefault();resetRoamPose();updateRoamHud();return}
  if(/^Digit[1-6]$/.test(e.code)){
   const idx=+e.code[5]-1
   if(roam.siteId===campusId){campusStop(idx+1);return}
   const f=ch===6?order[idx]:idx
   enterRoam(f);return
  }
  if(roamNavKeys.has(e.code)){e.preventDefault();interruptFlight();roam.keys.add(e.code)}
  return
 }
 if(filmOpen){if(e.code==='Space'){e.preventDefault();toggleFilm()}return}
 if(job?.type==='pipeline'){
  if(e.code==='Space'||e.code==='ArrowRight'){e.preventDefault();$('cvNext').click()}
  else if(e.code==='ArrowLeft'&&job.step>0){e.preventDefault();job.auto=false;setPipelineStep(job.step-1)}
  return
 }
 if($('playerBar').hidden||$('studio').hidden)return
 if(['Space','ArrowLeft','ArrowRight'].includes(e.code)){e.preventDefault();$(e.code==='Space'?'start':e.code==='ArrowLeft'?'prev':'next').click()}
})
addEventListener('keyup',e=>{roam.keys.delete(e.code)})
addEventListener('blur',()=>{roam.keys.clear()})

updateVaultBadge()
go(0);show('loading',false);requestAnimationFrame(frame)

if(location.pathname==='/exhibit'&&location.hash==='#live')loadLiveResult()
if(location.hash==='#vlm')openVlm()
