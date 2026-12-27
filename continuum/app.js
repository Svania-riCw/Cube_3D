import {$,faces,clamp,mix,ease,pic,bytes,blob,sets,select,gallery,palette,render,resize,photos,order,rot,ensureSites,setJourney,exportCube,heritage} from './core.js'
import {film,net,state,approach,sample,rectified,a100} from './sequence.js'
import {setupMap} from './map.js'
import {observe} from '../journey/observe.js'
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
const chapters=[['识别魔方','CAPTURE','scan'],['颜色复原','SOLVE','cube'],['图案盲拼','PATTERN','art'],['立体浮雕','RELIEF','layers'],['建筑重建','REBUILD','arch'],['世界地图','ATLAS','world']]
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
let ch=0,s=sessions[0],theme='bridge',depth=1,sub='cube',one=-1,ids=[],papers,preview=false,finale=false
let az=.68,el=.47,zoom=1,spin=true,spread=false,dirty=true,playing=false,frac=0,job=null,epoch=0,
 filmOpen=false,loading=false,ready=false,map,viewIndex=0,recordIndex=0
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
const museum=trials.trials.filter(t=>t.verified).sort((a,b)=>a.moves.length-b.moves.length)
const isArt=()=>ch===3||ch===4
const kind=()=>!ch?'cover':ch<3?'color':ch<5?'art':ch===5?'real':preview?'paper':'custom'
const level=()=>ch===3?0:ch===4?depth:1
const remain=()=>s.steps.length&&(s.route.length===0||s.pos<s.route.length)
const activeMoves=()=>s.steps.concat(s.route.slice(0,s.pos))
const intro=()=>ch===5&&sub!=='cube'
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
function go(n,fromScan=false,assembled=false){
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
 if(n===6&&!assembled){map??=setupMap(updateMap,assemble,flash);map.open();return}
 palette(n===2?['#f8fafc','#dc2626','#16a34a','#facc15','#f97316','#2563eb']:undefined)
 if(isArt())select(theme)
 buildUI()
}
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
async function assemble(a){
 const version=++revision
 try{await ensureSites(a)}catch{flash('模型载入失败，请检查文件完整性。');return}
 if(version!==revision||ch!==6||finale)return
 ids=a;papers=setJourney(a);sessions[6]=empty();go(6,false,true)
}
function buildUI(){
 const headlines=[
 ['计算机视觉　 /　 CUBE 3 × 3','方寸世界','同一局打乱，能拼回一座桥吗？\n从手里的魔方出发，穿过照片里的桥洞。'],[],
 ['02　/　SOLVE','先拼回颜色','相机把六面读成 54 格颜色。播放解法，看看每一面如何归位。如果把同色的九格换成一张桥的照片呢？'],
 ['03　/　PATTERN',theme==='bridge'?'拼回一座桥':'拼回一幅画','同色的两格看起来一样，照片上的两块石头却各有位置和方向。只给出碎片的边缘，能把它们拼回去吗？'],
 ['04　/　RELIEF',theme==='bridge'?'桥洞在哪儿？':'让画面起伏',theme==='bridge'?'给整张照片估计深度，再切成九块。拖到侧面看，桥洞也有一层表面。要从桥下穿过去，还缺什么？':'先估计整幅画的相对深度，再切成九块。拖动高度滑杆，对照平面和浮雕。'],
 ['05　/　RECONSTRUCTION','穿过一座桥','浮雕记录表面的高低。要看清桥拱下方的结构，就要从多个角度观察同一座桥。'],
 ['06　/　ATLAS','我的六面世界',(ids.every(i=>sites[i].model)?'六处建筑，共用一套转层。':ids.filter(i=>sites[i].model).length+' 处三维重建，'+ids.filter(i=>!sites[i].model).length+' 枚浮雕。')+'切换到邮戳，观察每块的接缝。拼回邮戳的同一串转动，也能让六面建筑归位。']
 ][ch]
 let [over,title,lead]=headlines
 if(intro()){
  title=({photo:'环视古桥',cloud:'从照片到点云',arch:'桥拱之下',fly:'穿过桥洞'})[sub]
  lead=({photo:'真德雷古桥的 135 张实拍照片中，这六个视角记录了桥面、石拱和河床。',cloud:'不同视角下匹配到的同一个点，能帮我们估计相机位置与空间坐标。拖动点云，看看桥洞。',arch:'把空间采样连成三角网格，再从照片中取回石头的颜色。现在可以从下方看见拱顶。',fly:'沿河床穿过拱门，再退回魔方，看看整座桥怎样被切成九块。'})[sub]
 }
 txt('over',over);txt('title',title);txt('lead',lead)
 const opts=$('options'),work=$('work');opts.replaceChildren();work.replaceChildren()
 work.className='row'+(ch?' smallBtn':'')
 if(!ch){
  button(work,'开始识别　→',()=>go(1),'main').id='enter'
  button(work,svg('play')+' 观看短片',openFilm)
 }
 if(isArt()){
  let block=document.createElement('div');block.id='themes';opts.append(block)
  for(let [k,v] of Object.entries(modes)){
   let b=button(block,v,async()=>{
    if(k===theme)return
    stop();const token=epoch;txt('status','载入整面图像…')
    await gallery(k);if(token!==epoch)return
    dissolve();select(k);theme=k;dirty=true
    if(s.steps.length){replay=null;s.steps=activeMoves();s.pos=0;s.route=[];s.note='';if(state(s.steps).every(([id,r],i)=>id===i&&!r))s.steps=[]}
    buildUI()
   },theme===k?'sel':'')
   b.dataset.theme=k
   let c=document.createElement('canvas');c.width=224;c.height=120;c.getContext('2d').drawImage(thumbs[k],0,-52,224,224);b.prepend(c)
  }
  if(ch===4){
   opts.insertAdjacentHTML('beforeend','<label class="rail">浮雕高度<input id="height" type="range" min="0" max="125" value="'+Math.round(depth*100)+'"><output id="percent">'+Math.round(depth*100)+'%</output></label>')
   $('height').oninput=e=>{depth=+e.target.value/100;txt('percent',e.target.value+'%');dirty=true}
  }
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
  button(work,ch===2?'计算解法':ch===5?'回放求解':'现场盲拼',compute).id='solve'
  if(ch===5||ch===6){
   const btn=button(work,ch===5&&replay?'复用图案解法':'沿用同一局',()=>{
    stop();one=-1;spin=spread=false;homeView()
    const steps=replay?.steps||origin
    const data=ch===5?(replay||{moves:inverse(steps),note:'逆转演示'}):null
    Object.assign(s,empty(),{steps:[...steps],data,note:ch===6?'同局打乱 · 通过邮戳重新盲拼':data.note})
    buildUI();compute()
   },'main')
   btn.id='reuse'
  }
  if(ch===6)button(work,preview?'查看立体':'查看邮戳',()=>{preview=!preview;dirty=true;buildUI()}).id='flip'
  if(ch===3&&sessions[2].source&&sessions[2].source!==solved)
   button(work,'沿用识别状态',()=>{stop();replay=null;Object.assign(s,empty(),{steps:[...sessions[2].original],note:'沿用六面配色 · 中心朝向由转层确定'});one=-1;homeView();buildUI()})
  if(s.steps.length)button(work,'重置',()=>{stop();Object.assign(s,empty());buildUI()},'clean').id='reset'
 }
 const next=[null,null,'用同一局拼照片', '从平面到浮雕', theme==='bridge'?'从浮雕走进古桥':'看看古桥的浮雕', '在地图上选六处', '返回地图换站'][ch]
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
 const visible=ch>=3&&!intro()&&!remain()&&!job&&!playing
 show('faces',visible);show('stageHint',!visible&&sub!=='fly'&&sub!=='photo'&&!job)
 if(!visible)return
 for(let i=-1;i<6;i++){
  let f=i<0?-1:ch===6?order[i]:i
  let b=button(row,i<0?'全景':ch===5?sites[f].n:ch===6?sites[ids[i]].n:faces[i]+' 面',()=>{
   dissolve();one=f;homeView();spin=false;updateControls()
  },one===f?'sel':'')
  b.dataset.face=f
 }
}
function updateControls(){
 const n=s.route.length,pos=s.pos,busy=!!job,transport=!!n&&!intro()&&!busy
 show('work',!!$('work').childElementCount)
 show('playerBar',transport);show('moves',transport);show('status',ch>0)
 if($('solve')){
  $('solve').disabled=busy||playing||!s.steps.length||!!n
  $('shuffle').disabled=busy||playing
  if($('reuse'))$('reuse').disabled=busy||playing
  if(ch===3&&remain()&&!n){$('shuffle').classList.remove('main');$('solve').classList.add('main')}
  if(ch===3&&remain())txt('advance',(n?'查看浮雕进度':'先用接缝盲拼')+'　→') 
  if(ch===3&&!remain())txt('advance','从平面到浮雕　→')
 }
 show('export',!!ch&&!intro());show('explode',!intro())
 $('rotate').classList.toggle('on',spin);$('explode').classList.toggle('on',spread)
 $('stage').classList.toggle('flat',sub==='photo'||sub==='fly'||job?.type==='net')
 document.querySelector('.toolbox').hidden=['photo','fly'].includes(sub)||job?.type==='net'
 faceBar()
 if(!ch)return
 if($('solve'))$('solve').hidden=!!n
 let message=job?.label||s.note
 if(!message)message=ch===2?'六面已复原':ch===5?'6 处实景重建　·　1,133 张照片':ch===6?'点「沿用同一局」，观察六面怎样归位。':ch===4?'拖动魔方，或点选一面观察侧影。':'先打乱魔方，再用 54 块图案做盲拼。'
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
  message=a.n+' · '+(a.kind==='inferred'?a.views+' 张实拍推断 · 遮挡处为估计':a.kind==='laser'?'激光点云 · 立面为近似纹理':a.views+' 张实拍 · 多视角摄影测量')
 }
 txt('status',message)
 dirty=true
}
function seek(i){playing=false;frac=0;one=-1;s.pos=Math.max(0,Math.min(s.route.length,i));updateControls()}
on('prev',()=>seek(s.pos-1));on('next',()=>seek(s.pos+1))
on('start',()=>{if(s.pos===s.route.length)seek(0);playing=!playing;updateControls()})
function shuffle(){
 stop();one=-1;spread=false;homeView();spin=false
 let data=ch===5?museum[recordIndex++%museum.length]:null
 Object.assign(s,empty(),{data})
 job={type:'shuffle',p:0,target:data?.scramble||randomMoves(ch===2?12:8),label:'正在转层…'}
 buildUI()
}
async function compute(){
 const token=++epoch
 job={type:'wait',label:ch===2?'正在计算合法转层…':ch===5?'核对转层记录…':'正在匹配 216 条边，检查棱块和角块…'}
 updateControls()
 try{
  let a=ch===5?s.data:await solve(ch===2?{colors:colorString(s.steps)}:{borders:observe(ch===6?papers:sets[theme],s.steps)})
  if(token!==epoch)return
  let full=s.steps.concat(a.moves),actual=state(s.steps)
  if(ch===2?colorString(full)!==solved:!state(full).every(([id,r],i)=>id===i&&r===0))throw Error('校验未通过，请重新打乱。')
  if(a.res&&!actual.every(([k,r],i)=>a.res[i]===4*k+r))throw Error('图案朝向不唯一，请换一套图案。')
  if(ch===3||ch===4)replay={steps:[...s.steps],moves:[...a.moves],note:'图案解法 · 同步转层'}
  s.route=a.moves;s.note=ch===5?(s.data.note||'A100 · 实验回放'):ch===2?'两阶段求解':ch===6?'邮戳盲拼':'接缝盲拼'
  if(a.res)job={type:'net',p:0,slots:a.res.map(x=>[x>>2,x&3]),label:'54 / 54　接缝匹配完成 · 展开核对'}
  else{job=null;playing=true}
  updateControls()
 }catch(e){if(token===epoch){job=null;s.note=e.message;updateControls()}}
}
let prev=0
function frame(t){
 requestAnimationFrame(frame)
 const dt=Math.min(.12,(t-prev)/1000);prev=t
 if(document.hidden||filmOpen||$('studio').hidden)return
 let v=+$('speed').value
 if(job?.type==='shuffle'){
  job.p+=dt*v*6
  if(job.p>=job.target.length){
   s.steps=job.target;if(ch===2){origin=[...s.steps];replay=null}if(isArt())replay=null;job=null;s.note=ch===5?'按 A100 实验打乱 · 可回放求解':'打乱完成 · '+s.steps.length+' 次转层';updateControls()
  }
  dirty=true
 }else if(job?.type==='net'){
  job.p+=dt/2.5
  if(job.p>=1){job=null;playing=true;updateControls()}
  dirty=true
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
function paint(){
 const r=canvas.getBoundingClientRect(),d=Math.min(2,Math.max(1.2,devicePixelRatio),1500/Math.max(1,r.width))
 const w=Math.round(r.width*d),h=Math.round(r.height*d)
 if(w<2||h<2)return
 if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
 g.clearRect(0,0,w,h)
 if(job?.type==='net'){net(g,ch===6?papers:sets[theme],job.slots,clamp((job.p-.14)/.7),[w*.035,h*.06,w*.93,h*.88]);return}
 if(sub==='photo'){
  let im=photos[viewIndex],k=Math.min(w*.92/im.width,h*.84/im.height)
  g.drawImage(im,(w-im.width*k)/2,(h-im.height*k)/2,im.width*k,im.height*k);return
 }
 const solo=one>=0,natural=ch>=5&&!preview
 const base=!ch?7.05:intro()?4.15:solo?(natural?5.1:4.5):natural?7.95:6.5
 let opts={kind:intro()?sub:kind(),f:one,az,el,span:base*Math.max(1,h/w*1.06)/zoom*(spread?1.12:1),
  pan:natural?.39:.1,spread:spread?.22:0,level:level(),y:solo?.465:.48,moves:activeMoves(),next:s.route[s.pos],portion:frac}
 if(job?.type==='shuffle')Object.assign(opts,{moves:job.target.slice(0,job.p|0),next:job.target[job.p|0],portion:job.p%1})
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
}
new ResizeObserver(()=>{dirty=true}).observe(canvas)
function scale(k){zoom=Math.max(.6,Math.min(3,zoom*k));dirty=true}
on('plusZ',()=>scale(1.16));on('minusZ',()=>scale(1/1.16))
on('focus',()=>{homeView();spin=spread=false;updateControls()})
on('rotate',()=>{spin=!spin;updateControls()})
on('explode',()=>{spread=!spread;updateControls()})
canvas.onwheel=e=>{e.preventDefault();scale(Math.exp(-e.deltaY*.001))};canvas.ondblclick=homeView
let pointer
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);pointer=e;spin=false;$('rotate').classList.remove('on')}
canvas.onpointermove=e=>{
 if(e.pointerId!==pointer?.pointerId)return
 az-=(e.clientX-pointer.clientX)*.009;el=Math.min(1.56,Math.max(-1.56,el+(e.clientY-pointer.clientY)*.008))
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
 ['同一个魔方，四种信息','从相机图像中读出颜色，转层求解。把颜色换成画面，还要找回每块的位置和朝向。给画面增加高度，就能观察浮雕。最后用多视角照片重建整座建筑。','现场操作','底栏可直达六章。拖动旋转，滚轮缩放，单击右侧四格图标拆开拼块。用空格控制复原播放，左右方向键单步检查。'],
 ['从像素到 54 格','原识别工作台可以标定颜色、录入六面和手动修色。相机服务支持自动录入与三面检测。浏览器模式使用项目导出的单面角点模型，在本机运行 ONNX 推理。','识别和校验','四个角点确定单应变换，把透视下的四边形映射到正方形，再读出九格。按 U、R、F、D、L、B 排列六面。拍 U 面时让 B 面朝上，拍 D 面时让 F 面朝上，其余四面让 U 面朝上。','示例图','实拍示例来自 Cemrecan Yurtman（Unsplash），四角已微调。六面样例是独立的合法数字状态。'],
 ['从 54 格到一串转动','通过棱块、角块的组合和朝向检查状态是否合法。原工作台可选层先法或两阶段求解。离线工作台用 Cube.js 在独立线程中求解。','读懂公式','U、R、F、D、L、B 依次为上、右、前、下、左、后。正对该面时，R 表示顺时针转动右面 90°，R′ 是逆时针，R2 是半圈。','状态交接','用求解动作的逆序逆转重建显示姿态，逐格核对输入。单色中心的自转角无法从颜色判断，切换成画面时以这串转动确定。'],
 ['不看原图，能拼回去吗？','每块四条有方向的 RGB 边，共 216 条。浏览器求解线程只收到打乱后的边带。枚举六个中心的 4⁶ 种朝向，按边界色差分别匹配棱块和角块，检查三阶魔方的物理约束。','从拼图到转层','先展开查看匹配结果，再把求出的动作作用到三维魔方上。最终核对 54 个位置和朝向，包括六个中心。','A100 离线实验','短片采用已有微调权重与接缝模型的实验记录。四种数字切片组合各 6 轮，共 24 轮，均恢复 54 格位置与朝向。此处的现场盲拼使用浏览器边界匹配。'],
 ['为什么叫 2.5D？','一个平面位置对应一个高度。整幅图先经过单目相对深度估计，统一处理起伏，再由九块网格采同一张高度图。每块网格沿两轴各细分 60 段。','观察侧影','高度滑杆改变几何位移，光照随法线改变。深度没有绝对尺度，一条视线也只保留一层表面。转到古桥侧面，试着找出桥洞下方缺少的信息。'],
 ['从照片到桥拱','真德雷古桥的 135 张照片提供了不同的观察方向。通过多视图几何恢复空间点，生成网格并贴上照片纹理。实拍、点云与网格视图使用同一座桥的素材。','建筑怎样转动','把每个场景归一化到一个面，按九宫格剖切，并将片段绑定到对应小块。建筑魔方展示六处实景，可以复用图案盲拼得到的转层，或另选 A100 实验回放。未完成图案求解时，同局按钮按原动作逆转。','数据来源','FUNES.WORLD Research Team · Open 3D Architecture Dataset，CC BY-NC 4.0。重建、补洞、烘焙、归一化及切片均为离线处理。'],
 [sites.length+' 个地点，六个选择','地图按经纬度投影。点位密集时可缩放、拖动或通过名录搜索。按选取顺序装到下、前、右、左、后、上六面。','每处模型的依据','原图鉴 100 处和后来加入的 40 处均可拆分。15 处采用多视角摄影测量，38 处由 IGN 或 USGS 的实测激光点云重建，立面颜色由正射影像近似。其余 87 处用 DA3-LARGE 估计相机与深度，用 SegFormer 分离天空、建筑与地面。','为什么标注推断？','37 处只有一个参考视角，50 处输入多张照片。跨视角深度一致时才做融合。未观察到的背面、屋顶及部分支撑按轮廓与结构先验补全。地形场景采用相对高程表面。所有场景独立缩放，不能用于测绘。','任意六站怎样求解','每一面有对应的平面邮戳。对打乱后的邮戳边带进行盲拼，再把求解动作同步到共用相同小块的建筑与浮雕。可下载复原态 GLB。']
]
function tech(){
 let [title,...a]=notes[ch];txt('techTitle',title)
 let b=$('techBody');b.innerHTML=a.map((x,i)=>i%2?'<h3>'+x+'</h3>':'<p>'+x+'</p>').join('')
 if(ch===6){
  const credits=document.createElement('details');credits.innerHTML='<summary>照片与测绘来源</summary>'
  for(const s of sites)for(const shot of s.refs||[s.shot]){
   const c=photoCredits[shot],link=document.createElement('a')
   link.href=c?.source||(s.aerial?'https://geoservices.ign.fr/bdortho':s.url)
   link.target='_blank';link.rel='noreferrer';link.textContent=s.n+' · '+(c?[c.author,c.license].filter(Boolean).join(' · ')||'Wikimedia Commons':s.aerial?'© IGN · Licence Ouverte 2.0':'FUNES.WORLD · CC BY-NC 4.0')
   credits.append(link,document.createElement('br'))
  }
  b.append(credits)
 }
 if(ch===1){
  const c=document.createElement('canvas');c.width=720;c.height=310;const p=c.getContext('2d')
  p.drawImage(sample,240,710,1040,850,0,0,380,310);p.drawImage(rectified,410,5,300,300);b.prepend(c)
 }
 $('drawer').scrollTop=0;show('scrim',true);$('closeTech').focus()
}
on('scanTech',tech);on('tech',tech);on('closeTech',()=>show('scrim',false));on('scrim',e=>{if(e.target===$('scrim'))show('scrim',false)})
let audio,drawMovie,lastFilm
function playMovie(){
 if(audio.currentTime>=89.97)audio.currentTime=0
 audio.play().catch(()=>flash('音轨未能启动，请使用随附 MP4。'));txt('pauseFilm','暂停')
}
function openFilm(){
 if(ch===1&&ready)scanner().scanPause()
 filmOpen=true;show('theater',true);palette();drawMovie=film($('movie'))
 if(!audio){
  audio=new Audio()
  const aac=audio.canPlayType('audio/mp4; codecs="mp4a.40.2"')
  audio.src=blob(bytes(aac?'score':'opus'),aac?'audio/mp4':'audio/ogg')
  audio.onended=()=>txt('pauseFilm','重播')
 }
 audio.currentTime=0;lastFilm=-1;playMovie();drawLoop()
}
function drawLoop(){
 if(!filmOpen)return
 const t=Math.min(89.999,audio.currentTime)
 if(t!==lastFilm){
  drawMovie(t);lastFilm=t;$('timeline').value=t
  txt('clock','0'+(t/60|0)+':'+String(t%60|0).padStart(2,'0'))
 }
 requestAnimationFrame(drawLoop)
}
function toggleFilm(){if(audio.paused)playMovie();else{audio.pause();txt('pauseFilm','播放')}}
function exitFilm(){
 filmOpen=false;audio.pause();show('theater',false);select(theme);dirty=true
 if(ch===1&&ready)scanner().scanResume()
 if(ch===2)palette(['#f8fafc','#dc2626','#16a34a','#facc15','#f97316','#2563eb'])
}
on('filmBtn',openFilm);on('pauseFilm',toggleFilm);on('exitFilm',exitFilm)
on('mute',()=>{audio.muted=!audio.muted;txt('mute',audio.muted?'开声':'静音')})
$('timeline').oninput=e=>audio.currentTime=+e.target.value
addEventListener('keydown',e=>{
 if(e.key==='Escape'){if(filmOpen)exitFilm();else show('scrim',false);return}
 if(e.target.matches('input,select,textarea')||!$('scrim').hidden)return
 if(filmOpen){if(e.code==='Space'){e.preventDefault();toggleFilm()}return}
 if($('playerBar').hidden||$('studio').hidden)return
 if(['Space','ArrowLeft','ArrowRight'].includes(e.code)){e.preventDefault();$(e.code==='Space'?'start':e.code==='ArrowLeft'?'prev':'next').click()}
})
go(0);show('loading',false);requestAnimationFrame(frame)
