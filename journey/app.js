import {$,exportCube,bytes,blob,render,resize,paint,status,setJourney,preset,order,faces,clamp,palette} from './core.js'
import {book,chapters} from './film.js'
import {observe} from './observe.js'
import {setupCamera} from './camera.js'
import {names} from '../diorama/worlds.js'
import sites from '../postmark/sites.json'
import audit from './data/audit.json'
import rules from './data/rules.json'
const button=(parent,label,fn)=>{let b=document.createElement('button');b.textContent=label;b.onclick=fn;$(parent).append(b);return b}
const set=(id,t)=>$(id).textContent=t
const some=(id,i)=>[...$(id).children].forEach((b,k)=>b.classList.toggle('active',k===i))
const on=(id,fn)=>$(id).onclick=fn
const inverse=m=>m.slice().reverse().map(s=>s.length===1?s+"'":s[1]==='2'?s:s[0])
function worker(data){
 const url=blob(bytes('worker'),'text/javascript'),w=new Worker(url)
 let timer
 return new Promise((ok,bad)=>{
  timer=setTimeout(()=>bad(Error('计算超时，请重试。')),90000)
  w.onerror=e=>bad(Error(e.message||'求解器加载失败'))
  w.onmessage=e=>e.data.error?bad(Error(e.data.error)):ok(e.data)
  w.postMessage(data)
 }).finally(()=>{clearTimeout(timer);w.terminate();URL.revokeObjectURL(url)})
}
let active='story',selection=preset.slice(),papers=setJourney(selection),mapOpen=false
const screen=$('movie'),music=new Audio()
let show=book(screen)
const mp4=!!music.canPlayType('audio/mp4; codecs="mp4a.40.2"')
music.src=blob(bytes(mp4?'score':'opus'),mp4?'audio/mp4':'audio/ogg')
let now=0,playing=false,first=true,frame=0
function seek(t,manual=false){
 t=Math.min(90,t);now=t;first=false
 if(manual)music.currentTime=t
 show(t);$('timeline').value=t
 set('clock',String(Math.floor(t/60)).padStart(2,'0')+':'+String(Math.floor(t)%60).padStart(2,'0'))
 some('chap',chapters.findLastIndex(([s])=>s<=t))
}
function pause(){playing=false;music.pause();cancelAnimationFrame(frame);set('play',now>=89.95?'↻ 重播':'▶ 播放故事')}
function tick(){
 if(!playing)return
 if(music.ended||music.currentTime>=89.96){seek(90);pause();return}
 if(Math.abs(music.currentTime-now)>=1/30)seek(music.currentTime)
 frame=requestAnimationFrame(tick)
}
async function play(){
 if(playing)return pause()
 if(first||now>=89.95)seek(0,true)
 playing=true;set('play','Ⅱ 暂停')
 try{await music.play();tick()}catch(e){if(playing){pause();set('play','请重试播放')}}
}
on('play',play);on('movie',play)
on('mute',()=>{music.muted=!music.muted;set('mute',music.muted?'配乐关':'配乐开')})
on('full',()=>document.fullscreenElement?document.exitFullscreen():$('screen').requestFullscreen?.())
$('timeline').oninput=e=>seek(+e.target.value,true)
chapters.forEach(([s,n],i)=>{let b=button('chap','',()=>seek(s+.23,true));b.innerHTML='<small>'+String(i+1).padStart(2,'0')+'</small>'+n})
on('about',()=>{pause();$('diary').showModal()});on('closeNotes',()=>$('diary').close())
const modes=[
 ['色彩','数字孪生','转动一层，看看哪些小块会一起走。也可以去掌中实景扫描六面，带回自己的魔方。','color'],
 ['画作','五十四张碎片','打乱后，求解器只接收每块图案四条边的像素，利用接缝与实体棱角的约束重拼。','art'],
 ['浮雕','纸上山海','同一幅画先估计整面深度，再切成九块。拖动起伏，侧看浪尖与远山。','art'],
 ['微缩','绕到塔的背后','六个程序建模的微缩场景，沿每面九格切开。每次打乱会取下一组 A100 实测记录。','little'],
 ['实景','石头的背面','从 1,133 张照片重建六座建筑。选一面，拖动绕行。盲拼回放来自 A100 实测。','real'],
 ['我的邮戳','别忘了抬头看','地图上的六站变成六枚邮戳。打乱后，浏览器会从图案接缝推断拼块位置与朝向。','paper'],
 ['我的六面','将旅程合拢','实景建筑与邮戳浮雕按旅程排布。盲拼用同一组地点的邮戳推断位置，再把动作应用到立体模型。','custom'],
 ['一面一章','方寸世界','一面留着最初的颜色，一面是平面的山，另一面有起伏的海浪。把塔、古桥和旅途中的邮戳转到眼前。','volume']
]
let mode=4,focus=-1,az=.63,el=.45,zoom=1,spread=0,level=1,steps=[],route=[],pos=0,anim=false,token=0,trial=null,busy=false
let iterations=[0,0,0,0,0],last=0,progress=0
let canvas=$('orbit'),g=canvas.getContext('2d'),currentPalette=null
function draw(){
 if(active!=='lab')return
 let w=canvas.clientWidth,h=canvas.clientHeight
 if(!w||!h)return
 let d=Math.min(1.65,devicePixelRatio,1550/w,1280/h)
 if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){canvas.width=Math.round(w*d);canvas.height=Math.round(h*d)}
 w=canvas.width;h=canvas.height;resize(w,h)
 g.clearRect(0,0,w,h);g.save();g.translate(w*.5,h*.884);g.scale(1,.11)
 let r=Math.min(h,w)*.47,a=g.createRadialGradient(0,0,0,0,0,r);a.addColorStop(0,'#73522c32');a.addColorStop(1,'#ac835400');g.fillStyle=a;g.fillRect(-r,-r,2*r,2*r);g.restore()
 let single=focus>=0,art=mode===1||mode===2,span=single?(mode<3||mode===5?4.35:4.9):(mode<3||mode===5?6.55:8.45)
 let opt={kind:modes[mode][3],az,el,span:span*Math.max(1,h/w)/zoom,spread,level,pan:art?.12:mode===0||mode===5?0:.44,f:focus,moves:steps.concat(route.slice(0,pos)),next:route[pos],portion:progress,y:.48}
 g.drawImage(render(opt),0,0)
}
const frameLab=t=>{
 if(!anim||active!=='lab')return
 if(!last)last=t
 progress+=Math.min(120,t-last)/540;last=t
 if(progress>=1){progress=0;pos++;if(pos>=route.length)anim=false;transport()}
 draw();if(anim)requestAnimationFrame(frameLab)
}
function stop(){anim=false;last=progress=0}
function transport(){
 $('transport').hidden=!route.length
 set('run',anim?'暂停':pos===route.length?'重播':'继续')
 $('prev').disabled=pos===0;$('next').disabled=pos===route.length
 $('movelist').innerHTML=route.map((m,j)=>pos===j?'<b>'+m+'</b>':m).join('  ')
 if(pos===route.length&&pos>0)set('results',mode===0?'六面同色 · 已复原':'54 / 54 · 位置与朝向全部归位')
}
function animate(){
 if(pos>=route.length){pos=0;set('results','复原回放 · 共 '+route.length+' 步')}
 if(!anim){last=0;anim=true;requestAnimationFrame(frameLab)}
 transport()
}
function step(d){stop();set('results','逐步查看 · 共 '+route.length+' 步');pos=Math.max(0,Math.min(route.length,pos+d));transport();draw()}
on('prev',()=>step(-1));on('next',()=>step(1));on('run',()=>{if(anim){stop();transport();draw()}else animate()})
function resetView(){
 az=focus<0?.64:mode===1||mode===5?0:-.35
 el=focus<0?.47:mode===1||mode===5?1.56:mode===2?.54:.48
 zoom=1;draw()
}
function titles(){
 if(mode===3)return names
 if(mode===4)return sites.slice(0,6).map(s=>s.n)
 if(mode===7)return ['浮城 · 五重塔','浮雕 · 巨浪','重建 · 古桥','识色 · 蓝','六站 · 邮戳','识形 · 富士山']
 if(mode>=5)return order.map((_,f)=>sites[selection[order.indexOf(f)]].n)
 return [...faces].map((f,i)=>f+' · '+'上右前下左后'[i])
}
function choose(f){
 if(f>=0&&(steps.length||route.length))clear()
 focus=f;some('strip',f+1);set('labTitle',f<0?modes[mode][1]:titles()[f])
 if((mode===5||mode===6)&&f>=0)set('info',sites[selection[order.indexOf(f)]].t)
 else set('info',modes[mode][2])
 resetView()
}
function clear(){
 token++;busy=false;$('solve').disabled=false;stop();steps=[];route=[];pos=0;trial=null;spread=0;set('split','拆开九格');transport()
 set('results',mode===7?'六段旅程 · 可转层、逐面查看或导出整颗作品。':mode>=5?selection.filter(i=>i<6).length+' 处实景 · '+selection.filter(i=>i>=6).length+' 枚地理浮雕。点击打乱，开始试拼。':'六面已对齐 · 点击下方的面可单独查看。');draw()
}
function change(i,f=-1){
 mode=i;currentPalette=null;palette();clear();some('modes',i)
 set('tag','0'+(i+1)+'   /   '+['COLOUR','PATTERN','RELIEF','MINIATURE','HERITAGE','POSTMARKS','YOUR WORLD','SIX CHAPTERS'][i])
 level=i===1?0:1;$('level').value=level*100;$('level').parentNode.hidden=[0,1,5].includes(i);set('amt',level*100+'%')
 $('strip').replaceChildren()
 ;['整颗',...titles()].forEach((name,j)=>button('strip',name,()=>choose(j-1)))
 set('solve',i===7?'倒序复原':i===0?'求解':[3,4].includes(i)?'盲拼回放':'现场盲拼')
 choose(f)
}
modes.forEach(([n],i)=>button('modes',n,()=>change(i,i===2?2:i===3?0:-1)))
$('level').oninput=e=>{level=+e.target.value/100;set('amt',e.target.value+'%');draw()}
on('reset',resetView);on('closeup',()=>{zoom=zoom>1.2?1:1.55;draw()})
on('split',()=>{spread=spread?0:.245;set('split',spread?'合拢':'拆开九格');draw()})
on('clearLab',clear)
function shuffle(){
 clear();choose(-1)
 if([3,4].includes(mode)){
  const j=iterations[mode]++%6;trial=audit.trials[j*4+mode-2];steps=trial.scramble.slice()
  set('results','A100 · 实测 '+(j+1)+' / 6 · '+steps.length+' 步打乱。点盲拼回放查看模型给出的动作。')
 }else{
  for(let i=0;i<(mode===0?16:8);i++){
   let m
   do{m=Object.keys(rules.m)[Math.floor(Math.random()*18)]}while(steps.at(-1)?.[0]===m[0])
   steps.push(m)
  }
  set('results',steps.length+' 步打乱 · '+steps.join(' '))
 }
 draw()
}
on('scramble',shuffle)
function toColors(turns){
 let a=Array.from({length:54},(_,i)=>faces[i/9|0])
 for(let m of turns){let b=[];rules.m[m][0].forEach((dst,i)=>b[dst]=a[i]);a=b}
 return a.join('')
}
async function solve(){
 if(busy)return
 if(route.length){animate();return}
 if(!steps.length)shuffle()
 if([3,4].includes(mode)&&!trial){set('results','手动转层已改变记录。点打乱可载入下一组实测。');return}
 let id=++token;busy=true;$('solve').disabled=true
 set('results',mode===0?'正在校验色块与排列奇偶性…':trial?'正在载入 DINOv2 求解记录…':'仅输入 216 条图像边缘，正在尝试中心朝向与棱角组合…')
 try{
  let ans=mode===7?{moves:inverse(steps)}:trial||await worker(mode===0?{colors:toColors(steps)}:{borders:observe(mode>=5?papers:paint,steps)})
  if(token!==id)return
  let check=steps.concat(ans.moves)
  if(mode!==0){
   render({kind:modes[mode][3],moves:check,level})
   if(!status())throw Error('未通过 54 块核对。请重新打乱后再试。')
  }
  route=ans.moves.slice();pos=0
  set('results',(mode===7?'按打乱记录倒序复原':trial?'DINOv2 · 实测回放':mode===0?'两阶段求解':'接缝匹配 · 全块核验通过')+' · '+route.length+' 步')
  if(active==='lab')animate();else transport()
 }catch(e){if(token===id)set('results',e.message)}finally{if(id===token){busy=false;$('solve').disabled=false}}
}
on('solve',solve)
on('saveGlb',()=>{
 const out=$('saveGlb');out.disabled=true
 try{
  const data=exportCube(modes[mode][3],level),a=document.createElement('a')
  a.href=blob(data,'model/gltf-binary');a.download='World_in_a_Cube_'+modes[mode][3]+'.glb';a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),30000)
 }catch(e){set('results','导出失败 · '+e.message)}finally{out.disabled=false;draw()}
})
let pts=new Map(),dist=()=>{let [a,b]=[...pts.values()];return Math.hypot(a[0]-b[0],a[1]-b[1])}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);pts.set(e.pointerId,[e.clientX,e.clientY])}
canvas.onlostpointercapture=e=>pts.delete(e.pointerId)
canvas.onpointermove=e=>{
 if(!pts.has(e.pointerId))return
 let [x,y]=pts.get(e.pointerId),r=pts.size===2?dist():0;pts.set(e.pointerId,[e.clientX,e.clientY])
 if(r)zoom=Math.max(.55,Math.min(4,zoom*dist()/r))
 else{az-=(e.clientX-x)*.009;el=Math.max(focus<0?-1.55:.02,Math.min(1.568,el+(e.clientY-y)*.009))}
 draw()
}
canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.55,Math.min(4,zoom*Math.exp(-.001*e.deltaY)));draw()}
canvas.ondblclick=resetView
window.addEventListener('keydown',e=>{
 if($('diary').open||['INPUT','TEXTAREA'].includes(document.activeElement.tagName))return
 if(e.code==='Space'&&document.activeElement.tagName==='BUTTON')return
 if(e.code==='Space'&&active==='story'){e.preventDefault();play()}
 if(active!=='lab'||!faces.includes(e.key.toUpperCase())||busy||e.metaKey||e.ctrlKey)return
 if(focus!==-1)choose(-1)
 stop();steps=steps.concat(route.slice(0,pos),e.key.toUpperCase()+(e.shiftKey?"'":''));route=[];pos=0;trial=null;transport();draw()
 set('results','手动转层 · '+steps.slice(-10).join(' '))
})
window.receive=ids=>{
 if(ids.length!==6||new Set(ids).size!==6||!ids.every(i=>Number.isInteger(i)&&sites[i]))return
 selection=ids;papers=setJourney(ids);show=book(screen,ids);$('myEnd').hidden=false
 if(now>=63)show(now)
 set('where',ids.map(i=>sites[i].n).join('  →  '));change(6)
}
const cam=setupCamera({worker,openLab:(moves,pal,pos0)=>{
 change(0);palette(pal);currentPalette=pal;steps=inverse(moves);route=moves;pos=pos0;transport();go('lab');if(pos<moves.length)animate()
}})
function go(page){
 if(active==='cam'&&page!=='cam')cam.leave()
 if(page!=='story')pause()
 if(active==='lab'&&page!=='lab'){stop();transport()}
 active=page
 for(let main of document.querySelectorAll('main'))main.hidden=main.id!==page
 for(let el of document.querySelectorAll('nav [data-go]'))el.classList.toggle('active',el.dataset.go===page)
 if(page==='lab'){palette(currentPalette);draw()}
 if(page==='story')palette()
 if(page==='cam')cam.enter()
 if(page==='atlas'&&!mapOpen){
  $('atlasFrame').srcdoc=new TextDecoder().decode(bytes('mapFile'));mapOpen=true
 }
 scrollTo(0,0)
}
document.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>go(b.dataset.go))
on('myEnd',()=>{go('story');seek(63,true);play()})
on('routeLab',()=>{change(6);go('lab')});on('routeCam',()=>go('cam'))
on('watchLab',()=>{
 let i=chapters.findLastIndex(([s])=>s<=now)
 if(i===0||i===9)return go('cam')
 if(i===7)return go('atlas')
 change([0,0,1,2,3,4,4,5,4,6][i],i===3||i===5||i===6?2:i===4?0:-1);go('lab')
})
new ResizeObserver(draw).observe(canvas)
change(7);go('story');show(.35);some('chap',0);$('loading').hidden=true
