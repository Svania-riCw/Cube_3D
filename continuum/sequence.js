import {render,resize,faces,vec,ease,pi,mix,clamp,pic,sets,photos,heritage,gallery,select,preset} from './core.js'
import rules from '../journey/data/rules.json'
import tests from '../journey/data/audit.json'
import pose from '../journey/cv/pose.json'
import sites from '../postmark/sites.json'
import land from '../postmark/land.json'
export const sample=await pic('sample'),rectified=await pic('front','image/png')
export const a100=tests.trials[0],movieTimes=[0,6,16,26,40,53,71,81]
await gallery('bridge')
const ivory='#faf4df',amber='#efbd7e',sea='#86d5cc',gray='#c5d2cf',ink='#0b212b'
const serif='"Noto Serif CJK SC","Songti SC",serif',sans='"Noto Sans CJK SC",system-ui,sans-serif'
const ramp=(x,a,b)=>ease((x-a)/(b-a)),num=n=>('0'+n).slice(-2)
export function state(moves){
 let p=Array.from({length:54},(_,i)=>[i,0])
 for(let step of moves){let [to,d]=rules.m[step],out=[];p.forEach(([k,r],i)=>out[to[i]]=[k,(r+d[i])%4]);p=out}
 return p
}
export function net(g,images,slots,u,box,labels=true){
 const [x,y,w,h]=box,z=Math.min(w/9.7,h/6.6)
 const pos=j=>[x+w/2+((j/9|0)%3*3.3+(j%3)-4.3)*z,y+h/2+((j/27|0)*3.35+(j/3|0)%3-2.675)*z]
 slots.forEach(([k,r],s)=>{
  const img=images[k/9|0],d=img.width/3,[a,b]=pos(s),[c,e]=pos(k),q=ramp(u,(k%9)*.016,.82+(k%9)*.02),j=Math.sin(q*pi),size=(.915+.074*q-.19*j)*z
  g.save();g.translate(mix(a,c,q),mix(b,e,q)-j*z*(.2+(k%7)*.06));g.rotate((r===3?-1:r)*(1-q)*pi/2)
  g.drawImage(img,(k%3)*d,((k/3|0)%3)*d,d,d,-size/2,-size/2,size,size);g.restore()
 })
}
export const approach=(p)=>{const v=vec(-.07+.13*p,-1.85+2.22*p,.294);return {kind:'arch',eye:v,look:v.clone().add(vec(.057,1,.075-.07*p)),fov:59}}
const mk=(w,h)=>{let c=document.createElement('canvas');c.width=w;c.height=h;return c}
function backdrop(){
 const c=mk(1920,1080),g=c.getContext('2d')
 let grad=g.createRadialGradient(1260,435,0,1260,435,1190)
 for(let [v,col] of [[0,'#315966'],[.53,'#153541'],[1,'#091b26']])grad.addColorStop(v,col)
 g.fillStyle=grad;g.fillRect(0,0,1920,1080)
 let seed=314
 for(let i=0;i<80000;i++){seed=(Math.imul(1664525,seed)+1013904223)>>>0;g.fillStyle=i%2?'#ffffff0b':'#07151a24';g.fillRect(seed%1920,(seed>>12&65535)%1080,1.3,1.3)}
 g.strokeStyle='#aed4d123';g.lineWidth=1.25
 for(let r of [383,435]){g.beginPath();g.arc(1280,527,r,0,pi*2);g.stroke()}
 for(let j=0;j<120;j++){let a=j*pi/60;g.beginPath();for(let r of [435,435+(j%10===0?12:4)])g.lineTo(1280+r*Math.cos(a),527+r*Math.sin(a));g.stroke()}
 return c
}
const base=backdrop(),project=(a,b)=>[965+4.81*a*Math.cos(b*pi/340)**.72,534-b*5.04]
function atlas(){
 let c=mk(1920,1080),g=c.getContext('2d');g.fillStyle=ink;g.fillRect(0,0,1920,1080)
 g.strokeStyle='#6d989927';g.lineWidth=1
 for(let x=-180;x<=180;x+=20){g.beginPath();for(let y=-60;y<=84;y++)g.lineTo(...project(x,y));g.stroke()}
 for(let y=-60;y<=80;y+=20){g.beginPath();g.moveTo(...project(-180,y));g.lineTo(...project(180,y));g.stroke()}
 g.beginPath()
 for(let ring of land){ring.forEach(([a,b],j)=>g[j?'lineTo':'moveTo'](...project(a,b)));g.closePath()}
 g.fillStyle='#26515a';g.fill();g.strokeStyle='#557f81';g.stroke()
 for(let s of sites){g.fillStyle=amber;g.beginPath();g.arc(...project(s.lon,s.lat),3.4,0,2*pi);g.fill()}
 return c
}
let map,cur
export function film(canvas){
 cur=undefined
 const g=canvas.getContext('2d',{alpha:false}),measure=canvas.width/1920
 let tx=state(a100.scramble)
 const box=(x,y,w,h,color)=>{g.fillStyle=color;g.fillRect(x,y,w,h)}
 function txt(s,x,y,size=30,col=ivory,b=500,font=sans,align='left'){
  g.font=b+' '+size+'px '+font;g.fillStyle=col;g.textAlign=align;g.fillText(s,x,y)
 }
 function opacity(u,fn){if(u<=0)return;g.save();g.globalAlpha*=clamp(u);fn();g.restore()}
 function stroke(points,c,w=2){g.beginPath();points.forEach(([a,b],i)=>i?g.lineTo(a,b):g.moveTo(a,b));g.strokeStyle=c;g.lineWidth=w;g.stroke()}
 function stage(opts,x=682,y=82,w=1196,h=886){
  resize(Math.round(w*measure),Math.round(h*measure));g.drawImage(render(opts),x,y,w,h)
 }
 function shadow(){
  g.save();g.translate(1280,920);g.scale(1,.095);let z=g.createRadialGradient(0,0,10,0,0,470);z.addColorStop(0,'#03141dba');z.addColorStop(1,'#07172200');box(-470,-470,940,940,z);g.restore()
 }
 function cap(tag,title,lines,tech=''){
  txt(tag,105,326,24,sea,600,'monospace')
  box(106,362,61,3,amber);txt(title,98,491,title.length>6?74:90,ivory,700,serif)
  lines.forEach((s,j)=>txt(s,106,594+56*j,34,gray))
  if(tech)txt(tech,107,790,23,amber,500)
 }
 function heads(t,chapter){
  let v=[[0,-24],[21,-12],[21,12],[0,24],[-21,12],[-21,-12],[0,-24]].map(([x,y])=>[x+112,y+83]);stroke(v,amber,2.5)
  stroke([v[5],[112,83],v[1]],amber,2.5);stroke([[112,83],v[3]],amber,2.5)
  txt('C U B E',159,94,30,ivory,700,'Arial');txt('方 寸 世 界',328,92,24,gray,500,serif)
  txt(chapter,1824,92,22,sea,600,'monospace','right')
  box(92,993,1736,1,'#dceadb42');box(92,992,1736*clamp(t/90),3,amber)
  txt(num(Math.floor(t/60))+':'+num(Math.floor(t)%60)+'    /    01:30',92,1036,19,gray,500,'monospace')
  txt(t<6?'COMPUTER VISION   /   INTERACTIVE EXHIBIT':t<16?'CEMRECAN YURTMAN    /    UNSPLASH':t<26?'CUBE 3D   /   TWO-PHASE SOLVER':t<48?'ART INSTITUTE OF CHICAGO    /    PUBLIC DOMAIN':t>=81&&t<86?'NATURAL EARTH    /    UNESCO    /    FUNES.WORLD':'FUNES.WORLD   /   CC BY-NC 4.0',1825,1036,18,gray,500,'Arial','right')
 }
 function rotation(a,u,kind,extra={}){
  let p=clamp(u)*a.moves.length,k=Math.floor(p)
  shadow()
  stage({kind,level:kind==='art'?0:1,moves:a.scramble.concat(a.moves.slice(0,k)),next:a.moves[k],portion:p-k,span:kind==='real'?8.22:6.43,az:.59+.15*Math.sin(u*pi*2),el:.46+.055*Math.sin(u*pi),...extra})
  txt(a.moves.join('  '),106,767,27,amber,600,'monospace')
  txt(k===a.moves.length?'复原完成':('第 '+(k+1)+' 步   /   '+a.moves[k]),106,832,26,sea)
 }
 return t=>{
  g.setTransform(measure,0,0,measure,0,0);g.globalAlpha=1
  g.drawImage(base,0,0)
  let chapter='',mode=t<48?'edo':'bridge'
  if(mode!==cur){select(mode);cur=mode}
  if(t<6){
   let u=ease(t/6)
   shadow();stage({kind:'color',span:6.33,az:.18+.42*u,el:.34+.13*u,spread:.13*(1-u)})
   txt('C O M P U T E R    V I S I O N',107,340,22,sea,600,'Arial')
   txt('方寸世界',92,527,139,ivory,700,serif)
   box(109,588,71,4,amber);para()
   function para(){txt('如果魔方的六个面，',106,691,39);txt('不再只是六种颜色？',106,751,39)}
   chapter='00   /   PROLOGUE'
  }else if(t<16){
   chapter='01   /   CAPTURE'
   let u=ramp(t,6,10.1),q=ramp(t,10.5,12.1)
   cap('01    识 别','从真实到数字',['找出四个角，校正透视。','把一面读成九个颜色。'],'单面示例   /   角点检测与手动微调')
   let x=832-114*q,y=170,d=735
   g.drawImage(sample,160,600,1120,1120,x,y,d,d)
   let pts=pose.pts.map(([a,b])=>[x+(a-160)*d/1120,y+(b-600)*d/1120])
   opacity(u,()=>{stroke([...pts,pts[0]],'#ffdd99',3);pts.forEach(([a,b])=>{g.beginPath();g.arc(a,b,6,0,pi*2);g.fillStyle=ivory;g.fill()})})
   opacity(q,()=>{g.drawImage(rectified,1490,170,331,331);pose.rgb.forEach((v,i)=>opacity(ramp(t,11.2+.25*i,11.8+.25*i),()=>box(1490+i%3*112,574+(i/3|0)*112,107,107,'rgb('+v.join(',')+')')))})
  }else if(t<26){
   chapter='02   /   SOLVE'
   cap('02    复 原','六面归位',['校验六面的颜色与排列，','逐层执行求解动作。'])
   rotation(a100,clamp((t-16.8)/7.6),'color')
   txt('数字打乱样例',106,892,21,gray)
  }else if(t<40){
   chapter='03   /   PATTERN'
   if(t<30){
    cap('03    图 案','当颜色变成画',['每一块都多了一个问题。','哪一边朝上？'],'浮世绘   /   六幅作品')
    shadow();let a={span:6.43,az:.59+.27*ramp(t,26,30),el:.46}
    if(t<27.84)stage({...a,kind:'color'})
    opacity(ramp(t,26,27.83),()=>stage({...a,kind:'art',level:0}))
   }else if(t<35.4){
    cap('03    图 案','无原图盲拼',['只给 54 块图像。','用接缝与刚体约束找回方向。'],'LI-MGC  +  DINOv2    /    求解可视化')
    net(g,sets.edo,tx,ramp(t,30.57,34.93),[730,155,1090,750])
   }else{
    cap('03    图 案','转层验证',['将图案的位置与方向，','还原到同一颗魔方上。'])
    rotation(a100,(t-35.4)/4.1,'art')
   }
  }else if(t<53){
   chapter='04   /   RELIEF'
   let wave=t<48,u=wave?ramp(t,40,47.6):ramp(t,48,52.85),z=wave?ramp(t,40.5,45):1
   cap('04    浮 雕',wave?'让纸面起伏':'从浪尖到石拱',wave?['整面估计相对深度，','再沿九格切开。']:['浮雕有了厚度。','怎样才能看见桥的背面？'],wave?'Depth Anything V2    /    单目深度':'真德雷古桥   /   土耳其')
   shadow();stage({kind:'art',f:2,level:z*1.1,span:wave?4.33:4.4,el:wave?1.48-1.03*u:.55+.64*u,az:wave?-.16+.47*u:.31-.36*u,pan:.13,spread:.105*Math.sin(u*pi),sun:u*4})
   if(wave){box(108,858,386,3,'#e8ddc644');box(108,857,386*z,5,amber);txt(Math.round(z*100)+'%',522,868,26,ivory)}
  }else if(t<64){
   chapter='05   /   RECONSTRUCTION'
   if(t<56.8){
    cap('05    重 建','同一座桥',['135 张实拍照片，','从不同位置看向同一座桥。'],'多视图立体   /   已知相机标定')
    photos.forEach((v,i)=>opacity(ramp(t,53+.15*i,53.65+.15*i),()=>{let x=722+i%3*370,y=206+(i/3|0)*322;g.drawImage(v,x,y,351,264);txt('0'+(i+1)+'    /    VIEW',x,y+295,19,gray,500,'monospace')}))
   }else{
    let on=t<60.35,u=ramp(t,56.8,64)
    cap('05    重 建',on?'光的交点':'石拱的背面',on?['匹配多幅照片中的同一点，','融合相机看到的深度。']:['把实拍纹理投到网格上。','现在，可以从桥下穿过。'],on?'CUDA PatchMatch   /   融合 3,737,275 点':'Poisson 曲面重建    /    纹理投影')
    shadow();stage({kind:on?'cloud':'arch',az:-.68+.69*u,el:.495-.35*u,pan:.3,span:3.65,points:.03+.97*ramp(t,56.8,60)})
   }
  }else if(t<71){
   let p=(t-64)/7,u=.42*p+.58*ease(p)
   let grad=g.createLinearGradient(0,0,0,1080);grad.addColorStop(0,'#87aeba');grad.addColorStop(.64,'#ede2c9');grad.addColorStop(1,'#4d676d')
   box(0,0,1920,1080,grad);stage(approach(u),0,0,1920,1080)
   opacity(ramp(t,68.25,69.7),()=>{box(0,0,1920,1080,ink);txt('这座桥，只占魔方的一面。',960,565,64,ivory,600,serif,'center')})
  }else if(t<81){
   chapter='05   /   WORLD'
   cap('05    建 筑','六面世界',['求出二维图块的位置和朝向，','让三维切片跟随转层。'])
   rotation(heritage,clamp((t-71.55)/7.9),'real')
  }else if(t<86.3){
   chapter='06   /   ATLAS'
   map??=atlas();g.drawImage(map,0,0)
   let last
   preset.forEach((id,j)=>{
    let s=sites[id],[x,y]=project(s.lon,s.lat),p=ramp(t,81+.59*j,81.55+.59*j)
    opacity(p,()=>{if(last){g.beginPath();g.moveTo(...last);g.quadraticCurveTo((last[0]+x)/2,Math.min(y,last[1])-120,x,y);g.strokeStyle=amber;g.lineWidth=2;g.stroke()}
     g.beginPath();g.arc(x,y,11,0,pi*2);g.fillStyle=amber;g.fill()});last=[x,y]
   })
   txt('100 处坐标，选出你的六面。',99,887,61,ivory,600,serif)
   txt('6 处实景重建     /     94 枚地理浮雕',103,946,26,sea)
  }else{
   chapter='06   /   YOUR WORLD'
   let q=ramp(t,86.3,90)
   shadow();stage({kind:'real',span:8.45,az:.86-.4*q,el:.46,spread:.095*(1-q)})
   cap('06    定 制','方寸世界',['从六种颜色，到六处风景。'],'C U B E     /     COMPUTER VISION')
  }
  if(chapter)heads(t,chapter)
  const cuts=[6,16,26,30,35.4,40,48,53,56.8,60.35,64,81,86.3]
  let gap=Math.min(...cuts.map(x=>Math.abs(t-x)))
  if(gap<.235)opacity(.68*(1-ease(gap/.235)),()=>box(0,0,1920,1080,ink))
  if(t>89.48||t<.5||Math.abs(t-71)<.39)opacity(1-ease(Math.min(t/.5,(90-t)/.515,Math.abs(t-71)/.39)),()=>box(0,0,1920,1080,ink))
 }
}
