import {render,resize,vec,artTrial,paint,photos,projected,hand,drawHand,heritage,clamp,ease,mix,pi,preset} from './core.js'
import land from '../postmark/land.json'
import sites from '../postmark/sites.json'
import tests from './data/audit.json'
export const duration=90
export const chapters=[
 [0,'遗物','THE BOX'],[9,'识色','COLOUR'],[18,'识形','PATTERN'],[28,'识深','RELIEF'],[37,'浮城','MINIATURE'],[46,'重建','RECONSTRUCTION'],[54,'桥下','PASSAGE'],[63,'六站','ATLAS'],[72,'归位','RESTORATION'],[81,'掌心','HOMECOMING']
]
const serif='"Noto Serif CJK SC","Songti SC",serif',sans='"Noto Sans CJK SC",system-ui,sans-serif'
const cream='#f6f1e4',ink='#183834',accent='#a3432c',light='#eed6a1',dim='#58706b',night='#102724'
const ramp=(t,a,b)=>ease((t-a)/(b-a)),pad=i=>('0'+i).slice(-2)
const xy=(lon,lat)=>[960+lon*Math.cos(lat*pi/340)**.72*4.87,558-lat*5.18]
const path=new Path2D()
for(let ring of land){ring.forEach(([x,y],j)=>path[j?'lineTo':'moveTo'](...xy(x,y)));path.closePath()}
const layer=document.createElement('canvas');layer.width=1920;layer.height=1080
const pen=layer.getContext('2d')
const bg=pen.createRadialGradient(1120,400,20,920,460,1360)
bg.addColorStop(0,'#fffcf3');bg.addColorStop(.7,'#f4efe3');bg.addColorStop(1,'#e2d9c8');pen.fillStyle=bg;pen.fillRect(0,0,1920,1080)
let seed=1047
for(let i=0;i<64000;i++){
 seed=(Math.imul(1664525,seed)+1013904223)>>>0
 let x=seed%1920,y=(seed>>>12)%1080
 pen.fillStyle=i%2?'#66431508':'#ffffff50';pen.fillRect(x,y,1.2,1.2)
}
export function book(canvas,ids=preset){
 const own=ids.join()!==preset.join(),regions=ids.map(i=>sites[i]),material=own?'custom':'real'
 let atlasLayer
 let g=canvas.getContext('2d',{alpha:false})
 function fill(x,y,w,h,c){g.fillStyle=c;g.fillRect(x,y,w,h)}
 function text(s,x,y,size,c=ink,weight=500,family=sans,align='left'){
  g.font=weight+' '+size+'px '+family;g.fillStyle=c;g.textAlign=align;g.fillText(s,x,y)
 }
 function stroke(pts,c,width=1){
  g.beginPath();pts.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y));g.strokeStyle=c;g.lineWidth=width;g.stroke()
 }
 function ghost(x=1240,y=912,r=440){
  g.save();g.translate(x,y);g.scale(1,.11)
  let a=g.createRadialGradient(0,0,0,0,0,r)
  a.addColorStop(0,'#31270f43');a.addColorStop(1,'#51463200');fill(-r,-r,r*2,r*2,a);g.restore()
 }
 function fade(alpha,fn){if(alpha<=0)return;g.save();g.globalAlpha*=clamp(alpha);fn();g.restore()}
 function stamp(x,y){
  g.save();g.translate(x,y);g.scale(1.07,1.07)
  let v=[[0,-20],[18,-10],[18,11],[0,21],[-18,11],[-18,-10],[0,-20]]
  stroke(v,accent,2);stroke([[-18,-10],[0,0],[18,-10]],accent,2);stroke([[0,0],[0,21]],accent,2)
  stroke([[-18,3],[-10,-1],[0,10],[10,5],[18,10]],accent,1.5)
  g.restore()
 }
 function chrome(t,i,dark=false){
  let c=dark?cream:ink
  if(i===9||i===0)fill(0,1002,1920,78,"#f4f0e4b0");if(!dark)stamp(106,82)
  text('方 寸 世 界',dark?91:145,93,29,c,700,serif)
  text('W O R L D   I N   A   C U B E',dark?300:346,91,15,c,600,'Arial')
  text(pad(i+1)+'    /    '+chapters[i][2],1824,91,19,c,600,'Arial','right')
  fill(90,997,1740,1,dark?'#f5efdb5e':'#37544b40');fill(90,996,1740*clamp(t/90),3,dark?light:accent)
  text('0'+Math.floor(t/60)+'  :  '+pad(Math.floor(t)%60)+'     /     01  :  30',90,1038,17,c,500,'monospace')
  text(i===0||i===9?'TIM SNUDERL   /   UNSPLASH       ·       FUNES.WORLD   /   CC BY-NC 4.0':i<5?'CUBE 3D     /     VISUAL COMPUTING':i===7?'NATURAL EARTH    ·    UNESCO    ·    FUNES.WORLD':'FUNES.WORLD     /     CC BY-NC 4.0',1828,1038,15,c,500,'Arial','right')
 }
 function title(tag,head,lines,tech='',y=359){
  text(tag,106,y,22,accent,600);fill(108,y+31,52,3,accent)
  text(head,101,y+149,75,ink,700,serif)
  for(let i=0;i<lines.length;i++)text(lines[i],108,y+234+54*i,32,ink,500,serif)
  if(tech)text(tech,109,y+272+lines.length*54,19,dim,500)
 }
 function object(opt){g.drawImage(render(opt),0,0,1920,1080)}
 function registration(t,last){
  let k=last?ramp(t,81,86.6):0,z=last?1.25+k*.065:1.25+.065*ramp(t,0,9)
  let box=[1240-578*z,504-982*z,1152*z,2048*z]
  let pts=drawHand(g,hand,box)
  let grad=g.createLinearGradient(604,0,943,0);grad.addColorStop(0,'#f6f2e9');grad.addColorStop(1,'#f6f2e900')
  fill(0,0,640,1080,'#f6f2e9');fill(640,0,345,1080,grad)
  let a=last?1-ramp(t,81.4,83.8):ramp(t,2.8,4.3)*(1-ramp(t,7.2,8.6))
  if(last){
   fade(ramp(t,81,82.2),()=>{
    object({kind:material,level:.001+.85*k,ar:pts.map(([a,b])=>[a*canvas.width/1920,b*canvas.height/1080])})
    // Foreground occlusion at the two visible fingertips in the calibrated plate.
    g.save();g.translate(box[0],box[1]);g.scale(z,z)
    g.beginPath();g.moveTo(325,1069);g.bezierCurveTo(324,974,375,970,380,1023);g.bezierCurveTo(406,1110,473,1138,510,1179);g.lineTo(481,1226);g.lineTo(328,1215);g.closePath()
    g.moveTo(735,1154);g.bezierCurveTo(761,1093,739,1052,767,1007);g.bezierCurveTo(774,960,784,928,817,933);g.bezierCurveTo(868,943,833,1050,866,1140);g.lineTo(825,1192);g.closePath()
    g.clip();g.drawImage(hand,0,0,1152,2048);g.restore()
   })
  }
  fade(a,()=>{
   for(let idx of [[1,2,0,6],[6,0,4,5],[0,2,3,4]]){
    let [a,b,c,d]=idx.map(i=>pts[i])
    const m=(p,q,u)=>[mix(p[0],q[0],u),mix(p[1],q[1],u)]
    for(let j of [0,1,2,3]){
     stroke([m(a,d,j/3),m(b,c,j/3)],'#fdf7c5e0',1.8);stroke([m(a,b,j/3),m(d,c,j/3)],'#fdf7c5e0',1.8)
    }
   }
   for(let [x,y] of pts){g.beginPath();g.arc(x,y,6,0,pi*2);g.fillStyle=cream;g.fill()}
   text('07    /    '+(last?'AR   ANCHORS':'IMAGE   ANCHORS'),1071,244,18,ink,600,'monospace')
  })
  if(last){
   if(own)title('终  章     /     我 的 六 站','方寸世界',t<85.3?['爷爷把他的旅程留给了我。','我又在里面放进了自己的。']:['我要把它交给十年后的我。','盒底，还是那句话。'],'请替我复原。',335)
   else title('终  章     /     掌 心','方寸世界',t<85.3?['我把六处风景，','放回爷爷留下的魔方。']:['我终于明白了。','他想让我复原的，是那趟旅程。'],'从色彩到文明的视觉智能之旅',335)
  }else{
   title('序  章     /     一 件 遗 物','请替我复原',t<4.4?['爷爷走后，留下一个旧木盒。','里面的魔方，早就拼好了。']:['可他在盒底的纸条上，','偏偏写了这五个字。'],'一位建筑摄影师的旅行手记    ·    虚构故事',335)
  }
 }
 function atlas(g){
  const fill=(x,y,w,h,c)=>{g.fillStyle=c;g.fillRect(x,y,w,h)}
  const stroke=(pts,c)=>{g.beginPath();pts.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y));g.strokeStyle=c;g.lineWidth=1;g.stroke()}
  fill(0,0,1920,1080,night)
  for(let y=-60;y<=80;y+=20)stroke([xy(-180,y),xy(180,y)],'#74999129')
  for(let x=-180;x<=180;x+=30)stroke(Array.from({length:71},(_,i)=>xy(x,i*2-60)),'#74999129')
  g.fillStyle='#33594f';g.fill(path);g.strokeStyle='#7ba18d';g.lineWidth=1.3;g.stroke(path)
  for(let s of sites){let [x,y]=xy(s.lon,s.lat);g.beginPath();g.arc(x,y,3.6,0,pi*2);g.fillStyle='#f0d39dbb';g.fill()}
 }
 function map(t,back=false){
  if(!atlasLayer){atlasLayer=document.createElement('canvas');atlasLayer.width=1920;atlasLayer.height=1080;atlas(atlasLayer.getContext('2d'))}
  g.drawImage(atlasLayer,0,0)
  let prev
  regions.forEach((s,i)=>{
   let [x,y]=xy(s.lon,s.lat),p=ramp(t,63.28+1.05*i,64.25+1.05*i)
   if(prev&&p>0){
    let [a,b]=prev,cx=(x+a)/2,cy=Math.min(y,b)-Math.min(170,Math.abs(x-a)*.32)
    let arr=Array.from({length:81},(_,j)=>{let u=j*p/80;return [(1-u)**2*a+2*(1-u)*u*cx+u*u*x,(1-u)**2*b+2*u*(1-u)*cy+u*u*y]})
    stroke(arr,light,1.8)
   }
   fade(p,()=>{g.beginPath();g.arc(x,y,12,0,pi*2);g.fillStyle=light;g.fill();g.beginPath();g.arc(x,y,22,0,pi*2);g.strokeStyle=light;g.stroke()})
   prev=[x,y]
  })
  if(!back){
   const j=Math.min(5,Math.max(0,Math.floor((t-63.65)/1.05)))
   text(own?'我也在地图上，圈下了六个地方。':'100 处坐标里，爷爷圈了六个。',95,823,38,cream,600,serif)
   text(t>=70?(own?'这一次，我想把旅程留给未来。':'如果是你，会选哪六个地方？'):pad(j+1)+'   /   '+regions[j].n+'   ·   '+regions[j].c,95,911,53,light,600,serif)
  }
 }
 function draw(t){
  t=Math.min(89.9999,Math.max(0,t))
  const idx=chapters.findLastIndex(a=>t>=a[0])
  let local=t-chapters[idx][0]
  let w=canvas.width,h=canvas.height
  resize(w,h)
  g.setTransform(w/1920,0,0,h/1080,0,0);g.globalAlpha=1
  g.drawImage(layer,0,0)
  if(idx===0||idx===9)registration(t,idx===9)
  if(idx===1||idx===8){
   let real=idx===8,trial=real?heritage:tests.trials[0],u=local/9
   let p=clamp((local-(real?.47:1.1))/(real?6.84:6.5))*trial.moves.length,i=Math.floor(p)
   let moves=[...trial.scramble,...trial.moves.slice(0,i)],next=trial.moves[i]
   ghost(1250,933,493)
   object({kind:real?material:'color',span:real?8.58:6.85,az:.55+.21*Math.sin(u*pi*2),el:.435+.1*Math.sin(u*pi),moves,next,portion:p-i,x:.655,y:.474})
   if(real)title('06   /   六 面 归 位','旅程合拢',own?['六处坐标，一块块归位。','还差最后一个地方。']:['桥、屋檐、塔尖，一块块归位。','还差最后一个地方。'],'54 个独立切块    /    27 个刚体',306)
   else title('01   /   识 色','重走一遍',['我在屏幕上打乱它，再拼回去。','六种颜色都对了。然后呢？'],'数字孪生    /    三阶转层演示',306)
   trial.moves.forEach((s,j)=>text(s,109+j*60,756,32,i===j?accent:j<i?ink:'#959d8f',600,'monospace'))
   text(next?'第 '+(i+1)+' 步    /    '+next:'已复原    ·    54 / 54',110,820,22,accent)
  }
  if(idx===2){
   title('02   /   识 形','盒底的画',['我掀开衬纸，发现了五十四张碎片。','没有一张完整的原图。'],'DINOv2    /    纹理接缝与拼块约束',320)
   let u=ramp(t,18.7,19.7)
   for(let f=0;f<6;f++)for(let i=0;i<9;i++){
    let slot=artTrial.tile_ids.indexOf(f*9+i),p=ramp(t,19.65+.13*i+.11*f,24.26+.18*i+.13*f)
    const pos=s=>[699+Math.floor(s/9)%3*381+(s%3+.5)*117,152+Math.floor(s/27)*395+(Math.floor(s/3)%3+.5)*117]
    let [sx,sy]=pos(slot),[x,y]=pos(f*9+i)
    g.save();g.translate(mix(sx,x,p),mix(sy,y,p)-Math.sin(pi*p)*(i+3)*3)
    g.rotate(artTrial.oris[slot]*pi/2*(1-p));let r=50+4*u+4.55*p-11*Math.sin(pi*p),v=paint[f].width/3
    g.drawImage(paint[f],i%3*v,Math.floor(i/3)*v,v,v,-r,-r,2*r,2*r);g.restore()
   }
   if(t>25.8)fade(ramp(t,25.8,26.5),()=>text('六幅画，全部接上了。',108,771,29,accent,600,serif))
  }
  if(idx===3||idx===4){
   let isArt=idx===3,u=local/9
   let level=isArt?ramp(u,.05,.6):ramp(u,0,.4)
   ghost(1240,886,486)
   object({kind:isArt?'art':'little',f:isArt?2:0,span:isArt?4.5:4.92,pan:isArt?.124:.53,az:isArt?-.4+.8*u:-.72+2.07*u,el:isArt?1.562-1.16*ramp(u,.06,.86):1.12-.81*ramp(u,0,.52),level,spread:.102*ramp(u,.57,.78)*(1-ramp(u,.8,1)),x:.647,y:.463,sun:-1+6*u})
   if(isArt)title('03   /   识 深','纸上山海',['侧过画纸，光掠过起伏的山脊。','山的另一边，藏着什么？'],'Depth Anything V2    /    整面深度估计')
   else title('04   /   造 境','绕到背后',['我照着画，搭起一座小城。','转到塔后，才看见另一扇门。'],'微缩建模    /    九格切分')
  }
  if(idx===5){
   if(local<3.1){
    title('05   /   重 建','一桥，百面',['爷爷为什么对着同一座桥，','拍了一百多张照片？'],'真德雷古桥    /    135 个重建视角')
    for(let j=0;j<6;j++){
     let x=733+j%3*359,y=225+Math.floor(j/3)*315
     let p=ramp(local,.12*j,.12*j+.48)
     fade(p,()=>{g.drawImage(photos[j],x,y+17*(1-p),343,257);text('0'+(j+1)+'    /    NEGATIVE',x,y+285,16,dim,500,'monospace')})
    }
   }else{
    const u=(local-3.1)/4.9,pts=u<.506
    title('05   /   重 建',pts?'光的交点':'石头的背面',pts?['同一块石头，在不同照片里','留下了不同的位置。']:['我把这些目光放回原处。','桥洞，真的通了。'],pts?'CUDA PatchMatch    /    3,737,275 个融合点':'多视图纹理融合    /    三维网格')
    ghost(1240,849,440);object({kind:pts?'cloud':'arch',az:-.69+.81*u,el:.54-.34*u,span:4.36,pan:pts?.395:.307,x:.64,y:.478,points:.13+.87*ramp(u,0,.4)})
   }
  }
  if(idx===6){
   let u=local/9,p=mix(0,1,u*.56+.44*ease(u))
   let v=vec(-.07+.13*p,-1.85+2.22*p,.294)
   let absorb=ramp(u,.12,.66)
   fade(absorb,()=>map(63,true))
   object({kind:'arch',eye:v,look:v.clone().add(vec(.057,1,.075-.07*u)),fov:59})
   if(u>.82)fade(ramp(u,.82,1),()=>map(63,true))
   if(u<.74){
    fill(0,941,1920,139,'#112b29de')
    text('我走进了那张照片。',960,1024,40,cream,600,serif,'center')
   }
  }
  if(idx===7)map(t)
  if(idx!==6)chrome(t,idx,idx===7)
  const edge=Math.min(local,(chapters[idx+1]?.[0]||90)-t)
  if(edge<.21&&idx!==6&&!(idx===7&&local<.22))fade(.47*(1-ramp(edge,0,.21)),()=>fill(0,0,1920,1080,cream))
  if(t>89.35)fade(ramp(t,89.35,90),()=>fill(0,0,1920,1080,'#102724'))
 }
 return draw
}
