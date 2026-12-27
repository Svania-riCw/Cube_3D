import {render,resize,vec,ease,pi,mix,clamp,sets,select,photos} from '../core.js'
import {sample,rectified,net,state,approach} from '../sequence.js'
import pose from '../../journey/cv/pose.json'
import trial from '../../journey/cv/trial.json'
import {coda} from './coda.js'
const c=document.getElementById('movie'),S=innerWidth/1920
c.width=innerWidth;c.height=innerHeight
const g=c.getContext('2d',{alpha:false,willReadFrequently:true})
const W=1920,H=1080,ivory='#fff6df',gold='#ffd295',sea='#87eced',night='#041121'
const serif='"Noto Serif CJK SC",serif',sans='"Noto Sans CJK SC",sans-serif',mono='monospace'
const ramp=(t,a,b)=>ease((t-a)/(b-a))
const lerp=(t,a,b,x,y)=>mix(x,y,ramp(t,a,b))
const rect=(x,y,w,h,col)=>{g.fillStyle=col;g.fillRect(x,y,w,h)}
function alpha(a,f){if(a<=0)return;g.save();g.globalAlpha*=clamp(a);f();g.restore()}
function line(pts,col,w=2){g.beginPath();for(let [x,y] of pts)g.lineTo(x,y);g.strokeStyle=col;g.lineWidth=w;g.stroke()}
function text(str,x,y,size,color=ivory,weight=600,font=serif,align='center'){
 g.font=weight+' '+size+'px '+font;g.fillStyle=color;g.textAlign=align;g.fillText(str,x,y)
}
function grad(y,h,a,b){let z=g.createLinearGradient(0,y,0,y+h);z.addColorStop(0,a);z.addColorStop(1,b);rect(0,y,W,h,z)}
function caption(s,tech='',a=1){
 alpha(a,()=>{
  grad(762,280,'#02090f00','#010611f5')
  g.shadowColor='#000';g.shadowBlur=10
  text(s,960,929,46,ivory,600,serif)
  if(tech)text(tech,960,984,25,gold,500,sans)
 })
}
function tag(k,title,en){
 grad(44,174,'#000d1ca6','#01061100')
 rect(88,100,43,3,gold);text('0'+k+'    /    '+en,151,110,24,gold,500,mono,'left')
 text(title,85,176,47,ivory,700,serif,'left')
}
function stage(opts,x=0,y=0,w=W,h=H){
 resize(Math.round(w*S),Math.round(h*S));g.drawImage(render(opts),x,y,w,h)
}
let seed=58
function rnd(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
let fire=Array.from({length:540},()=>[rnd()*1920,rnd()*1080,rnd(),rnd()])
function dust(t,n=1){
 for(let [x,y,a,b] of fire){
  let u=(x+19*t*a+8*Math.sin(.4*t+a*11))%1920,v=(y+2160-t*b*17)%1080,d=1+2*a
  alpha(n*(.08+.46*b*b)*(.63+.37*Math.cos(t+b*21)),()=>rect(u,v,d,d,b>.62?gold:sea))
 }
}
function sheet(w,h){let q=document.createElement('canvas');q.width=w;q.height=h;return q}
const sky=sheet(W,H)
function setsky(){
 let ctx=sky.getContext('2d')
 let a=ctx.createRadialGradient(1020,492,6,970,530,1060)
 for(let [x,color] of [[0,'#37626d'],[.5,'#122e42'],[1,'#030b18']])a.addColorStop(x,color)
 ctx.fillStyle=a;ctx.fillRect(0,0,W,H)
 for(let i=0;i<93000;i++){ctx.fillStyle=i%2?'#e6faff0b':'#03072721';ctx.fillRect(W*rnd(),H*rnd(),1.5,1.5)}
}
setsky()
function aperture(t,r=401,x=960,y=513){
 g.save();g.translate(x,y)
 for(let k of [0,1,2]){
  g.rotate((k===1?-.081:.039)*t+k*.96)
  let d=r*(1+.152*k)
  g.strokeStyle=['#edc67a6b','#afe4fa3a','#88ccec38'][k];g.lineWidth=1.6
  g.beginPath();g.arc(0,0,d,0,2*pi);g.stroke()
  for(let i=0;i<120;i++){
   let v=2*pi*i/120,l=i%10===0?14:4
   line([[d*Math.cos(v),d*Math.sin(v)],[(d+l)*Math.cos(v),(d+l)*Math.sin(v)]],i%10===0?'#ffcd8688':'#b2eef33b',1.3)
  }
  if(k!==1)for(let j=0;j<3;j++){
   g.rotate(pi/6);line([[-d,0],[0,d],[d,0],[0,-d],[-d,0]],'#aedfe526',1.25)
  }
 }
 g.restore()
}
const moves=trial.li_mgc.moves,pre=trial.scramble,slots=state(pre)
if(!state([...pre,...moves]).every(([k,r],i)=>i===k&&!r))throw Error('invalid solve')
function route(u){
 let p=clamp(u)*moves.length,k=Math.floor(p)
 return {moves:pre.concat(moves.slice(0,k)),next:moves[k],portion:p-k}
}
function readout(u){
 let k=Math.min(moves.length,clamp(u)*moves.length|0)
 moves.forEach((m,i)=>{
  let x=960+(i-4.5)*78
  if(i===k)rect(x-32,784,64,52,'#ffcb83')
  text(m,x,822,33,i===k?night:i<k?sea:ivory,500,mono)
 })
}
function capture(t){
 let u=ramp(t,6,7.62),v=ramp(t,8.5,10.4),a=ramp(t,10.3,12.2),x=505-229*v,y=108,d=836
 let srcX=381+49*u,srcY=563+18*u,l=897-62*u
 g.save()
 g.translate(x+d/2,y+d/2);g.rotate(-.065*(1-u))
 g.drawImage(sample,srcX,srcY,l,l,-d/2,-d/2,d,d)
 g.strokeStyle='#eec7948c';g.lineWidth=2;g.strokeRect(-d/2,-d/2,d,d)
 g.restore()
 let pts=pose.pts.map(([p,q])=>[x+d*(p-srcX)/l,y+d*(q-srcY)/l])
 alpha(ramp(t,7.6,8.28),()=>{
  line([...pts,pts[0]],sea,4)
  for(let [p,q] of pts){rect(p-7,q-7,14,14,gold)}
  for(let j of [1,2])for(let k of [0,1]){
   let edge=(i,h)=>pts[i].map((val,m)=>mix(val,pts[h][m],j/3))
   line([edge(k,k+1),edge((k+3)%4,(k+2)%4)],'#b1fff4aa',2)
  }
  let b=lerp(t,7.9,8.85,pts[0][1],pts[2][1])
  alpha(1-v,()=>line([[pts[0][0]-54,b],[pts[2][0]+54,b]],gold,3))
 })
 alpha(v,()=>{
  let l=500,x=1194,y=272
  for(let j of [0,1,2,3])line([pts[j],[x+(j===1||j===2?l:0),y+(j>1?l:0)]],'#dfc0889a',1.4)
  g.drawImage(rectified,x,y,l,l)
  pose.rgb.forEach((c,j)=>alpha(ramp(t,10.22+.16*j,10.87+.16*j),()=>rect(x+j%3*l/3+3,y+Math.floor(j/3)*l/3+3,l/3-6,l/3-6,'rgb('+c.join(',')+')')))
  text('0'+Math.round(9*a)+'   /   09',x+l/2,834,27,sea,500,mono)
 })
 tag(1,'读出一面','CAPTURE')
 caption('在这只魔方上，先找到四个角。','实拍单面示例    /    角点检测与微调   ·   透视校正   ·   九格采色')
}
function main(t){
 g.drawImage(sky,0,0)
 dust(t)
 if(t<13){capture(t);return}
 if(t<21){
  let u=clamp((t-13.55)/6.65)
  aperture(t,385,960,468)
  stage({kind:'color',...route(u),az:.28+.44*ease(u),el:.4+.16*Math.sin(pi*u),y:.44,span:8.05,spread:.18*(1-ramp(t,13,14.3))})
  tag(2,'记住这十步','SOLVE');readout(u)
  caption('用一局数字样例，记下复原的每一步。','六面共 54 格    /    后面的照片和建筑，沿用这组转动')
 }else if(t<26){
  let u=ramp(t,21,26),v=ramp(t,21,22.6)
  aperture(t,400)
  const opts={az:.72*(1-u),el:.40*(1-u),span:8.05-3.33*u,y:.44+.023*u}
  if(v<1)stage({...opts,kind:'color'})
  alpha(v,()=>stage({...opts,kind:'art',level:0}))
  tag(3,'颜色变成影像','CORRESPONDENCE')
  caption('同色的九格看起来一样。换成一座桥呢？','把同一座桥的六张照片，贴到魔方的六面')
 }else if(t<32){
  let u=ramp(t,26.75,31.06)
  net(g,sets.bridge,slots,u,[332,116,1256,740])
  tag(3,'拼回石拱','MATCHING')
  caption('沿着断开的石缝，找回每块的位置和朝向。','LI-MGC 接缝匹配   ·   魔方约束    /    '+(u===1?'54 格位置与朝向全部吻合':'图块匹配过程示意'))
 }else if(t<39){
  let u=ramp(t,32,38.9),z=ramp(t,32.52,36.32)
  aperture(t,403)
  stage({kind:'art',f:2,az:.05+.58*u,el:1.51-1.18*u,pan:.09,level:z*1.25,span:3.94-.3*u,spread:.13*Math.sin(pi*u),sun:5*u,y:.45})
  tag(4,'给照片加上深度','2.5D  /  RELIEF')
  caption(t<35.5?'先让整张照片起伏，再沿九格切开。':'从侧面看，桥洞也被一层表面封住了。','单目相对深度    /    每个像素只记录一个深度值')
 }else if(t<44){
  let u=ramp(t,39,44)
  for(let i=0;i<6;i++){
   let a=ramp(t,39+i*.115,40.06+i*.115),x=960+(i%3-1)*516,y=532+((i/3|0)-.5)*344
   g.save();g.translate(x,y);g.scale(a,1);g.rotate((1-a)*(i%2===0?1:-1)*.16)
   g.beginPath();g.rect(-251,-165,502,330);g.clip()
   let w=510+40*u
   g.drawImage(photos[i],-w/2,-w*.375,w,w*.75)
   grad(94,80,'#07112200','#071122dd')
   text('0'+(i+1),-225,142,24,ivory,500,mono,'left');g.restore()
  }
  tag(5,'再换一个视角','MULTI-VIEW')
  caption('想从桥下走过去，就得看见石拱的内侧。','土耳其   ·   真德雷古桥    /    135 张标定照片中的 6 张')
 }else if(t<51){
  let u=ramp(t,44,51),q=ramp(t,47.35,48.7)
  let opts={az:-.87+1.03*u,el:.49-.34*u,pan:.26,span:3.22-.36*u,y:.46}
  if(q<1)stage({...opts,kind:'cloud',points:.07+.93*ramp(t,44,47.1)})
  alpha(q,()=>stage({...opts,kind:'arch'}))
  tag(5,q<.5?'由点成形':'合上桥拱','RECONSTRUCTION')
  caption(q<.5?'把多个视角看见的空间点合在一起。':'这一次，桥拱下方有了真正的空隙。',q<.5?'多视图立体匹配    /    融合点云  3,737,275 点   ·   画面为降采样显示':'Poisson 曲面重建    /    实拍纹理投影')
 }else{
  let p=(t-51)/5,u=.42*p+.58*ease(p)
  grad(0,H,'#709fb7','#fff1cf');grad(710,370,'#fff1cf00','#466475')
  stage(approach(u))
  alpha(1-ramp(t,52.9,54),()=>caption('现在，穿过去。'))
  alpha(ramp(t,54.87,56),()=>rect(0,0,W,H,'#fff2d5'))
 }
}
select('bridge')
const finale=await coda({g,S,stage,ramp,lerp,text,line,rect,grad,caption,tag,alpha,aperture,dust,sky,sheet,route,readout,ivory,gold,sea,night,serif,sans,mono})
function draw(t){
 g.setTransform(S,0,0,S,0,0);g.globalAlpha=1;rect(0,0,W,H,night)
 if(t>=6&&t<56)main(t);else finale(t)
 let cut=Math.min(...[6,13,26,32,39,44,51,66,71,76].map(x=>Math.abs(x-t)))
 if(cut<.18)alpha(.6*(1-ease(cut/.18)),()=>rect(0,0,W,H,night))
 const h=53
 rect(0,0,W,h,'#020509');rect(0,H-h,W,h,'#020509')
 if(t<.55||t>89.12)alpha(1-Math.min(ramp(t,0,.55),1-ramp(t,89.12,90)),()=>rect(0,0,W,H,'#020509'))
}
await document.fonts.ready
window.expose=t=>{draw(t);return c.toDataURL('image/jpeg',.96).split(',')[1]}
