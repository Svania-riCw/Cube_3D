import {bytes,pic,gallery,render,resize,ease,pi,mix,clamp,sets,select,photos} from '../core.js'
import {sample,rectified,net,state,approach} from '../sequence.js'
import pose from '../../journey/cv/pose.json'
import trial from '../../journey/cv/trial.json'
import {coda} from './coda.js'
const c=document.getElementById('movie'),S=innerWidth/1920
c.width=innerWidth;c.height=innerHeight
const g=c.getContext('2d',{alpha:false,willReadFrequently:true})
const W=1920,H=1080,ivory='#fff6df',gold='#ffd295',sea='#87eced',night='#041121'
document.fonts.add(await new FontFace('Pixel',bytes('pixel')).load())
const [clouds,woods]=await Promise.all(['clouds','woods'].map(k=>pic(k,'image/svg+xml')))
await gallery('art',12)
function meadow(t){
 grad(0,H,'#478af6','#c4edff')
 g.imageSmoothingEnabled=false
 for(let x=-t*18%1440;x<W;x+=1440)g.drawImage(clouds,x,10,1440,465)
 g.drawImage(woods,0,H-454,W,454)
 g.imageSmoothingEnabled=true
}
const sans='"Noto Sans CJK SC",sans-serif',mono='monospace'
const ramp=(t,a,b)=>ease((t-a)/(b-a))
const lerp=(t,a,b,x,y)=>mix(x,y,ramp(t,a,b))
const rect=(x,y,w,h,col)=>{g.fillStyle=col;g.fillRect(x,y,w,h)}
function alpha(a,f){if(a<=0)return;g.save();g.globalAlpha*=clamp(a);f();g.restore()}
function line(pts,col,w=2){g.beginPath();for(let [x,y] of pts)g.lineTo(x,y);g.strokeStyle=col;g.lineWidth=w;g.stroke()}
function text(str,x,y,size,color=ivory,weight=600,font=sans,align='center'){
 g.font=weight+' '+size+'px '+font;g.fillStyle=color;g.textAlign=align;g.fillText(str,x,y)
}
function grad(y,h,a,b){let z=g.createLinearGradient(0,y,0,y+h);z.addColorStop(0,a);z.addColorStop(1,b);rect(0,y,W,h,z)}
function caption(s){
 g.save()
  grad(805,275,'#04121a00','#04121ae0')
  g.shadowColor='#031124';g.shadowBlur=9
  text(s,960,970,47,ivory,600,sans)
 g.restore()
}
function tag(k,title,en){
 g.save()
 g.font='32px Pixel'
 const width=g.measureText(title).width+56
 rect(76,73,width,60,'#41240e')
 rect(80,77,width-8,52,'#ffe8ac')
 rect(85,82,6,42,'#d48130')
 text(title,102,114,32,'#512d14',400,'Pixel','left')
 g.shadowColor='#03132a';g.shadowBlur=8
 text(en,81,165,21,ivory,600,mono,'left')
 g.restore()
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
 caption('四个角，定出九格颜色。')
}
function main(t){
 g.drawImage(sky,0,0)
 dust(t)
 if(t<13){capture(t);return}
 if(t<20){
  const u=clamp((t-13.4)/6)
  aperture(t,396)
  stage({kind:'color',...route(u),az:-.38+1.05*u,el:.57-.22*u,span:7.5-1.6*u,y:.47,spread:.28*(1-ramp(t,13,14.5))})
  tag(2,'转层复原','SOLVE')
  caption('六面，五十四格。')
 }else if(t<26){
  const u=ramp(t,20,26)
  const opts={kind:'art',level:0,span:5.9-1.49*u,az:.67*(1-u),el:.35*(1-u),y:.47}
  const galleryNames=['edo','art','bridge']
  if(t<21)stage({...opts,kind:'color'})
  galleryNames.forEach((name,j)=>{
   const start=20+j*2
   if(t<start||t>=start+3)return
   select(name)
   g.save()
   g.beginPath();g.rect(0,0,W*ramp(t,start,start+1),H);g.clip()
   stage(opts);g.restore()
  })
  tag(3,'图案魔方','GALLERY')
  caption('换上一幅画，每一格都有了方向。')
 }else if(t<32){
  const u=ramp(t,26.9,31.2)
  net(g,sets.bridge,slots,u,[276,100,1368,788])
  tag(3,'盲拼','54 TILES')
  caption('沿着断开的石缝，拼回这座桥。')
 }else if(t<40){
  select('bridge')
  const u=ramp(t,32,39.9),z=ramp(t,33,37.8)
  const opts={kind:'art',f:2,az:.05+.58*u,el:1.56-1.24*u,pan:.09,level:z*1.45,span:3.56-.72*u,spread:.16*Math.sin(pi*u),sun:5*u,y:.45}
  stage(opts)
  const q=ramp(t,32.1,34.8),x=960+(q-.5)*940
  alpha(Math.sin(pi*q),()=>{
   g.save();g.beginPath();g.rect(x-225,0,225,H);g.clip()
   g.drawImage(depth,490,16,940,940);g.restore()
   line([[x,32],[x,924]],gold,4)
  })
  tag(4,'单目深度','RELIEF')
  caption(t<36?'从一张照片，读出远近。':'可我们能穿过桥洞吗？')
 }else if(t<45){
  const q=ramp(t,40,45)
  photos.forEach((im,i)=>{
   const a=ramp(t,40+i*.12,40.84+i*.12)
   const x=960+(i%3-1)*(538+90*q),y=506+((i/3|0)-.5)*(366+64*q)
   g.save();g.translate(x,y);g.scale(a*(1+.18*q),a*(1+.18*q))
   g.rotate((1-a)*(i-2)*.12)
   g.drawImage(im,0,im.height*.06,im.width,im.height*.88,-262,-175,524,350);g.restore()
  })
  tag(5,'多视角','135 VIEWS')
  caption('一百三十五个视角，绕到石拱背后。')
 }else if(t<53){
  const u=ramp(t,45,53)
  const opts={az:-.96+1.06*u,el:.54-.39*u,pan:.29,span:3.19-1.25*u,y:.48}
  const layers=[{kind:'cloud',points:.02+.98*ramp(t,45,48)},{kind:'real',f:2,xray:1},{kind:'arch'}]
  layers.forEach((layer,i)=>{
   const start=[45,47.95,49.85][i]
   if(t<start||t>=[48.95,50.85,53][i])return
   const x=i?W*ramp(t,start,start+1):W
   g.save();g.beginPath();g.rect(0,0,x,H);g.clip()
   stage({...opts,...layer})
   if(x<W)rect(x-2,0,4,H,gold)
   g.restore()
  })
  tag(5,t<48.45?'融合点云':t<50.35?'网格剖切':'实景纹理',t<48.45?'3,737,275 PTS':t<50.35?'WIREFRAME':'TEXTURE')
 }else{
  let p=(t-53)/6,u=.42*p+.58*ease(p)
  grad(0,H,'#709fb7','#fff1cf');grad(710,370,'#fff1cf00','#466475')
  stage(approach(u))
  alpha(1-ramp(t,54.8,56.2),()=>caption('现在，从桥下穿过去。'))
  alpha(ramp(t,57.85,59),()=>rect(0,0,W,H,'#fff2d5'))
 }
}
const depth=await pic('hbridge2','image/png')
const finale=await coda({g,S,stage,ramp,text,line,rect,grad,caption,tag,alpha,aperture,dust,sky,sheet,ivory,gold,sea,night,mono,meadow})
function draw(t){
 g.setTransform(S,0,0,S,0,0);g.globalAlpha=1;rect(0,0,W,H,night)
 if(t>=6&&t<59)main(t)
 else finale(t)
 const gap=Math.min(...[6,13,26,32,40,45,53,65,75,78,84].map(x=>Math.abs(x-t)))
 if(gap<.18)alpha(.55*(1-ease(gap/.18)),()=>rect(0,0,W,H,night))
 if(t<.4||t>89.25)alpha(1-Math.min(ramp(t,0,.4),1-ramp(t,89.25,90)),()=>rect(0,0,W,H,night))
}
await document.fonts.ready
window.expose=t=>{draw(t);return c.toDataURL('image/jpeg',.96).split(',')[1]}
