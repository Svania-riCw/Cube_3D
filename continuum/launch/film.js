// A 102-second product film. All CGI uses the project's actual geometry and moves.
import {bridge,render,resize,gallery,select,scene,palette,clamp,ease,mix,vec,pic,bytes,getArtDepthInfo,setArtDepthEngine,photos,sets} from '../core.js'
import {experiment} from '../mirror/experiment.js'
import {state} from '../sequence.js'
import * as T from 'three'
import {inserts} from './inserts.js'
const c=document.getElementById('movie')
c.width=innerWidth;c.height=innerHeight
const g=c.getContext('2d',{alpha:false,willReadFrequently:true})
const W=1920,H=1080,s=innerWidth/W
const white='#f9f9f7',black='#101113',muted='#94979d',ash='#585b60',accent='#9ef2d2'
const ramp=(u,a,b)=>ease((u-a)/(b-a))
const out=x=>1-(1-clamp(x))**4
const enter=(t,start=0,d=.78)=>out((t-start)/d)
const box=(x,y,w,h,col,r=0)=>{g.fillStyle=col;if(r){g.beginPath();g.roundRect(x,y,w,h,r);g.fill()}else g.fillRect(x,y,w,h)}
const rule=(x,y,x2,y2,col,w=2)=>{g.beginPath();g.moveTo(x,y);g.lineTo(x2,y2);g.strokeStyle=col;g.lineWidth=w;g.stroke()}
function alpha(a,f){if(a<=0)return;g.save();g.globalAlpha*=clamp(a);f();g.restore()}
const cn='"Liberation Sans",Arial,sans-serif',latin='"Liberation Sans",Arial,sans-serif'
function text(str,x,y,size,col=white,weight=500,align='left',tracking=0,font=cn){
 g.save();g.font=weight+' '+size+'px '+font;g.fillStyle=col;g.textAlign=align;g.letterSpacing=tracking+'px';g.fillText(str,x,y);g.restore()
}
const en=(str,x,y,size,col=white,weight=600,align='left',tracking=-.03*size)=>text(str,x,y,size,col,weight,align,tracking,latin)
function reveal(str,x,y,size,p,col=white,w=700,a='left',font=cn,tracking=-size*.045){
 g.save();g.beginPath();g.rect(0,y-size*1.12,W,size*1.32);g.clip()
 alpha(Math.min(1,p*2),()=>text(str,x,y+size*1.15*(1-p),size,col,w,a,tracking,font))
 g.restore()
}
function wash(light=false,x=1260,y=420){
 const bg=g.createRadialGradient(x,y,10,x,y,1400)
 bg.addColorStop(0,light?'#ffffff':'#26282c');bg.addColorStop(.58,light?'#f5f5f3':'#101113');bg.addColorStop(1,light?'#e7e8e7':'#040405')
 box(0,0,W,H,bg)
}
function shadow(x,y,w,h,opacity=.24){
 g.save();g.translate(x,y);g.scale(w,h)
 const bg=g.createRadialGradient(0,0,0,0,0,1)
 bg.addColorStop(0,'rgba(8,12,20,'+opacity+')');bg.addColorStop(1,'rgba(13,17,24,0)')
 box(-1,-1,2,2,bg);g.restore()
}
function edge(label,t,light=false){
 const a=enter(t),col=light?ash:'#bcbec0'
 alpha(a,()=>en(label,110,109+19*(1-a),25,col,600,'left',3.4))
}
function headline(a,b,t,light=false,x=111,y=474,size=97){
 const col=light?black:white
 reveal(a,x,y,size,enter(t),col,700)
 if(b)reveal(b,x,y+size*1.22,size,enter(t,.10),light?'#797c7d':'#a2a6ab',700)
}
function cut(t,d,light=false){
 const a=Math.max(0,1-Math.min(t,d-t)/.19)
 if(a>0)alpha(a*.62,()=>box(0,0,W,H,light?'#efefed':'#060607'))
}
await gallery('art',12)
await gallery('bridge',42)
const test=await experiment([3,1,2,4,5,0])
const atlas=new T.Texture(await pic('atlas'))
atlas.flipY=false;atlas.colorSpace=T.SRGBColorSpace;atlas.needsUpdate=true;atlas.anisotropy=4
const stone=new T.MeshLambertMaterial({map:atlas})
const wire=new T.MeshBasicMaterial({color:0xffd5a0,wireframe:true,transparent:true,opacity:.33})
scene.traverse(m=>{if(m.isPoints){m.material.color.setRGB(1.7,1.48,1.28)}})
select('bridge')
setArtDepthEngine('bridge','distill')
const get=id=>JSON.parse(new TextDecoder().decode(bytes(id)))
const trace=get('sequence')
const moves=trace.solution
const inverse=moves.slice().reverse().map(m=>m.endsWith('2')?m:m.endsWith("'")?m[0]:m+"'")
const raw=state(inverse).map(([i])=>'URFDLB'[Math.floor(i/9)]).join('')
if(raw!==trace.events.at(-1).board)throw Error('Turn sequence and physical reference differ')
palette([0xfaf8ed,0xe02837,0x00b883,0xffd128,0xff7329,0x2767f2])
// Satin face material with a studio strip reflected in its clear coat.
const painted=new WeakSet()
scene.onBeforeRender=()=>{
 scene.traverseVisible(obj=>{
  const m=obj.material
  if(!m?.isMeshPhongMaterial||painted.has(m))return
  painted.add(m)
  const rim=obj.geometry.type==='BoxGeometry'
  if(rim){m.color.setHex(0x101115);m.shininess=68;m.specular.setHex(0x45494e)}
  m.onBeforeCompile=shader=>{
   shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
    vec3 rr=reflect(-normalize(vViewPosition),normal);
    float fres=pow(1.-max(0.,dot(normal,normalize(vViewPosition))),3.);
    float strip=smoothstep(.05,.75,rr.y+rr.x*.38)*(.5+.5*cos(rr.x*3.));
    float edgeLight=1.-smoothstep(.03,.13,abs(rr.x-rr.y*.30+.63));
    outgoingLight+=vec3(.95,.98,1.)*(.115*strip+.145*edgeLight+.26*fres)*${rim?'1.25':'.74'};
    outgoingLight*=.88+.16*smoothstep(-2.,2.,vViewPosition.y);
    #include <opaque_fragment>`)
  }
  m.customProgramCacheKey=()=>rim?'edge':'sticker'
  m.needsUpdate=true
 })
}
function stage(opts){
 resize(c.width,c.height)
 g.drawImage(render({...opts,studioLight:!!opts.clay}),0,0,W,H)
}
function turn(m,u,base=[]){
 const p=clamp(u)*m.length,i=Math.floor(p)
 return {moves:base.concat(m.slice(0,i)),next:m[i],portion:p-i}
}
const U={g,box,rule,text,en,enter,alpha,white,black,muted,ash,accent,headline,edge,shadow,ramp,wash,cut,stage,reveal,latin,cn,W,H,test,get,trace}
const panels=await inserts(U)
function opener(t){
 const p=ramp(t,1.15,3.95),y=.483
 wash(false,1260,450)
 const zoom=mix(1.92,6.74,p)
 shadow(1334,945,460,60,.44*p)
 stage({kind:'color',x:.5+.19*p,y,span:zoom,az:-1.03+.10*p+t*.079,el:.78-.41*p,spread:.17*(1-ramp(t,.2,3.8)),moves:inverse.slice(0,-1),next:inverse.at(-1),portion:ramp(t,.36,2.3)})
 const a=enter(t,2.42,1.05)
 alpha(a,()=>en('SHANGHAITECH   /   COMPUTER VISION',114,305+18*(1-a),23,'#c0c3c7',600,'left',3))
 reveal('CUBE',99,541,242,enter(t,2.44,1),white,700,'left',latin,-16)
 reveal('WORLDS WITHIN',114,647,48,enter(t,2.68,.94),white,500,'left',cn,8)
 alpha(enter(t,3.12),()=>text('Two ways to read a cube.',117,766,36,'#bdc0c4',400))
 if(t<.6)alpha(1-ramp(t,0,.6),()=>box(0,0,W,H,'#020202'))
}
function solve(t){
 wash(true,1210,440)
 const p=clamp((t-.57)/5.65)
 const u=ramp(t,0,7)
 shadow(1340,940,480,70,.23)
 stage({kind:'color',...turn(moves,p,inverse),az:-.39+u*1.06,el:.33+.23*u,span:6.36+.31*Math.cos(t*.72),x:.692,y:.477})
 edge('SOLVE   /   VLM 03',t,true)
 headline('54 stickers.','One solution.',t,true,111,450,99)
 const n=Math.min(moves.length,Math.floor(p*moves.length))
 alpha(enter(t,.42),()=>{
   en(String(n).padStart(2,'0'),111,782,100,black,700)
   en('/ '+moves.length,245,780,46,ash,500)
   text('moves',355,779,38,ash)
   for(let j=0;j<moves.length;j++)box(118+26*j,842,19,7,j<n?black:'#caccce',3)
 })
}
function art(t){
 const p=ramp(t,.1,5.96)
 wash(false,1200,500)
 const opts={kind:'art',level:0,x:.71-.21*ramp(t,3.9,6),span:5.65-2.97*ramp(t,2.16,6),az:.82*(1-p),el:.52*(1-p),y:.5}
 const names=['edo','art','bridge']
 const i=t<1.91?0:t<3.36?1:2
 select(names[i]);stage(opts)
 alpha(1-ramp(t,3.56,4.5),()=>{edge('PICTURE CUBE',t);headline('From colors','to pictures.',t,false,111,467,98)})
}
function relief(t){
 select('bridge')
 wash(false,1170,490)
 const p=ramp(t,0,4.1)
 stage({kind:'art',f:2,az:.1+.72*p,el:1.45-1.17*p,pan:.1+.23*p,level:.4+1.04*p,span:3.65-1.5*p,y:.58,spread:.055*Math.sin(Math.PI*p),sun:6*p})
 alpha(enter(t)*(1-ramp(t,3.1,3.88)),()=>text('What lies behind the dome?',960,163,58,white,600,'center',-1.5))
}
function sky(t){
 const bg=g.createLinearGradient(0,0,0,H)
 bg.addColorStop(0,'#05050b');bg.addColorStop(.49,'#20202c');bg.addColorStop(.82,'#866352');bg.addColorStop(1,'#ffb374')
 box(0,0,W,H,bg)
 const x=1470-64*t,y=775
 const halo=g.createRadialGradient(x,y,0,x,y,780)
 halo.addColorStop(0,'#fff1cbbb');halo.addColorStop(.16,'#ffa75865');halo.addColorStop(1,'#f77e4100')
 box(0,0,W,H,halo)
}
function build(t){
 const u=t/8,p=ramp(t,5.53,8.9)
 sky(t)
 alpha(.56*(1-ramp(t,4.1,6)),()=>box(0,0,W,H,"#030919"))
 const opts={az:-1.15+u*1.72,el:.48-.14*u-.29*p,focus:vec(.19*p,.45*p,.68+.28*p),span:3.91-.21*u-1.22*p,y:.495+.045*p}
 if(t<3.5)stage({...opts,kind:'cloud',points:1})
 else if(t<5.5){bridge.material=wire;stage({...opts,kind:'arch'})}
 else{bridge.material=stone;stage({...opts,kind:'arch',sun:t-4})}
 const label=t<3.5?'Point cloud':t<5.5?'Mesh':'Texture'
 const sub=t<3.5?'01   /   228 AERIAL VIEWS':t<5.5?'02   /   TRIANGULATION':'03   /   COLOR MAPPING'
 alpha(enter(t)*(1-ramp(t,6.8,7.92)),()=>{
  en(sub,110,116,26,'#e6d9cb',600,'left',2.7)
  en(label,105,218,77,white,600)
 })
}
function pass(t){
 const u=t/6,q=ramp(t,.2,5.9)
 sky(8+t)
 bridge.material=stone
 stage({kind:'arch',az:.57+1.95*u,el:.10+.47*q+.12*Math.sin(u*Math.PI*2),focus:vec(.16-.11*q,.37-.28*q,.91-.23*q),span:2.74+1.4*q,y:.54,sun:4.5-t*.8,fov:31+20*Math.sin(u*Math.PI)})
 alpha(enter(t,.3)*(1-ramp(t,4.65,5.44)),()=>{en('SELIMIYE',108,141,71,white,600);text('Edirne, Türkiye',113,202,30,'#f3e7d7',500)})
 alpha(ramp(t,5.48,6),()=>box(0,0,W,H,'#f4f4f2'))
}
function clay(t){
 wash(true,1265,417)
 if(t<4.5){
  const p=ramp(t,-.3,4.7),q=ramp(t,.83,2.77)
  const opts={kind:'custom',f:2,az:.11+.36*p,el:.24+.72*p,span:3.29+1.25*p,pan:.64,spread:.15*ramp(t,2.2,4.5),x:.65+.07*p,y:.49}
  if(q<1)stage(opts)
  if(q>0){g.save();g.beginPath();g.rect(0,0,1920*q,1080);g.clip();stage({...opts,clay:true});g.restore()}
  alpha(enter(t,.1),()=>{edge('GEOMETRY',t,true);headline('No texture.','Just shape.',t,true,111,461,95)})
  alpha(1-ramp(t,0,.48),()=>box(0,0,W,H,'#f4f4f2'))
 }else{
  const p=ramp(t,4.5,6.2)
  shadow(964,1000,494,92,.23)
  stage({kind:'custom',clay:true,...turn(test.scramble,(t-5.35)/3.85),az:.18+.49*p+.02*(t-5),el:.3+.21*p,span:6.98+1.95*p,spread:.08*(1-p)})
  alpha(enter(t,5.17),()=>{en('54',106,240,132,black,700);text('tiles',110,302,39,ash);en('216',1806,888,116,black,700,'right');text('directed edges',1806,947,39,ash,500,'right')})
 }
}
function resolve(t){
 const p=clamp((t-.12)/4.25)
 wash(false,995,405)
 const u=ramp(t,-.6,5.2)
 const opts={kind:'custom',...turn(test.geo.moves,p,test.scramble),az:.74-.45*u,el:.47+.14*u,span:9.68-.7*u,y:.484}
 stage({...opts,clay:t<4.36})
 const k=Math.floor(test.geo.moves.length*p)
 alpha(1-ramp(t,4.28,4.95),()=>{for(let i=0;i<8;i++)en(test.geo.moves[i],657+i*88,1002,32,i<k?white:'#73767c',600,'center')})
}
function finish(t){
 const p=ramp(t,0,2.9)
 wash(false,1305,452)
 stage({kind:'custom',x:.50+.195*p,y:.484,az:.29-.096*t,el:.61-.043*t,span:8.98+.34*p})
 alpha(enter(t,1.32),()=>en('CUBE',103,496,220,white,700,'left',-15))
 reveal('WORLDS WITHIN',111,590,46,enter(t,1.56),white,500,'left',cn,7)
 alpha(enter(t,1.98),()=>text('Six buildings. One cube.',117,724,39,'#c6c8cd',400))
 alpha(enter(t,2.35),()=>en('FUNES.WORLD   ·   CC BY-NC 4.0      /      © OpenStreetMap contributors      /      C. Yurtman      /      Art Institute of Chicago',960,1032,21,'#abaeb5',500,'center',.22))
 alpha(ramp(t,6.1,7),()=>box(0,0,W,H,'#000'))
}
const scenes=[[0,opener],[6,panels.yolo],[13,panels.vlm],[20,panels.picks],[25,solve],[32,art],[38,panels.seams],[44,panels.depth],[48,relief],[52,panels.match],[57,build],[65,pass],[71,clay],[80.5,panels.profile],[86,panels.fit],[90,resolve],[95,finish]]
window.expose=t=>{
 g.setTransform(s,0,0,s,0,0);g.globalAlpha=1;g.imageSmoothingQuality='high'
 const [start,fn]=scenes.findLast(([k])=>k<=t)
 const duration=(scenes.find(([k])=>k>start)?.[0]??102)-start
 fn(t-start)
 if([6,13,20,25,32,38,44,52,57,80.5,86,90].includes(start))cut(t-start,duration,[6,25,44,80.5].includes(start))
 return c.toDataURL('image/jpeg',.965).split(',')[1]
}
