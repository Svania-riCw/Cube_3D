import {ensureSites,setJourney,preset,clamp,vec} from '../core.js'
import {SHANGHAI} from '../vault.js'
import {net} from '../sequence.js'
import sites from '../atlas/catalog.json'

export async function coda({g,test,sea,stage,ramp,text,line,rect,grad,caption,tag,alpha,dust,horizon,ivory,gold,mono,serif}){
 const campus=sites.find(s=>s.model==='ShanghaiTech')
 await ensureSites([...SHANGHAI.ids,campus.id])
 const [pearl,,jinmao,financial,art,bund]=SHANGHAI.ids
 const opening=[bund,pearl,art,jinmao,financial,campus.id]
 let active=preset
 const {scramble,geo,plates,profiles}=test
 function rotation(list,u,initial=[]){
  const n=list.length*clamp(u),i=Math.floor(n)
  return {moves:initial.concat(list.slice(0,i)),next:list[i],portion:n-i}
 }
 function home(t){
  const glide=ramp(t,-.8,3.8),pull=ramp(t,2.9,5.88)
  const focus=vec(.48*(1-glide),1.53*(1-pull),.47*(1-glide))
  stage({kind:'custom',span:.73+1.79*glide+5.5*pull,focus,
   az:-.48+.54*glide+.61*pull,el:.29+.74*glide-.55*pull,
   y:.49-.014*pull})
  alpha(1-ramp(t,3.15,3.95),()=>{
   grad(0,320,'#09212efc','#12313900')
   g.shadowColor='#0c2638';g.shadowBlur=9
   text('上海科技大学',82,110,61,'#fff4cf',600,serif,'left')
   text('计算机视觉课程设计    /    COMPUTER VISION',85,164,26,ivory,600,mono,'left')
  })
  alpha(ramp(t,3.42,4.15),()=>caption('没有原图，能拼回一颗魔方吗？'))
  g.save()
  g.shadowColor='#08251a';g.shadowBlur=6

  text('地图建模   ·   © OpenStreetMap contributors',1848,1040,21,ivory,500,mono,'right')
  g.restore()
 }
 // Compare the two sides of a vertical cut through the central bridge tile.
 // Each edge is sampled clockwise. Reverse B before plotting against A.
 const face=2,edge=(9*face+4)*4+1
 const A=profiles[edge],B=profiles[edge+6]
 const field=test.fields[face],normals=document.createElement('canvas')
 normals.width=normals.height=field.size
 const nc=normals.getContext('2d'),img=nc.createImageData(field.size,field.size)
 for(let i=0;i<field.occ.length;i++){
  if(!field.occ[i])continue
  img.data.set([(1+field.nx[i])*127.5,(1+field.ny[i])*127.5,(1+field.nz[i])*127.5,255],4*i)
 }
 nc.putImageData(img,0,0)
 const curves=[0,4].map(channel=>{
  const sample=(a,i)=>a[i*6+channel]
  const a=Array.from({length:64},(_,i)=>sample(A,i))
  const b=Array.from({length:64},(_,i)=>sample(B,63-i))
  const min=Math.min(...a,...b),range=Math.max(.001,Math.max(...a,...b)-min)
  return [a,b].map(row=>row.map(v=>(v-min)/range))
 })
 function profilesView(t){
  const u=ramp(t,68.7,73.23)
  const x=162,y=232,w=612
  g.drawImage(plates[face],x,y,w,w)
  alpha(ramp(t,70.5,71.35),()=>g.drawImage(normals,x,y,w,w))
  for(let i=1;i<=2;i++){
   line([[x,y+i*w/3],[x+w,y+i*w/3]],'#082135b3',5)
   line([[x+i*w/3,y],[x+i*w/3,y+w]],'#082135b3',5)
  }
  for(const [i,c] of [[-1,sea],[1,gold]]){
   const sx=x+2*w/3+i*5
   line([[sx,y+w/3],[sx,y+2*w/3]],c,5)
   rect(sx-6,y+(1+u)*w/3-6,12,12,ivory)
  }
  text('真德雷古桥   /   '+(t<71?'正射白模':'表面法向'),x+w/2,897,28,ivory)
  for(let row=0;row<2;row++){
   const top=303+row*294
   text(row?'法向的竖直分量':'相对高程  z',925,top-30,34,ivory,500,undefined,'left')
   for(let i=0;i<=4;i++)line([[925,top+42*i],[1745,top+42*i]],'#afe5ef35',1.5)
   curves[row].forEach((values,j)=>{
    const pts=values.map((v,i)=>[925+820*i/63,top+161-155*v]).slice(0,1+Math.round(u*63))
    line(pts,j?gold:sea,3.5)
    const [a,b]=pts.at(-1);rect(a-5,b-5,10,10,j?gold:sea)
   })
  }
  for(let j=0;j<2;j++){
   const x=959+223*j,col=j?gold:sea
   line([[x,833],[x+49,833]],col,4)
   text(j?'右块':'左块',x+68,844,28,col,500,undefined,'left')
  }
  text('64 个采样点',1745,844,27,ivory,500,undefined,'right')
  tag(6,'几何接缝','EDGE PROFILES')
  caption('沿切缝比较高程、坡度和法向，寻找相邻的两块。')
 }
 function reveal(t){
  const u=ramp(t,83,86.95)
  stage({kind:'custom',x:.50+.22*u,y:.50-.035*u,az:.31,el:.61-.05*u,span:8.75+.80*u})
  alpha(ramp(t,83.5,84.3)*(1-ramp(t,86.38,87)),()=>{
   grad(0,720,'#06162984','#06162900')
   text('从像素到几何',531,465,75,ivory,600,serif)
   text('从感知到复原',531,575,75,gold,600,serif)
   text('本局位置与朝向核验通过',531,681,31,sea,500)
  })
 }
 return t=>{
  horizon(g,t,t<6||t>=87?1:t<64?.48:t<68.5?.35:t<78?.19:t<83?.5:.5+.5*ramp(t,83,87))
  const selected=t<6?opening:preset
  if(active!==selected){setJourney(selected);active=selected}
  if(t<6){home(t);return}
  dust(t,.42)
  if(t<64){
   const u=ramp(t,59,64),q=ramp(t,59.7,61.66)
   const opts={kind:'custom',f:2,az:.10+.29*u,el:.19+.77*u,span:2.19+1.84*u,pan:.28,spread:.22*ramp(t,61.2,63.9)}
   if(q<1)stage(opts)
   if(q>0){
    g.save();g.beginPath();g.rect(0,0,q*1920,1080);g.clip()
    stage({...opts,clay:true});g.restore()
    if(q<1)rect(q*1920-2,0,4,1080,gold)
   }
   tag(6,'去掉纹理','RGB   /   WHITE CLAY')
   caption('去掉颜色，只凭形状还能拼回古桥吗？')
   alpha(1-ramp(t,59,59.68),()=>rect(0,0,1920,1080,'#fff2d5'))
  }else if(t<68.5){
   const u=ramp(t,64,65.25)
   stage({kind:'custom',clay:true,...rotation(scramble,(t-65)/3.1),az:.23+.29*u,el:.33+.17*u,span:5.8+3.55*u,spread:.12*(1-u)})
   tag(6,'白模打乱','6 FACES   /   54 TILES')
   caption('六座建筑切成 54 块，留下 216 条有向边。')
  }else if(t<74)profilesView(t)
  else if(t<78){
   net(g,plates,geo.slots,ramp(t,74.12,76.52),[178,152,1160,740],true)
   tag(6,'盲拼核验','POSITION + ORIENTATION')
   text('本局正确块数',1395,328,34,ivory,600,undefined,'left')
   for(const [j,method,n,col] of [[0,'白模 RGB',test.clay.count,'#ffa584'],[1,'纯几何 + 群约束',geo.count,sea]]){
    text(method,1395,446+j*197,31,col,500,undefined,'left')
    text(j&&t<76?'···':n+' / 54',1395,529+j*197,57,col,600,mono,'left')
   }
   caption('求解器只接收边界特征，最后核对位置和朝向。')
  }else if(t<83){
   const u=clamp((t-78.07)/3.78)
   stage({kind:'custom',...rotation(geo.moves,u,scramble),clay:t<81.87,az:.52-.21*u,el:.50+.11*u,span:9.35-.6*u})
   tag(6,'复原回放','VERIFIED SOLUTION')
   const n=geo.moves.length
   text(geo.moves.join('  '),960,952,41,gold,600,mono)
   text(u===1?'校验通过   ·   54 / 54':Math.floor(n*u)+' / '+n+' 步',960,1018,30,ivory)
  }else if(t<87)reveal(t)
  else{
   const u=ramp(t,87,89.8)
   grad(0,720,'#06162984','#06162900')
   stage({kind:'custom',x:.72,y:.465,az:.31+.28*u,el:.56,span:9.55})
   g.save();g.shadowColor='#081423c9';g.shadowBlur=18
   text('方 寸 世 界',539,513,144,'#fff3d9',600,serif)
   text('计算机视觉课程设计    /    COMPUTER VISION',539,609,31,ivory,500)
   g.restore()
   text('FUNES.WORLD  ·  CC BY-NC 4.0     /     © OpenStreetMap contributors     /     C. Yurtman     /     Art Institute of Chicago',960,1056,21,ivory,500)
  }
 }
}
