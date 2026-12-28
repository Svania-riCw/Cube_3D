import {ensureSites,setJourney,captureFaces,renderThumb,pi,clamp,vec} from '../core.js'
import {city,reflect} from './world.js'
import {PRESET_CUBES,SHANGHAI} from '../vault.js'
import {net,state} from '../sequence.js'
import land from '../../postmark/land.json'
import sites from '../atlas/catalog.json'
import trial from '../../journey/cv/trial.json'

export async function coda({g,S,stage,ramp,text,line,rect,grad,caption,tag,alpha,aperture,dust,horizon,ivory,gold,mono,serif}){
 const nyc=PRESET_CUBES.find(c=>c.id==='nyc-mirror').ids
 const trio=['silk-road','shanghai','nyc-mirror'].map(id=>PRESET_CUBES.find(c=>c.id===id))
 const thumbs=[]
 for(const c of trio){
  await ensureSites(c.ids)
  setJourney(c.ids)
  thumbs.push(renderThumb('custom',540))
 }
 const campus=sites.find(s=>s.model==='ShanghaiTech')
 await ensureSites([campus.id])
 const [pearl,,jinmao,financial,art,bund]=SHANGHAI.ids
 const opening=[bund,pearl,art,jinmao,financial,campus.id]
 let active=nyc
 const plates=captureFaces('custom',setJourney(nyc))
 const street=city(nyc,true)
 const scramble=trial.scramble,slots=state(scramble)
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
   text('SHANGHAITECH   /   张江校区',85,164,26,ivory,600,mono,'left')
  })
  alpha(ramp(t,3.42,4.15),()=>caption('把上海，折进掌心。'))
  g.save()
  g.shadowColor='#08251a';g.shadowBlur=6

  text('地图建模   ·   © OpenStreetMap contributors',1848,1040,21,ivory,500,mono,'right')
  g.restore()
 }
 function tunnel(t){
  const u=(t-59)/6
  const light=g.createRadialGradient(960,540,0,960,540,1080)
  for(const [v,c] of [[0,'#fffde6'],[.11,'#ffda97'],[.29,'#5a8697'],[1,'#061625']])light.addColorStop(v,c)
  g.fillStyle=light;g.fillRect(0,0,1920,1080)
  const bend=ramp(u,.08,.85)
  reflect(g,street.draw(1920*S,1080*S,1+10*u,.13+u*.41+bend*1.24,.18+.82*bend,3.85-.79*bend,71-14*u),1920,1080)
  const glow=g.createRadialGradient(960,540,0,960,540,1050)
  for(const [v,c] of [[0,'#fffce7'],[.1,'#ffdf9770'],[.42,'#32658014'],[1,'#041023cc']])glow.addColorStop(v,c)
  g.fillStyle=glow;g.fillRect(0,0,1920,1080);dust(t)
  alpha(1-ramp(u,0,.17),()=>rect(0,0,1920,1080,'#fff2d5'))
  tag(6,'纽约','MIRROR DIMENSION')
 }
 function atlas(t){
  const u=ramp(t,84,86.9)
  g.save();g.translate(960,499);g.scale(.84+.18*u,.84+.18*u)
  const project=(lon,lat)=>[4.85*lon*Math.cos(lat*pi/340)**.72,-4.4*(lat-10)]
  g.fillStyle='#386271';g.beginPath()
  for(const ring of land){
   ring.forEach(([x,y],i)=>i?g.lineTo(...project(x,y)):g.moveTo(...project(x,y)))
   g.closePath()
  }
  g.fill()
  for(const site of sites){
   const [x,y]=project(site.lon,site.lat)
   const r=3+6*Math.exp(-Math.abs(x+850-u*1700)/70)
   rect(x-r,y-r,r*2,r*2,gold)
  }
  g.restore()
  thumbs.forEach((im,i)=>{
   const v=ramp(t,84+i*.24,84.85+i*.24)
   const size=(i===1?618:540)*v
   const x=960+(i-1)*605
   g.drawImage(im,x-size/2,495-size/2,size,size)
   alpha(v,()=>text(trio[i].name,x,821,36,ivory,600,serif))
  })
  caption('147 处地标，选出你的六面。')
 }
 return t=>{
  if(t<6||t>=65)horizon(g,t,t<6||t>=86.9?1:t<75?.46:t<78?.22:t<84?.55:.21)
  const selected=t<6?opening:nyc
  if(active!==selected){setJourney(selected);active=selected}
  if(t<6){home(t);return}
  if(t<65){tunnel(t);return}
  dust(t,.52)
  if(t<75){
   const u=ramp(t,65,72),v=ramp(t,72,75)
   aperture(t,478-76*u)
   stage({kind:'custom',az:-.67+1.33*u+.22*v,el:.32+.22*Math.sin(u*pi)+.13*u,fold:u,
    span:16-7.3*u+.5*v,spread:.08*Math.sin(v*pi),...rotation(scramble,(t-72)/2.94)})
   tag(6,t<72?'六面折叠':'空间打乱','NEW YORK  /  LiDAR')
   alpha(1-ramp(t,70.8,71.9),()=>caption('六处地标，折进掌心。'))
   alpha(Math.exp(-Math.abs(t-71.1)*6)*.35,()=>rect(0,0,1920,1080,'#fff4c2'))
  }else if(t<78){
   net(g,plates,slots,ramp(t,75.35,77.6),[265,104,1390,771])
   caption('从正射切片的边缘，找回位置和朝向。')
  }else if(t<84){
   const u=ramp(t,78,84)
   stage({kind:'custom',...rotation(trial.li_mgc.moves,(t-78)/5.25,scramble),az:.88-.62*u,el:.45+.22*u,span:9.2-.36*u})
   tag(6,'三维复原','54 TILES')
  }else if(t<86.9)atlas(t)
  else{
   const u=ramp(t,86.9,89.8)
   grad(0,720,"#06162984","#06162900")
    stage({kind:'custom',x:.72,y:.465,az:.26+.48*u,el:.52,span:9.55})
   g.save();g.shadowColor='#081423c9';g.shadowBlur=18
   text('方 寸 世 界',539,513,144,'#fff3d9',600,serif)
   line([[187,585],[300,585]],gold,2)
   line([[777,585],[890,585]],gold,2)
   text('W O R L D S   W I T H I N',540,595,29,'#fff4d3',500,mono)
   g.restore()
   text('FUNES.WORLD  ·  CC BY-NC 4.0     /     IGN     /     USGS     /     Natural Earth     /     © OpenStreetMap contributors     /     C. Yurtman     /     Art Institute of Chicago',960,1056,21,ivory,500)
  }
 }
}
