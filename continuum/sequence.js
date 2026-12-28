import {vec,ease,pi,mix,pic,gallery,faces} from './core.js'
import rules from '../journey/data/rules.json'
import tests from '../journey/data/audit.json'
export const sample=await pic('sample'),rectified=await pic('front','image/png')
export const a100=tests.trials[0]
await gallery('bridge')
const ramp=(x,a,b)=>ease((x-a)/(b-a))
export function state(moves){
 let p=Array.from({length:54},(_,i)=>[i,0])
 for(let step of moves){let [to,d]=rules.m[step],out=[];p.forEach(([k,r],i)=>out[to[i]]=[k,(r+d[i])%4]);p=out}
 return p
}
export function net(g,images,slots,u,box,highlight=false){
 const [x,y,w,h]=box,z=Math.min(w/9.7,h/6.6)
 const pos=j=>[x+w/2+((j/9|0)%3*3.3+(j%3)-4.3)*z,y+h/2+((j/27|0)*3.35+(j/3|0)%3-2.675)*z]
 slots.forEach(([k,r],s)=>{
  const img=images[k/9|0],d=img.width/3,[a,b]=pos(s),[c,e]=pos(k),q=ramp(u,(k%9)*.016,.82+(k%9)*.02),j=Math.sin(q*pi),size=(.915+.074*q-.19*j)*z
  g.save();g.translate(mix(a,c,q),mix(b,e,q)-j*z*(.2+(k%7)*.06));g.rotate((r===3?-1:r)*(1-q)*pi/2)
  g.drawImage(img,(k%3)*d,((k/3|0)%3)*d,d,d,-size/2,-size/2,size,size)
  if(highlight&&q>.87&&u<1){
   g.strokeStyle='rgba(255,214,98,'+Math.sin((q-.87)/.13*pi)+')'
   g.lineWidth=Math.max(1,z*.034);g.strokeRect(-size/2,-size/2,size,size)
  }
  g.restore()
 })
}

// 4-step interactive CV blind-solve visualizer:
// step 0: 54 scrambled patches + 216 directed edge descriptor scan
// step 1: 6 center anchor orientation enumeration (4^6) + seam compatibility graph + Supercube ECC check
// step 2: smooth reassembly of 54 pieces into the 6 reconstructed target faces
export function drawBlindStep(g,images,slots,step,p,box,meta={}){
 const [bx,by,bw,bh]=box
 // Clean dark-slate CV survey panel so edge highlights and match links pop over sky backdrop
 g.save()
 g.fillStyle='rgba(10, 26, 38, 0.90)'
 g.strokeStyle='rgba(245, 191, 106, 0.72)'
 g.lineWidth=Math.max(2,bw/480)
 g.fillRect(bx,by,bw,bh)
 g.strokeRect(bx,by,bw,bh)

 const padX=bw*.032,headH=Math.max(54,bh*.13),footH=Math.max(30,bh*.075)
 const inner=[bx+padX,by+headH,bw-padX*2,bh-headH-footH]
 const [x,y,w,h]=inner
 const z=Math.min(w/9.9,h/6.95)
 const pos=j=>[x+w/2+((j/9|0)%3*3.38+(j%3)-4.38)*z,y+h/2+((j/27|0)*3.48+(j/3|0)%3-2.74)*z]

 // Step header text
 const titles=[
  ['STEP 01 / 04 · 观测 54 张乱图','算法仅收到打乱后的 54 块贴片（无原图 · 无历史），逐块采样 216 条有向边界'],
  ['STEP 02 / 04 · 216 边接缝匹配与群论校验','枚举 6 个中心 4⁶ 种朝向 → 12 棱块 / 8 角块匈牙利最优匹配 → 三阶魔方物理约束校验'],
  ['STEP 03 / 04 · 无原图拼回六面目标','按匹配位姿将 54 块碎片平移并旋转归位，完整重建 6 面目标图（54 / 54）']
 ][step]||['','']

 const fsTitle=Math.max(13,Math.round(bw*.019))
 const fsSub=Math.max(11,Math.round(bw*.0135))
 g.fillStyle='#ffdc6b'
 g.font='700 '+fsTitle+'px ui-monospace, SFMono-Regular, Consolas, "Noto Sans CJK SC", sans-serif'
 g.textAlign='left';g.textBaseline='top'
 g.fillText(titles[0],bx+padX,by+bh*.024)
 g.fillStyle='#d2e5ec'
 g.font='500 '+fsSub+'px "Noto Sans CJK SC", system-ui, sans-serif'
 g.fillText(titles[1],bx+padX,by+bh*.024+fsTitle*1.45)

 // Face labels above each 3x3 block
 const faceNames=meta.faceNames||faces.split('').map(f=>f+' 面')
 g.font='600 '+Math.max(11,Math.round(z*.22))+'px "Noto Sans CJK SC", monospace'
 g.textAlign='center';g.textBaseline='bottom'
 for(let f=0;f<6;f++){
  const [cx,cy]=pos(f*9+1)
  g.fillStyle=step===2&&p>.85?'#ffdc6b':'rgba(175, 214, 224, 0.86)'
  g.fillText(step===2?faceNames[f]:('观测面 '+(f+1)+' ('+faces[f]+')'),cx,cy-z*.62)
 }

 // Inverse map: target index k -> scrambled slot s
 const where=new Int32Array(54)
 slots.forEach(([k],s)=>{where[k]=s})

 if(step===0){
  // Step 0: 54 scrambled patches + animated 216 directed edge descriptor scan
  const scanCount=Math.floor(ease(Math.min(1,p*1.15))*54)
  slots.forEach(([k,r],s)=>{
   const img=images[k/9|0],d=img.width/3,[px,py]=pos(s),size=.90*z
   g.save();g.translate(px,py);g.rotate((r===3?-1:r)*pi/2)
   g.drawImage(img,(k%3)*d,((k/3|0)%3)*d,d,d,-size/2,-size/2,size,size)
   g.restore()
   // Draw 4 directed border sampling strips (cyan/amber) as scan sweeps across all 54 tiles
   if(s<=scanCount){
    const fresh=s>=scanCount-5
    g.save()
    g.strokeStyle=fresh?'#ffdc6b':'rgba(104, 224, 214, 0.62)'
    g.lineWidth=fresh?Math.max(2,z*.05):Math.max(1,z*.025)
    g.strokeRect(px-size/2,py-size/2,size,size)
    // Corner ticks indicating 4 directed sides
    const tick=size*.14
    g.fillStyle=fresh?'#ffdc6b':'rgba(104, 224, 214, 0.78)'
    g.fillRect(px-tick/2,py-size/2-1,tick,2.2)
    g.fillRect(px-tick/2,py+size/2-1,tick,2.2)
    g.fillRect(px-size/2-1,py-tick/2,2.2,tick)
    g.fillRect(px+size/2-1,py-tick/2,2.2,tick)
    g.restore()
   }
  })
  // Bottom metric strip
  const sampled=Math.min(216,(scanCount+1)*4)
  g.fillStyle='#88dfd5';g.font='600 '+fsSub+'px monospace';g.textAlign='left';g.textBaseline='middle'
  g.fillText('已采样有向边：'+sampled+' / 216 条   ·   当前状态：乱序 54 块（未知目标图）',bx+padX,by+bh-footH*.5)
 }else if(step===1){
  // Step 1: 54 scrambled tiles + 6 center orientation anchors + glowing seam match links
  slots.forEach(([k,r],s)=>{
   const img=images[k/9|0],d=img.width/3,[px,py]=pos(s),size=.90*z
   const isCenter=s%9===4
   g.save();g.globalAlpha=isCenter?1:.76
   g.translate(px,py);g.rotate((r===3?-1:r)*pi/2)
   g.drawImage(img,(k%3)*d,((k/3|0)%3)*d,d,d,-size/2,-size/2,size,size)
   g.restore()
   if(isCenter){
    // Highlight 6 center anchors with golden frame + recovered rotation degree
    const deg=r*90
    g.save()
    g.strokeStyle='#ffcf48';g.lineWidth=Math.max(2.2,z*.06)
    g.strokeRect(px-size/2-1,py-size/2-1,size+2,size+2)
    g.fillStyle='rgba(12, 29, 41, 0.88)'
    const bw2=z*.68,bh2=z*.34
    g.fillRect(px-bw2/2,py-bh2/2,bw2,bh2)
    g.fillStyle='#ffdc6b';g.font='700 '+Math.max(10,Math.round(z*.22))+'px monospace'
    g.textAlign='center';g.textBaseline='middle'
    g.fillText(deg+'°',px,py)
    g.restore()
   }
  })

  // Draw glowing curved compatibility arcs linking each center to its 4 matched edges + select corners
  const links=[]
  for(let f=0;f<6;f++){
   const cSlot=where[f*9+4]
   for(const off of [1,3,5,7])links.push([cSlot,where[f*9+off],true])
   for(const off of [0,8])links.push([where[f*9+1],where[f*9+off],false])
  }
  const showN=Math.floor(ease(Math.min(1,p*1.15))*links.length)
  for(let i=0;i<showN;i++){
   const [sa,sb,isEdge]=links[i]
   const [ax,ay]=pos(sa),[bx2,by2]=pos(sb)
   const mx=(ax+bx2)/2,my=(ay+by2)/2-Math.min(z*1.1,Math.hypot(bx2-ax,by2-ay)*.18)
   g.save()
   g.strokeStyle=isEdge?'rgba(255, 208, 86, 0.72)':'rgba(104, 224, 214, 0.56)'
   g.lineWidth=isEdge?Math.max(1.5,z*.034):Math.max(1.1,z*.022)
   g.beginPath();g.moveTo(ax,ay);g.quadraticCurveTo(mx,my,bx2,by2);g.stroke()
   g.fillStyle=isEdge?'#ffe07d':'#8cf0e4'
   g.beginPath();g.arc(bx2,by2,Math.max(2.2,z*.055),0,pi*2);g.fill()
   g.restore()
  }

  g.fillStyle=p>.75?'#8cf0a8':'#ffdc6b'
  g.font='600 '+fsSub+'px "Noto Sans CJK SC", monospace';g.textAlign='left';g.textBaseline='middle'
  g.fillText(p>.75?'✓ 4⁶ 中心枚举 + 匈牙利接缝匹配完成 · 三阶魔方刚体群约束 54 / 54 校验通过':'正在构建 216 边兼容图 · 匹配 6 中心 / 12 棱块 / 8 角块…',bx+padX,by+bh-footH*.5)
 }else{
  // Step 2: Smooth reassembly into the 6 reconstructed target faces
  const u=ease(Math.min(1,p))
  net(g,images,slots,u,inner,true)
  g.fillStyle=u>.95?'#8cf0a8':'#ffdc6b'
  g.font='600 '+fsSub+'px "Noto Sans CJK SC", monospace';g.textAlign='left';g.textBaseline='middle'
  g.fillText(u>.95?'✓ 六面目标已无原图重建完成（位置与中心朝向 54 / 54）· 点击「下一步」驱动三维魔方复原':'正在将 54 块碎片归位旋转至六面目标状态… '+Math.round(u*100)+'%',bx+padX,by+bh-footH*.5)
 }

 // Bottom-right move count preview
 if(meta.movesCount!=null){
  g.fillStyle='#b8d6df';g.font='500 '+fsSub+'px monospace';g.textAlign='right';g.textBaseline='middle'
  g.fillText((meta.method||'接缝盲拼')+' · 求解步数 '+meta.movesCount+' 步',bx+bw-padX,by+bh-footH*.5)
 }
 g.restore()
}

export const approach=(p)=>{const v=vec(-.07+.13*p,-1.85+2.22*p,.294);return {kind:'arch',eye:v,look:v.clone().add(vec(.057,1,.075-.07*p)),fov:59}}
