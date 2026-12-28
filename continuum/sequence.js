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

// 4-step interactive CV blind-solve visualizer supporting:
// - Standard & physically degraded 54 tiles (real black bezel + cross-face lighting shifts)
// - Baseline L2 failure visualization (red mismatch frames + exact accuracy counter)
// - Pure 3D Geometry blind-solving (Elevation + Slope + SO(2)-invariant TBN Normal maps)
export function drawBlindStep(g,images,slots,step,p,box,meta={}){
 const [bx,by,bw,bh]=box
 g.save()
 g.fillStyle='rgba(10, 26, 38, 0.92)'
 g.strokeStyle=meta.failed?'rgba(255, 108, 96, 0.85)':'rgba(245, 191, 106, 0.75)'
 g.lineWidth=Math.max(2,bw/480)
 g.fillRect(bx,by,bw,bh)
 g.strokeRect(bx,by,bw,bh)

 const padX=bw*.032,headH=Math.max(54,bh*.135),footH=Math.max(32,bh*.078)
 const inner=[bx+padX,by+headH,bw-padX*2,bh-headH-footH]
 const [x,y,w,h]=inner
 const z=Math.min(w/9.9,h/6.95)
 const pos=j=>[x+w/2+((j/9|0)%3*3.38+(j%3)-4.38)*z,y+h/2+((j/27|0)*3.48+(j/3|0)%3-2.74)*z]

 const isGeo=!!meta.isGeo3D
 const degTag=[meta.bezel?'6px 黑缝':'',meta.lighting?'跨面光照偏移':'',meta.clay?'纯白模(无纹理)':''].filter(Boolean).join(' + ')
 const titles=isGeo?[
  ['STEP 01 / 04 · 三维几何观测（无纹理白模）','不依赖任何颜色纹理：对 54 块三维切片提取 216 条切缝高程 z(s)、坡度 ∂z 与 SO(2) TBN 表面法向'],
  ['STEP 02 / 04 · 3D 几何接缝匹配与群论校验','沿切缝匹配高程连续性 + 法向反平行连续性 → 4⁶ 中心枚举 → 26 刚体匈牙利分配 + 超魔方 ECC'],
  ['STEP 03 / 04 · 纯几何重建六座三维建筑','仅靠 3D 切缝几何信息将 54 块三维建筑切片拼回目标拓扑（'+((meta.exactCount??54)+' / 54')+'）']
 ]:[
  ['STEP 01 / 04 · 观测 54 张乱图'+(degTag?'（'+degTag+'）':''),'算法仅收到打乱后的 54 块贴片（无原图 · 无历史），逐块采样 216 条有向边界'],
  ['STEP 02 / 04 · 216 边接缝匹配'+(meta.method?' · '+meta.method:''),'枚举 6 中心 4⁶ 朝向 → 12 棱块 / 8 角块匈牙利匹配'+(meta.failed?'（无群论纠错）':' → 超魔方 4 条群不变量 ECC 校验')],
  ['STEP 03 / 04 · 无原图拼回六面目标',meta.failed?'基线算法在退化条件下出现错配（红框为错误位置/朝向，仅 '+(meta.exactCount??0)+' / 54 正确）':'按匹配位姿将 54 块碎片平移并旋转归位，完整重建 6 面目标（'+(meta.exactCount??54)+' / 54）']
 ]
 const [tMain,tSub]=titles[step]||['','']

 const fsTitle=Math.max(13,Math.round(bw*.0185))
 const fsSub=Math.max(11,Math.round(bw*.013))
 g.fillStyle=meta.failed&&step>=1?'#ff9085':'#ffdc6b'
 g.font='700 '+fsTitle+'px ui-monospace, SFMono-Regular, Consolas, "Noto Sans CJK SC", sans-serif'
 g.textAlign='left';g.textBaseline='top'
 g.fillText(tMain,bx+padX,by+bh*.022)
 g.fillStyle='#d2e5ec'
 g.font='500 '+fsSub+'px "Noto Sans CJK SC", system-ui, sans-serif'
 g.fillText(tSub,bx+padX,by+bh*.022+fsTitle*1.45)

 // Face labels above each 3x3 block
 const faceNames=meta.faceNames||faces.split('').map(f=>f+' 面')
 g.font='600 '+Math.max(11,Math.round(z*.22))+'px "Noto Sans CJK SC", monospace'
 g.textAlign='center';g.textBaseline='bottom'
 for(let f=0;f<6;f++){
  const [cx,cy]=pos(f*9+1)
  g.fillStyle=step===2&&p>.85?(meta.failed?'#ff9c92':'#ffdc6b'):'rgba(175, 214, 224, 0.86)'
  g.fillText(step===2?faceNames[f]:('观测面 '+(f+1)+' ('+faces[f]+')'),cx,cy-z*.62)
 }

 // Helper to draw a scrambled tile s either from degraded per-tile canvas or clean source face images
 const scrambledTiles=meta.scrambledTiles
 const gt=meta.gtSlots // [[gtK, gtR], ...] per scrambled slot s
 function drawTileAt(s,k,r,cx,cy,rotAngle,size,alpha=1){
  g.save()
  g.globalAlpha=alpha
  g.translate(cx,cy)
  if(scrambledTiles){
   // scrambledTiles[s] is ALREADY rotated into observed orientation; to reach target orientation rotate by -r*90°
   g.rotate(rotAngle)
   g.drawImage(scrambledTiles[s],-size/2,-size/2,size,size)
  }else{
   const img=images[k/9|0],d=img.width/3
   g.rotate(rotAngle)
   g.drawImage(img,(k%3)*d,((k/3|0)%3)*d,d,d,-size/2,-size/2,size,size)
  }
  g.restore()
 }

 // Inverse map: target index k -> scrambled slot s
 const where=new Int32Array(54).fill(-1)
 slots.forEach(([k],s)=>{if(k>=0&&k<54)where[k]=s})

 if(step===0){
  const scanCount=Math.floor(ease(Math.min(1,p*1.15))*54)
  for(let s=0;s<54;s++){
   const [k,r]=gt?gt[s]:slots[s]
   const [px,py]=pos(s),size=.90*z
   const ang=scrambledTiles?0:(r===3?-1:r)*pi/2
   drawTileAt(s,k,r,px,py,ang,size,1)
   if(s<=scanCount){
    const fresh=s>=scanCount-5
    g.save()
    g.strokeStyle=fresh?'#ffdc6b':isGeo?'rgba(116, 236, 198, 0.72)':'rgba(104, 224, 214, 0.65)'
    g.lineWidth=fresh?Math.max(2,z*.05):Math.max(1,z*.025)
    g.strokeRect(px-size/2,py-size/2,size,size)
    const tick=size*.14
    g.fillStyle=fresh?'#ffdc6b':'rgba(104, 224, 214, 0.8)'
    g.fillRect(px-tick/2,py-size/2-1,tick,2.2);g.fillRect(px-tick/2,py+size/2-1,tick,2.2)
    g.fillRect(px-size/2-1,py-tick/2,2.2,tick);g.fillRect(px+size/2-1,py-tick/2,2.2,tick)
    g.restore()
   }
  }
  const sampled=Math.min(216,(scanCount+1)*4)
  g.fillStyle='#88dfd5';g.font='600 '+fsSub+'px monospace';g.textAlign='left';g.textBaseline='middle'
  g.fillText((isGeo?'已采样 3D 切缝剖面：':'已采样有向边界：')+sampled+' / 216 条'+(degTag?'   ·   退化：'+degTag:''),bx+padX,by+bh-footH*.5)
 }else if(step===1){
  for(let s=0;s<54;s++){
   const [k,r]=gt?gt[s]:slots[s]
   const [pk,pr]=slots[s]
   const [px,py]=pos(s),size=.90*z
   const isCenter=s%9===4
   const ang=scrambledTiles?0:(r===3?-1:r)*pi/2
   drawTileAt(s,k,r,px,py,ang,size,isCenter?1:.76)
   if(isCenter){
    const wrong=gt&&(pk!==gt[s][0]||pr!==gt[s][1])
    g.save()
    g.strokeStyle=wrong?'#ff5e57':'#ffcf48';g.lineWidth=Math.max(2.2,z*.06)
    g.strokeRect(px-size/2-1,py-size/2-1,size+2,size+2)
    g.fillStyle='rgba(12, 29, 41, 0.90)'
    const bw2=z*.72,bh2=z*.36
    g.fillRect(px-bw2/2,py-bh2/2,bw2,bh2)
    g.fillStyle=wrong?'#ff7b72':'#ffdc6b';g.font='700 '+Math.max(10,Math.round(z*.22))+'px monospace'
    g.textAlign='center';g.textBaseline='middle'
    g.fillText((pr*90)+'°',px,py)
    g.restore()
   }
  }

  const links=[]
  for(let f=0;f<6;f++){
   const cSlot=where[f*9+4]
   if(cSlot<0)continue
   for(const off of [1,3,5,7])if(where[f*9+off]>=0)links.push([cSlot,where[f*9+off],true])
   for(const off of [0,8])if(where[f*9+1]>=0&&where[f*9+off]>=0)links.push([where[f*9+1],where[f*9+off],false])
  }
  const showN=Math.floor(ease(Math.min(1,p*1.15))*links.length)
  for(let i=0;i<showN;i++){
   const [sa,sb,isEdge]=links[i]
   const [ax,ay]=pos(sa),[bx2,by2]=pos(sb)
   const mx=(ax+bx2)/2,my=(ay+by2)/2-Math.min(z*1.1,Math.hypot(bx2-ax,by2-ay)*.18)
   g.save()
   g.strokeStyle=meta.failed?'rgba(255, 118, 102, 0.65)':isEdge?'rgba(255, 208, 86, 0.72)':'rgba(104, 224, 214, 0.56)'
   g.lineWidth=isEdge?Math.max(1.5,z*.034):Math.max(1.1,z*.022)
   g.beginPath();g.moveTo(ax,ay);g.quadraticCurveTo(mx,my,bx2,by2);g.stroke()
   g.fillStyle=meta.failed?'#ff877a':isEdge?'#ffe07d':'#8cf0e4'
   g.beginPath();g.arc(bx2,by2,Math.max(2.2,z*.055),0,pi*2);g.fill()
   g.restore()
  }

  g.fillStyle=p>.72?(meta.failed?'#ff877a':'#8cf0a8'):'#ffdc6b'
  g.font='600 '+fsSub+'px "Noto Sans CJK SC", monospace';g.textAlign='left';g.textBaseline='middle'
  const msg2=p>.72?(meta.failed?'✗ 基线匹配错误：仅 '+(meta.exactCount??0)+' / 54 块正确 · '+(meta.valid?'拼图错位':'违反三阶魔方刚体群约束'):'✓ 4⁶ 中心枚举 + 匈牙利匹配完成 · 超魔方群论 ECC 校验通过 ('+(meta.exactCount??54)+' / 54)'):'正在求解 216 边兼容代价矩阵 · 匹配 6 中心 / 12 棱块 / 8 角块…'
  g.fillText(msg2,bx+padX,by+bh-footH*.5)
 }else{
  const u=ease(Math.min(1,p))
  for(let s=0;s<54;s++){
   const [k,r]=slots[s]
   const [gtK,gtR]=gt?gt[s]:[k,r]
   const [a,b]=pos(s),[c,e]=pos(k)
   const q=ramp(u,(k%9)*.016,.82+(k%9)*.02),j=Math.sin(q*pi)
   const size=(.915+.074*q-.19*j)*z
   const cx=mix(a,c,q),cy=mix(b,e,q)-j*z*(.2+(k%7)*.06)
   // In scrambledTiles mode, tile starts at angle 0 (observed) and rotates by -(r)*90° to target
   const rotToTarget=(r===3?1:-r)*pi/2
   const ang=scrambledTiles?(rotToTarget*q):((r===3?-1:r)*(1-q)*pi/2)
   drawTileAt(s,gtK,gtR,cx,cy,ang,size,1)
   const isWrong=gt&&(k!==gtK||r!==gtR)
   if(isWrong&&q>.75){
    g.save()
    g.strokeStyle='rgba(255, 72, 66, '+Math.min(1,(q-.75)*4)+')'
    g.lineWidth=Math.max(2,z*.055)
    g.strokeRect(cx-size/2,cy-size/2,size,size)
    g.restore()
   }else if(!isWrong&&q>.87&&u<1){
    g.save()
    g.strokeStyle='rgba(255,214,98,'+Math.sin((q-.87)/.13*pi)+')'
    g.lineWidth=Math.max(1,z*.034);g.strokeRect(cx-size/2,cy-size/2,size,size)
    g.restore()
   }
  }
  g.fillStyle=u>.95?(meta.failed?'#ff877a':'#8cf0a8'):'#ffdc6b'
  g.font='600 '+fsSub+'px "Noto Sans CJK SC", monospace';g.textAlign='left';g.textBaseline='middle'
  const msg3=u>.95?(meta.failed?'✗ 基线重建失败（'+(meta.exactCount??0)+' / 54 正确 · 红框为错配块）· 切换自研算法对比！':'✓ 六面目标重建完成（'+(meta.exactCount??54)+' / 54 全部正确）· 点击「下一步」复原三维魔方'):'正在按匹配位姿归位 54 块碎片… '+Math.round(u*100)+'%'
  g.fillText(msg3,bx+padX,by+bh-footH*.5)
 }

 if(meta.movesCount!=null||meta.failed){
  g.fillStyle=meta.failed?'#ff9c92':'#b8d6df'
  g.font='600 '+fsSub+'px monospace';g.textAlign='right';g.textBaseline='middle'
  const rightTxt=meta.failed?('正确率 '+(meta.exactCount??0)+'/54 · '+(meta.valid?'状态错位':'群约束失败')):((meta.method||'接缝盲拼')+' · 求解 '+meta.movesCount+' 步')
  g.fillText(rightTxt,bx+bw-padX,by+bh-footH*.5)
 }
 g.restore()
}

export const approach=(p)=>{const v=vec(-.07+.13*p,-1.85+2.22*p,.294);return {kind:'arch',eye:v,look:v.clone().add(vec(.057,1,.075-.07*p)),fov:59}}
