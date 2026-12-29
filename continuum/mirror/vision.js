import {photos,sets,pi,mix,getArtDepthInfo,setArtDepthEngine} from '../core.js'
import pair from './correspondences.json'

export function vision({g,ramp,text,line,caption,tag,alpha,gold,sea,ivory,mono,test}){
 const previous=getArtDepthInfo('bridge','tiny_unet',2).altCanvas
 const learned=getArtDepthInfo('bridge','distill',2).altCanvas
 setArtDepthEngine('bridge','distill')
 // Two rows of three faces. Positions and turns for reassembly come from the
 // estimated assignment, not from the input sequence.
 const pos=i=>[676+((i/9|0)%3-1)*349+(i%3-1)*107,529+((i/27|0)-.5)*359+((i/3|0)%3-1)*107]
 function seams(t){
  const u=ramp(t,28.4,30.8),scan=ramp(t,26.18,27.62)
  const red='#ff927a'
  test.tiles.forEach((im,i)=>{
   const [k,r]=test.robust.slots[i]
   const [x,y]=pos(i),[a,b]=pos(k)
   const p=ramp(u,(i%9)*.018,.855+(i%9)*.018)
   g.save()
   g.translate(mix(x,a,p),mix(y,b,p)-42*Math.sin(pi*p))
   g.rotate(-(r===3?-1:r)*p*pi/2)
   g.drawImage(im,-52,-52,104,104)
   if(i<54*scan){
    g.lineWidth=2
    g.strokeStyle=p>.94?sea:p>.02?gold:test.rgb.correct[i]?sea:red
    g.strokeRect(-51,-51,102,102)
   }
   g.restore()
  })
  tag(3,'图案盲拼','216 DIRECTED EDGES')
  text('黑缝与跨面光照偏移',1316,300,40,ivory,600,undefined,'left')
  text('本局正确块数   /   位置与朝向',1316,354,27,gold,500,undefined,'left')
  line([[1316,400],[1765,400]],'#ffe6b050')
  for(const [i,label,value,col] of [[0,'RGB 距离',test.rgb.count,red],[1,'曝光校正 + LI-MGC',test.robust.count,sea]]){
   const y=485+i*176
   text(label,1316,y,31,ivory,500,undefined,'left')
   text((i?u:scan)===1?value+' / 54':'···',1316,y+86,63,col,600,mono,'left')
  }
  caption(t<28.65?'黑缝和光照变化会干扰颜色匹配。':'校正曝光，再沿接缝匹配图案。')
 }
 function depth(t){
  tag(4,'单目深度估计','RELATIVE DEPTH')
  const labels=['输入照片','自训 v2  ·  80 × 80','蒸馏 v3  ·  192 × 192']
  ;[sets.bridge[2],previous,learned].forEach((img,i)=>{
   const x=403+i*557
   alpha(ramp(t,32+i*.28,32.5+i*.28),()=>{
    g.drawImage(img,x-243,228,486,486)
    text(labels[i],x,790,36,i===2?sea:ivory)
   })
  })
  caption('同一张照片，比较两代 TinyDepthNet 估计的相对深度。')
 }
 function matches(t){
  const q=ramp(t,40.32,43.65)
  tag(5,'跨视角特征匹配','SIFT   /   RANSAC')
  const panels=pair.views.map((id,i)=>{
   const img=photos[id],w=790,h=w*img.height/img.width,x=110+910*i,y=512-h/2
   g.drawImage(img,x,y,w,h)
   return [x,y,w,h]
  })
  pair.points.forEach((v,i)=>{
   const p=ramp(q,i*.036,.48+i*.036)
   if(!p)return
   const [[x,y],[a,b]]=panels.map(([x,y,w,h],j)=>[x+w*v[2*j],y+h*v[2*j+1]])
   const col=i%2?gold:sea
   g.save();g.shadowColor='#03172a';g.shadowBlur=4
   line([[x,y],[mix(x,a,p),mix(y,b,p)]],col+'b5',1.9)
   for(const [cx,cy] of [[x,y],[mix(x,a,p),mix(y,b,p)]]){
    g.beginPath();g.arc(cx,cy,6,0,2*pi);g.strokeStyle=col;g.lineWidth=3;g.stroke()
   }
   g.restore()
  })
  text('候选匹配  '+pair.matches+'     /     几何内点  '+pair.inliers+'     /     图示  '+pair.points.length+' 对',960,861,32,sea)
  caption('在两个视角中，匹配同一处桥面特征。')
 }
 return {seams,depth,matches}
}
