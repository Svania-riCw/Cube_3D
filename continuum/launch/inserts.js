import {pic,photos,sets,getArtDepthInfo,clamp,mix} from '../core.js'
import {net} from '../sequence.js'
import {drawResults} from '../vlm_results.js'
export async function inserts(U){
 const {g,box,rule,text,en,enter,alpha,white,black,muted,ash,accent,headline,edge,shadow,ramp,wash,reveal,latin,cn,W,H,test,get,trace}=U
 const [cams,shots,patches]=await Promise.all([['cam',144],['shot',6],['patch',6]].map(([name,n])=>Promise.all(Array.from({length:n},(_,i)=>pic(name+i)))))
 const poses=get('yolo'),pair=get('pair')
 const hues=['#fffefa','#ff4655','#09bd86','#ffd139','#ff7d27','#2a70f9']
 function photo(im,x,y,w,h=w,r=20,z=1){
  g.save();g.beginPath();g.roundRect(x,y,w,h,r);g.clip()
  g.drawImage(im,x-w*(z-1)/2,y-h*(z-1)/2,w*z,h*z)
  g.restore()
 }
 function dot(x,y,r,col){g.fillStyle=col;g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill()}
 function yolo(t){
  wash(true)
  const a=ramp(t,2.4,3.19),b=ramp(t,4.14,5.15)
  edge('01   /   YOLO-POSE',t,true)
  reveal('YOLO',100,409,162,enter(t,.03),black,700,'left',latin,-10)
  reveal('One face at a time',109,526,74,enter(t,.16),black,600)
  const i=t<2.75?0:t<4.7?1:2
  const line=['Locate four corners.','Rectify the face. Read nine colors.','Repeat for all six faces.'][i]
  reveal(line,114,642,42,enter(t,[.38,2.75,4.7][i],.52),ash,400,'left',cn,0)
  for(let j=0;j<3;j++)box(116+j*112,744,99,5,j<=i?black:'#c6c7c8',2)
  const w=mix(843,678,a),x=1323-w/2,y=532-w/2
  alpha(1-a,()=>{
   shadow(x+w/2,y+w-5,w*.62,62,.35)
   const z=1.19+.023*t
   photo(shots[2],x,y,w,w,26,z)
   const q=poses[2].q.map(([u,v])=>[x+w*(.5+(u-.5)*z),y+w*(.5+(v-.5)*z)])
   q.forEach(([x,y],k)=>{
    const [u,v]=q[(k+1)%4],s=enter(t,.32+k*.23,.63)
    if(!s)return
    rule(x,y,mix(x,u,s),mix(y,v,s),'#ffffff',4)
    dot(x,y,18*s,'#171a17');dot(x,y,12*s,white)
   })
  })
  alpha(a,()=>{
   const size=mix(678,306,b)
   patches.forEach((im,j)=>{
    const u=j===2?1:enter(t,4.88+j*.049,.77)
    const tx=1322+(j%3-1)*325,ty=538+((j/3|0)-.5)*328
    const sx=(j===2?mix(1323,tx,b):tx)-size/2,sy=(j===2?mix(532,ty,b):ty+72*(1-u))-size/2
    alpha(u,()=>{
     shadow(sx+size/2,sy+size,size*.62,37,.25)
     photo(im,sx,sy,size,size,15)
     if(j===2)alpha(1-b,()=>{for(let k=0;k<9;k++){
      const v=enter(t,3.03+k*.068,.32),x=sx+size*(.5+k%3)/3,y=sy+size*(.5+(k/3|0))/3
      dot(x,y,15*v,black);dot(x,y,10*v,white)
     }})
    })
   })
  })
 }
 function vlm(t){
  wash(false,1300,502)
  edge('02   /   VLM                                      TAKE  03',t)
  reveal('Qwen3-VL',105,274,116,enter(t,.05),white,700,'left',latin,-7)
  reveal('Memory across frames',112,365,53,enter(t,.14),white,500)
  const clock=Math.min(trace.events.at(-1).sec,t),event=trace.events.findLast(e=>e.sec<=clock)
  const img=cams[Math.min(142,Math.round(24*clock))]
  photo(img,1004,153,766,766,25)
  en(t<.6?'EMPTY MEMORY':'CAMERA REPLAY',1005,990,23,'#b0b1b4',600,'left',3)
  en(clock.toFixed(2)+' s',1770,990,30,white,500,'right')
  const offsets=[[1,0],[2,1],[1,1],[1,2],[0,1],[3,1]]
  let known=0
  for(let i=0;i<54;i++){
   const [u,v]=offsets[i/9|0],c='URFDLB'.indexOf(event.board[i]),x=114+173*u+i%3*54,y=421+173*v+((i/3|0)%3)*54
   if(c>=0)known++
   box(x,y,49,49,c<0?'#37393e':hues[c],8)
  }
  en(known+' / 54',112,1006,53,event.done?accent:white,600)
  text(event.done?'Reference verified':'Stickers recorded',326,1004,32,event.done?accent:'#b3b4b7',500)
 }
 const picks=t=>drawResults(g.canvas,t)
 const corrected=test.tiles.map((tile,i)=>{
  const out=document.createElement('canvas'),s=tile.width,f=i/9|0
  out.width=out.height=s
  const ctx=out.getContext('2d'),{gain,bias}=test.robust.exposure
  ctx.drawImage(tile,0,0)
  const pixels=ctx.getImageData(6,6,s-12,s-12)
  for(let n=0;n<pixels.data.length;n+=4)for(let c=0;c<3;c++){
   pixels.data[n+c]=gain[c][f]*pixels.data[n+c]+bias[c][f]
  }
  ctx.putImageData(pixels,6,6)
  return out
 })
 function seams(t){
  wash(false)
  const u=ramp(t,1.82,4.44)
  edge('IMAGE MATCHING',t)
  headline('What if the','light changes?',t,false,107,371,84)
  alpha(enter(t,.34),()=>{
   text('Correct position and orientation',111,585,34,'#c1c3c7',400)
   for(const [i,label,value] of [[0,'RGB distance',test.rgb.count],[1,'Joint seam matching',test.robust.count]]){
    const y=727+i*119
    rule(112,y-79,676,y-79,'#44454a')
    text(label,111,y,34,white,500)
    en((i&&u<1?'…':value)+' / 54',674,y,49,i?accent:white,600,'right')
   }
  })
  const pos=i=>[1294+((i/9|0)%3-1)*355+(i%3-1)*113,539+((i/27|0)-.5)*365+((i/3|0)%3-1)*113]
  test.tiles.forEach((im,i)=>{
   const [k,r]=test.robust.slots[i],[x,y]=pos(i),[a,b]=pos(k),q=ramp(u,(i%9)*.022,.81+(i%9)*.022)
   g.save();g.translate(mix(x,a,q),mix(y,b,q)-63*Math.sin(Math.PI*q))
   g.rotate(-(r===3?-1:r)*q*Math.PI/2)
   g.drawImage(im,-56,-56,112,112)
   alpha(ramp(t,2.67,4.42),()=>g.drawImage(corrected[i],-56,-56,112,112))
   if(!test.robust.correct[i])alpha(ramp(t,4.37,4.82),()=>{g.strokeStyle='#ff9066';g.lineWidth=5;g.strokeRect(-54,-54,108,108)})
   g.restore()
  })
 }
 const depths=[sets.bridge[2],...['tiny_unet','distill'].map(k=>getArtDepthInfo('bridge',k,2).altCanvas)]
 function depth(t){
  wash(true)
  edge('MONOCULAR DEPTH',t,true)
  reveal('Depth from a single image',105,257,81,enter(t),black)
  for(let i=0;i<3;i++){
   const x=111+579*i,u=enter(t,.1+i*.37,1.07),y=339+77*(1-u)
   alpha(u,()=>{
    shadow(x+270,y+536,333,45,.24)
    photo(depths[0],x,y,540,540)
    if(i){
     const c=ramp(t,.54*i+.28,1.35+.6*i)
     g.save();g.beginPath();g.rect(x,y,540,540*c);g.clip()
     photo(depths[i],x,y,540,540);g.restore()
     if(c>0&&c<1)rule(x,y+540*c,x+540,y+540*c,white,4)
    }
    text(['Aerial photograph','From scratch, v2   /   80 × 80','Distilled, v3   /   192 × 192'][i],x+270,973,34,ash,500,'center')
   })
  }
 }
 function match(t){
  wash(false)
  edge('SIFT   /   RANSAC',t)
  reveal('Two views. The same point.',105,254,78,enter(t),white)
  const panels=pair.views.map((id,i)=>{
   const im=photos[id],w=818,h=w*im.height/im.width,x=109+882*i,y=577-h/2+23*(1-enter(t))
   photo(im,x,y,w,h)
   return [x,y,w,h]
  })
  pair.points.forEach((v,i)=>{
   const p=ramp(t,.64+i*.105,1.77+i*.105)
   if(!p)return
   const [[x,y],[a,b]]=panels.map(([x,y,w,h],j)=>[x+w*v[j*2],y+h*v[j*2+1]])
   const u=mix(x,a,p),l=mix(y,b,p),col=i%3?'#ffdea6':accent
   rule(x,y,u,l,'#10131677',4);rule(x,y,u,l,col,2)
   for(const [cx,cy] of [[x,y],[u,l]]){dot(cx,cy,8,black);dot(cx,cy,5.5,col)}
  })
  alpha(enter(t,.3),()=>text(pair.matches+' matches     /     '+pair.inliers+' inliers     /     Showing '+pair.points.length+' pairs',960,962,36,'#dddedf',400,'center'))
 }
 const field=test.fields[2],normals=document.createElement('canvas'),N=field.size
 normals.width=normals.height=N
 const nc=normals.getContext('2d'),im=nc.createImageData(N,N)
 for(let i=0;i<field.occ.length;i++)if(field.occ[i])im.data.set([(1+field.nx[i])*127.5,(1+field.ny[i])*127.5,(1+field.nz[i])*127.5,255],i*4)
 nc.putImageData(im,0,0)
 const edgeIndex=(2*9+4)*4+1
 const curves=[0,4].map(ch=>{
  const rows=[0,1].map(j=>Array.from({length:64},(_,i)=>test.profiles[edgeIndex+6*j][6*(j?63-i:i)+ch]))
  const lo=Math.min(...rows.flat()),size=Math.max(...rows.flat())-lo
  return rows.map(r=>r.map(v=>(v-lo)/Math.max(.001,size)))
 })
 function profile(t){
  wash(true)
  edge('GEOMETRY   /   64 SAMPLES',t,true)
  reveal('Compare both sides of a seam',105,252,78,enter(t),black)
  const x=112,y=322,w=665,p=ramp(t,.37,4.64)
  photo(test.plates[2],x,y,w)
  alpha(ramp(t,1.23,2.1),()=>photo(normals,x,y,w))
  for(let i=1;i<=2;i++){
   rule(x+i*w/3,y,x+i*w/3,y+w,white,5)
   rule(x,y+i*w/3,x+w,y+i*w/3,white,5)
  }
  const colors=['#006f6d','#df5628']
  colors.forEach((col,i)=>{
   const xx=x+w*2/3+(2*i-1)*7
   rule(xx,y+w/3,xx,y+2*w/3,col,8)
   dot(xx,y+(1+p)*w/3,9,white)
   const a=1405+i*203
   rule(a,230,a+52,230,col,6)
   text(i?'Right':'Left',a+71,241,33,black)
  })
  curves.forEach((rows,k)=>{
   const cy=425+330*k
   text(k?'Vertical component of the surface normal':'Relative height',891,cy-31,36,ash,500)
   for(let i=0;i<5;i++)rule(893,cy+i*53,1796,cy+i*53,'#d5d5d8',1.7)
   rows.forEach((row,j)=>{
    g.beginPath()
    let x,y
    for(let i=0;i<=Math.round(p*63);i++){
     x=894+i*902/63;y=cy+204-row[i]*198
     g.lineTo(x,y)
    }
    g.strokeStyle=colors[j];g.lineWidth=j?4:7;g.stroke();dot(x,y,7,colors[j])
   })
  })
 }
 function fit(t){
  wash(false)
  edge('GEOMETRY   /   SOLVE',t)
  headline('Six faces.','Shape alone.',t,false,106,433,88)
  const p=ramp(t,.15,2.74)
  net(g,test.plates,test.geo.slots,p,[734,148,1087,775],true)
  alpha(enter(t,2.08),()=>{
   en(test.geo.count+' / 54',108,747,102,accent,600)
   text('Position and orientation verified',113,826,35,white,400)
  })
 }
 return {yolo,vlm,picks,seams,depth,match,profile,fit}
}
