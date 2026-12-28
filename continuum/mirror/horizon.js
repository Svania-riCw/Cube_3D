// Film-only scenery in 1920 × 1080 space. Keep the skyline and water in
// separate layers so the reflected light moves independently of the peaks.
export function landscape(sheet) {
 const W=1920,H=1080,shore=752,pad=80,wide=W+2*pad
 let seed=1979
 const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)
 const samples=Float32Array.from({length:8192},()=>random()-.5)
 function noise(x){
  const i=Math.floor(x),u=x-i
  return samples[i&8191]+(samples[(i+1)&8191]-samples[i&8191])*u*u*(3-2*u)
 }
 function gradient(ctx,h,colors){
  const grad=ctx.createLinearGradient(0,0,0,h)
  for(const [p,c] of colors)grad.addColorStop(p,c)
  ctx.fillStyle=grad
 }
 function glow(ctx,x,y,w,h,color){
  ctx.save();ctx.translate(x,y);ctx.scale(w,h)
  const a=ctx.createRadialGradient(0,0,0,0,0,1)
  a.addColorStop(0,color);a.addColorStop(1,color.slice(0,7)+'00')
  ctx.fillStyle=a;ctx.fillRect(-1,-1,2,2);ctx.restore()
 }
 const sky=sheet(wide,shore),s=sky.getContext('2d')
 gradient(s,shore,[[0,'#071324'],[.34,'#233e55'],[.62,'#687f89'],[.82,'#d2aa86'],[1,'#ffe7ad']])
 s.fillRect(0,0,wide,shore)
 glow(s,1480,630,990,505,'#ffb361ac')
 glow(s,1462,620,302,272,'#ffe492af')
 // Fine stratus banks, rendered once at full resolution.
 for(let j=0;j<1800;j++){
  const y=160+random()*508,x=random()*wide
  if(noise(x/310+y/90)+noise(y/21)*.6<.1)continue
  glow(s,x,y,30+random()*410,1+random()*10,y<470?'#ffc78c0c':'#ffdda620')
 }
 for(let i=0;i<590;i++){
  s.fillStyle='rgba(255,238,203,'+(.1+random()*.61)+')'
  const r=.4+random()*1.7
  s.fillRect(random()*wide,random()**1.4*318,r,r)
 }
 s.fillStyle='#fff4ca';s.beginPath();s.arc(1462,613,44,0,2*Math.PI);s.fill()
 const ridges=['#b58f77','#856f69','#565a61','#304554','#162d3d','#081827'].map((color,k)=>{
  const layer=sheet(wide,shore),ctx=layer.getContext('2d')
  ctx.beginPath();ctx.moveTo(0,shore)
  for(let x=0;x<=wide;x++){
   let rough=0
   for(let n=0;n<10;n++)rough+=noise(270*k+73*n+x/(234*.54**n))*.57**n
   const edge=Math.abs((x-1200)/1180)
   const y=633+28*k-(224-10*k)*edge**1.6-(131+55*edge)*rough-mathPeak(x,k)
   ctx.lineTo(x,Math.min(shore+1,y))
  }
  ctx.lineTo(wide,shore);ctx.closePath();ctx.clip()
  gradient(ctx,shore,[[0,color],[.74,color],[1,['#ffdb97','#f1bf92','#c79875','#94766b','#49606a','#0a2335'][k]]])
  ctx.fillRect(0,0,wide,shore)
  glow(ctx,1460,655,810,204,'#ffbd7660')
  for(let m=0;m<95;m++)glow(ctx,random()*wide,550+random()*205,120+random()*400,3+random()*22,'#ffdfbc0d')
  return layer
 })
 function mathPeak(x,k){
  const peak=(center,width)=>Math.exp(-(((x-center)/width)**2))
  return peak(385+k*20,130+k*16)*(108-19*k)+peak(1775+k*46,162)*(142-10*k)
 }
 const water=sheet(W,H-shore),a=water.getContext('2d')
 gradient(a,H-shore,[[0,'#12283a55'],[.32,'#0b2135b0'],[1,'#050f1efa']])
 a.fillRect(0,0,W,H-shore)
 for(let i=0;i<6400;i++){
  const y=random()**2*(H-shore)
  a.fillStyle=i%3?'#afcdd616':'#03152438'
  a.fillRect(random()*W,y,1+random()*(8+y*.22),.5+random()*.85)
 }
 const shade=sheet(W,H),v=shade.getContext('2d')
 const fall=v.createRadialGradient(969,516,275,960,540,1140)
 fall.addColorStop(0,'#03091200');fall.addColorStop(.7,'#0309122a');fall.addColorStop(1,'#010810a8')
 v.fillStyle=fall;v.fillRect(0,0,W,H)
 const shimmer=Array.from({length:440},()=>[random()-.5,random()**2,random()*7,random()])
 const plate=sheet(W,shore),p=plate.getContext('2d')
 return function horizon(g,t,light=1){
  g.save()
  // Alternate the key light on chapter cuts and push into the valley at the bridge.
  if((t>=6&&t<26)||(t>=65&&t<84)){g.translate(W,0);g.scale(-1,1)}
  const zoom=t>=26&&t<59?1.12+.14*Math.sin((t-26)*.11):1
  g.translate(W*(1-zoom)/2,shore*(1-zoom));g.scale(zoom,zoom)
  const drift=Math.sin(t*.107)
  p.drawImage(sky,-pad+drift*9,0)
  ridges.forEach((r,i)=>p.drawImage(r,-pad+drift*(12+10*i),0))
  g.drawImage(plate,0,0)
  g.fillStyle='#132635';g.fillRect(0,shore,W,H-shore)
  for(let y=0;y<H-shore;y+=2){
   const d=(1+y/26)*(Math.sin(y*1.42+t*1.89)+noise(y/4-t)*4)
   g.drawImage(plate,38+d,Math.max(0,shore-3-y*.87),W-76,2,0,shore+y,W,2)
  }
  g.drawImage(water,0,shore)
  for(const [x,b,phase,size] of shimmer){
   const u=.5+.5*Math.sin(phase+t*(1.1+size))
   g.fillStyle='rgba(255,213,147,'+(.65*u**3*(1-b))+')'
   g.fillRect(1382+drift*9+x*(100+b*390)+7*Math.cos(t+phase),shore+b*303,3+size*(9+26*b),1+size)
  }
  if(light<1){
   g.fillStyle='rgba(3,13,24,'+(1-light)+')';g.fillRect(0,0,W,H)
   glow(g,927,420,878,682,'#3b737860')
  }
  g.restore()
  g.drawImage(shade,0,0)
 }
}
