import record from './vlm_replay.json'
export {record}
export const order='URFDLB', names='白红绿黄橙蓝'
const colors=['#faf6e8','#f46056','#44c995','#ffda5a','#ff9847','#579af5']
const slots=[[1,0],[2,1],[1,1],[1,2],[0,1],[3,1]]
const gold='#f0c992',aqua='#83efdf',white='#fff6e3'
export const eventAt=k=>k===0?{board:"?".repeat(54),face:-1,roll:0}:record.history.findLast(h=>h.t<=k)
export const timeline=t=>t<4.7?Math.floor(t/4.7*75):t<6.55?75:t<10.55?76+Math.floor((t-6.55)/4*75):151
export async function loadFrames(){
 return Promise.all(record.frames.map(async src=>{const im=new Image();im.src=src;await im.decode();return im}))
}
export function drawScene(canvas,im,k,live=null,seconds=null){
 const g=canvas.getContext('2d'),t=seconds??k/15,film=seconds!=null
 const e=live||eventAt(k),board=e.board,face=e.face
 const n=54-board.split('?').length+1,ask=!live&&k===75,done=live?!!e.done:k===151
 const box=(x,y,w,h,col,r=0)=>{g.fillStyle=col;g.beginPath();g.roundRect(x,y,w,h,r);g.fill()}
 const line=(points,c,width=1)=>{g.strokeStyle=c;g.lineWidth=width;g.beginPath();for(const p of points)g.lineTo(...p);g.stroke()}
 function text(value,x,y,size,c=white,align='left',font='"Noto Sans CJK SC",sans-serif',weight=500){
  g.textAlign=align;g.font=weight+' '+size+'px '+font;g.fillStyle=c;g.fillText(value,x,y)
 }
 const mono=(v,x,y,s,c=gold,a='left')=>text(v,x,y,s,c,a,'monospace')
 g.setTransform(canvas.width/1920,0,0,canvas.height/1080,0,0)
 const bg=g.createRadialGradient(850,500,15,850,500,1140)
 bg.addColorStop(0,'#123941');bg.addColorStop(1,'#040f1c');box(0,0,1920,1080,bg)
 for(let i=0;i<280;i++)box((i*167.31+t*5)%1920,(i*i*3.72+1090-t*6)%1080,2,2,'#c9f7ee24')
 text('VLM 空间记忆',84,114,50,white,'left','"Noto Serif CJK SC",serif',600)
 line([[86,149],[125,149]],gold,2)
 mono('01   /   QWEN3-VL    +    SPATIAL MEMORY',145,156,23)
 text(live?.recording?'实拍录像  ·  第 17 局':live?'摄像头  ·  实时推理':'仿真序列  ·  推理回放',1832,103,30,aqua,'right')
 mono(live?.recording?'QWEN3-VL   /   '+live.stamp+' s':live?'ONLINE   /   '+(live.engine||'CPU'):'FRAME   '+String(k+1).padStart(3,'0')+'   /   152',1832,152,24,'#99b9c1','right')
 const x=live?.recording?126:156,y=live?.recording?225:259,w=live?.recording?570:510
 box(x-7,y-7,w+14,w+14,'#061520',8)
 if(im){
  const iw=im.videoWidth||im.width,ih=im.videoHeight||im.height
  const s=Math.min(iw,ih)
  if(s)g.drawImage(im,(iw-s)/2,(ih-s)/2,s,s,x,y,w,w)
 }
 for(let a of [-1,1])for(let b of [-1,1]){
  let u=x+w/2+a*(w/2+12),v=y+w/2+b*(w/2+12)
  line([[u-42*a,v],[u,v],[u,v-42*b]],aqua,4)
 }
 const tag=live?live.label:k===0?'等待第一帧':names[face]+'色中心面   ·   '+e.roll*90+'°'
 text(tag,411,849,35,white,'center')
 const pitch=207,sz=61,ox=941,oy=222
 const target=ask?record.prompt:face
 const [fx,fy]=slots[target]||[0,1]
 if(target>=0){
  const ex=ox+fx*pitch-10,ey=oy+fy*pitch+96
  const curve=u=>{const v=1-u;return [701*v**3+3*835*v*v*u+3*(ex-163)*v*u*u+ex*u**3,518*(v**3+3*v*v*u)+ey*(3*v*u*u+u**3)]}
  line(Array.from({length:61},(_,i)=>curve(i/60)),aqua+'5a',2)
  for(let j=0;j<7;j++){let [u,v]=curve((j/7+t*.75)%1);box(u-3,v-3,6,6,aqua,3)}
 }
 for(const [i,[a,b]] of slots.entries()){
  const u=ox+a*pitch,v=oy+b*pitch
  if(target===i)box(u-8,v-8,208,208,ask?gold:aqua,10)
  box(u-3,v-3,198,198,'#071722',7)
  for(let j=0;j<9;j++){
   const c=colors[order.indexOf(board[9*i+j])],l=u+(j%3)*65,m=v+Math.floor(j/3)*65
   box(l,m,sz,sz,c||'#213946',5)
   if(!c)box(l+28,m+28,6,6,'#71929c',3)
   if(j===4)mono(order[i],l+30,m+42,32,c?'#0b2331':'#abc4c9','center')
  }
 }
 mono(String(n).padStart(2,'0'),ox+463,oy+111,104,done?aqua:white)
 mono('/ 54',ox+607,oy+110,45,'#96b7be')
 text(live?live.stage:done?'本局 54 格核验一致':ask?'请求补看'+names[record.prompt]+'面':'已读出格数',ox+468,oy+165,30,ask?gold:aqua)
 const caption=live?live.guide:t<2.6?'转动整颗魔方，模型跟踪每一面的朝向。':t<4.7?'离开镜头的贴纸，仍保留在原来的位置。':t<6.55?'还差蓝色面。下一眼，向这里看。':t<10.55?'新视角写回同一张六面展开图。':'54 格与原始打乱一致，解法回放通过。'
 line([[140,911],[1780,911]],'#729fa44d',2)
 const size=Math.min(43,Math.floor(1600/Math.max(1,caption.length)))
 text(caption,960,988,size,white,'center')
 if(film){
  const fade=Math.max(0,1-Math.min(t,12-t)/.24)
  if(fade>0)box(0,0,1920,1080,'rgba(3,13,25,'+fade*.61+')')
 }
}
