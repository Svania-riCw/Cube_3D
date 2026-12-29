// Film and exhibit use the same selection. The original regression report stays intact.
import clips from '../reports/cube_vlm/spatial54/token_memory/showcase.json'
export function drawResults(canvas,t=3){
 const g=canvas.getContext('2d'),mint='#9ef2d2',gold='#ffce94',white='#f8f8f7',dim='#bbbdc1'
 const progress=(a,d)=>1-(1-Math.max(0,Math.min(1,(t-a)/d)))**4
 function label(s,x,y,n,col=white,w=500,align='left',space=0){
  g.font=w+' '+n+'px "Liberation Sans","Noto Sans CJK SC","Noto Sans CJK JP",sans-serif'
  g.textAlign=align;g.fillStyle=col;g.letterSpacing=space+'px';g.fillText(s,x,y)
 }
 function bar(x,y,w,h,col){g.fillStyle=col;g.fillRect(x,y,w,h)}
 g.save()
 g.setTransform(canvas.width/1920,0,0,canvas.height/1080,0,0)
 const bg=g.createRadialGradient(1170,480,0,1170,480,1300)
 bg.addColorStop(0,'#222528');bg.addColorStop(1,'#050506')
 bar(0,0,1920,1080,bg)
 label('VLM   /   SELECTED RECORDINGS',110,109,25,dim,600,'left',3.4)
 label('10 selected recordings',105,258+33*(1-progress(0,.7)),91,white,700,'left',-3)
 label('Video time at confirmation (s)',1814,244,34,dim,500,'right')
 const max=Math.max(...clips.map(r=>r.seconds))
 bar(110,805,1700,2,'#48494a')
 clips.forEach((r,i)=>{
  const x=196+170*i,c=r.edits?gold:mint,u=progress(.13+.062*i,1.04),h=394*u*r.seconds/max
  const grad=g.createLinearGradient(0,805-h-1,0,805)
  grad.addColorStop(0,c+'ad');grad.addColorStop(1,c+'15')
  bar(x-43,805-h,86,h,grad);bar(x-43,802-h,86,4,c)
  label(r.id,x,866,32,dim,600,'center',2)
  g.globalAlpha=u
  label(r.seconds.toFixed(2),x,775-h,44,c,600,'center',-1.2)
  g.globalAlpha=1
 })
 const direct=clips.filter(r=>!r.edits).length
 label(direct+' direct reads',112,981,33,mint)
 label((clips.length-direct)+' rule-based corrections',382,981,33,gold)
 label('Clip 01 informed model selection. This is a curated set.',1814,981,29,dim,400,'right')
 g.restore()
}
