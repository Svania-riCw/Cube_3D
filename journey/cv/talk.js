import {$,pic,render,resize,vec,paint,photos,pi,clamp,ease,heritage,status} from '../core.js'
import notes from './notes.json'
import trial from './trial.json'
import pose from './pose.json'
import held from '../../heritage/data/cend_held.json'
const [raw,front,proof]=await Promise.all([pic('raw'),pic('front','image/png'),pic('evidence')])
const c=$('deck'),g=c.getContext('2d'),W=1920,H=1080,seq=(n,f)=>Array.from({length:n},(_,i)=>f(i)),n2=n=>('0'+n).slice(-2)
const cream='#f5f1e8',navy='#10252e',sand='#edb470',red='#a1482e',pale='#aac7c8',white='#fff9e9'
const serif='"Noto Serif CJK SC","Songti SC",SimSun,serif',sans='"Noto Sans CJK SC","Microsoft YaHei",sans-serif',mono='monospace'
let i=0,v=0,az=0,el=0,raf=0,ink,muted,accent,night,drag=null
const count=notes.length
function rect(x,y,w,h,color){g.fillStyle=color;g.fillRect(x,y,w,h)}
function line(pts,color,lw=2){g.beginPath();pts.forEach(([x,y],j)=>j?g.lineTo(x,y):g.moveTo(x,y));g.strokeStyle=color;g.lineWidth=lw;g.stroke()}
function type(s,x,y,size=32,col=ink,b=500,f=sans,align='left',max=1800){
 g.fillStyle=col;g.font=b+' '+size+'px '+f;g.textAlign=align;g.fillText(s,x,y,max)
}
const para=(rows,x,y,w=31,dy=54,co=ink)=>rows.forEach((s,j)=>type(s,x,y+dy*j,w,co))
function picRect(im,x,y,w,h){const s=Math.max(w/im.width,h/im.height);g.drawImage(im,(im.width-w/s)/2,(im.height-h/s)/2,w/s,h/s,x,y,w,h)}
function model(x,y,w,h,opt){
 resize(w,h);let o=render(opt);g.drawImage(o,x,y,w,h)
}
function tone(){
 night=[0,2,4,7,9,10].includes(i);ink=night?white:navy;muted=night?pale:'#456269';accent=night?sand:red
 const a=g.createRadialGradient(1260,455,0,1260,455,1440);a.addColorStop(0,night?'#244754':'#fffcf4');a.addColorStop(1,night?'#0c2029':'#eee9dd');rect(0,0,W,H,a)
}
function frame(){
 type('方 寸 之 间',88,73,26,ink,700,serif)
 type('COMPUTER VISION    /    '+['PROJECT','HOMOGRAPHY','IMAGE PUZZLE','FEATURE MATCHING','SOLVER','EVALUATION','HEIGHT FIELD','MULTI-VIEW STEREO','HELD-OUT VIEWS','CAMERA PATH','SIX FACES'][i],290,72,21,muted,600,mono)
 type(n2(i+1)+'   /   '+count,1830,73,22,ink,600,mono,'right')
 rect(90,101,1740,1,night?'#73949c73':'#334a503e')
 rect(90,1004,1740,1,night?'#73949c73':'#334a503e');rect(90,1003,1740*(i+1)/count,3,accent)
 type(i===1?'PHOTOGRAPH    /    CEMRECAN YURTMAN  ·  UNSPLASH':i===5?'PROJECT BENCHMARK    /    FLOWERS HOLDOUT':'FUNES.WORLD    /    OPEN 3D ARCHITECTURE DATASET    ·    CC BY-NC 4.0',90,1048,19,muted,500,mono)
 type(['真德雷古桥  ·  土耳其','单面角点检测  /  人工微调','数字切片  /  位置与旋转','四个候选角度  /  同一中心块','求解记录回放  /  六张古桥照片','配对测试  /  每组 54 块','整面估深  /  九格切分','带标定照片  /  稠密重建','照片与投影  /  同一相机','完整网格  /  切格前','六个独立场景  /  尺度归一化'][i],1828,1048,21,muted,500,sans,'right')
}
function title(s=notes[i][0],y=208,size=65){type(s,86,y,size,ink,700,serif)}
function small(s,x,y){type(s,x,y,24,accent,600)}
function shot(face,x,y,w,turn=0,gap=3,mark=false){
 let d=w/3
 for(let j=0;j<9;j++){
  let a=j%3,b=j/3|0
  g.save();g.translate(x+d*(a+.5),y+d*(b+.5));if(j===4)g.rotate(turn*pi/2)
  g.drawImage(face,a*384,b*384,384,384,(-d+gap)/2,(-d+gap)/2,d-gap,d-gap)
  if(j===4&&mark){g.lineWidth=6;g.strokeStyle=accent;g.strokeRect(-d/2,-d/2,d,d)}
  g.restore()
 }
}
function mosaic(p){
 const a=trial.li_mgc_dino
 for(let j=0;j<54;j++){
  const k=a.tile_ids[j],pos=t=>[752+(t/9|0)%3*361+(t%3+.5)*112,166+(t/27|0)*393+((t/3|0)%3+.5)*112]
  let [x,y]=pos(j),[u,z]=pos(k),s=ease((p-.09*(k%3))/.82),r=51+4*s-9*Math.sin(s*pi)
  g.save();g.translate(x+(u-x)*s,y+(z-y)*s);g.rotate(a.oris[j]*(1-s)*pi/2)
  g.drawImage(paint[k/9|0],k%3*384,(k/3|0)%3*384,384,384,-r,-r,2*r,2*r);g.restore()
 }
}
function draw(){
 tone()
 if(i===0){
  model(560,142,1330,812,{kind:'arch',az:-.37+az+v*.74,el:.31+el,pan:.35,span:3.1,y:.52})
  type('方寸之间',82,412,119,ink,700,serif)
  rect(93,467,86,5,accent)
  para(['从图案魔方','到多视图三维重建'],92,580,48,77)
  type('CENDERE BRIDGE    /    01',95,856,23,accent,600,mono)
  type('一座桥，三种视觉表示',93,916,31,muted)
 }
 if(i===1){
  title();let x=90,y=270,w=610,h=650
  g.drawImage(raw,212,540,1068,1138,x,y,w,h)
  let pts=(v?pose.detected:pose.pts).map(([a,b])=>[x+(a-212)/1068*w,y+(b-540)/1138*h]);line([...pts,pts[0]],'#ffe5a8',3)
  for(let [a,b] of pts){g.beginPath();g.arc(a,b,7,0,pi*2);g.fillStyle=white;g.fill()}
  small(v?'01    模型初始预测':'01    检测四角，再微调边缘',90,963)
  g.drawImage(front,794,324,402,402);small('02    单应变换',795,787)
  type('p′  ∼  H p',795,862,42,ink,600,serif)
  pose.rgb.forEach((col,j)=>rect(1334+j%3*135,324+(j/3|0)*135,129,129,'rgb('+col.join(',')+')'))
  small('03    九格采样',1335,787);para(['取每格中心区域的','RGB 中位数'],1335,853,31,49)
  for(let a of [744,1260])type('→',a,542,40,accent,400,sans,'center')
 }
 if(i===2){
  title('从颜色到纹理',341,73)
  para(['纯色格转过 90°，颜色不变。','桥拱的一段转过 90°，','相邻的石块就接不上了。'],93,464,35,61)
  small(v>.9?'已恢复六幅图的位置与朝向':'仅输入 54 块图像  ·  无参考原图',93,786)
  type('54 × 96 × 96 × 3',92,865,43,ink,500,mono);mosaic(v)
 }
 if(i===3){
  title();shot(paint[2],93,269,662,v,4,true)
  let angles=[0,1,2,3]
  angles.forEach((n,j)=>{let x=861+j*241;g.save();g.translate(x+96,389);g.rotate(n*pi/2);g.drawImage(paint[2],384,384,384,384,-96,-96,192,192);g.restore();if(n===v){g.strokeStyle=accent;g.lineWidth=5;g.strokeRect(x-5,288,202,202)}
   type(n*90+'°',x+95,537,27,n===v?accent:muted,600,mono,'center')})
  line([[860,590],[1778,590]],'#647a793e')
  ;[['局部梯度','LI-MGC 衡量跨缝的颜色变化。'],['学习特征','微调 DINOv2 比较边缘和整块纹理。'],['刚体约束','同一棱块或角块上的面片一起转动。']].forEach(([a,b],j)=>{
   type(a,862,683+j*98,35,accent,700,serif);type(b,1078,683+j*98,31)
  })
 }
 if(i===4||i===10){
  let real=i===10,a=real?heritage:trial.li_mgc_dino,scr=real?a.scramble:trial.scramble,p=clamp(v)*a.moves.length,k=p|0
  model(720,117,1125,862,{kind:real?'real':'art',level:real?1:0,span:real?8.35:6.2,az:.58+az,el:.435+el,moves:scr.concat(a.moves.slice(0,k)),next:a.moves[k],portion:p-k})
  if(real){
   title('把空间放回六个面',342,65)
   para(['正射图给出每块的位置和方向。','对应的三维切片随魔方一起转动。'],93,461,32,60)
   type('06   /   54   /   27',91,760,47,accent,600,mono);type('建筑场景        面片          刚体',92,827,28,muted)
  }else{
   title('用转层动作',325,72);title('检验拼图',420,72)
   para(['同一座桥的六张照片','合法打乱 10 步，再由模型盲拼。'],93,538,32,55)
   type(a.moves.join('  '),92,732,29,accent,600,mono,'left',640)
   type(k===a.moves.length&&status()?'54 / 54   位置与朝向全部核验通过':'复原进度     '+k+' / '+a.moves.length,94,827,30)
  }
 }
 if(i===5){
  title();type('留出测试   /   288 张花卉照片，48 组独立组合，逐组配对比较',94,282,30,muted)
  ;[['LI-MGC',42],['LI-MGC  +  DINOv2',46]].forEach(([s,n],j)=>{
   let y=430+j*216;type(s,93,y,37,ink,600,mono);type(n+' / 48',1134,y,40,j?accent:ink,700,mono,'right')
   for(let k=0;k<48;k++)rect(94+k*22,y+36,17,65,k<n?(j?red:'#476b72'):'#d7d6ce')
  })
  type('+8.3',1280,558,140,accent,600,serif);type('个百分点',1292,633,40,ink,600,serif)
  line([[92,813],[1824,813]],'#63757450')
  para(['每组打乱 20 步，加入边缘缺失与光照扰动。','整颗复原要求 54 块的位置和朝向全部匹配，且求解序列可还原。'],93,885,30,52)
 }
 if(i===6){
  title('一张照片能给出多少深度？')
  shot(paint[2],92,312,497,0,1)
  small('01    拼好的平面图',92,870)
  type('→',670,592,48,accent)
  model(768,229,1062,657,{kind:'art',f:2,az:-.22+az,el:.47+el+1.06*v,pan:.125,span:3.25+v*.68,level:1.25,spread:.035})
  small('02    Depth Anything V2  ·  整面相对深度',843,870)
  type('每个像素对应一个高度。斜看有起伏，桥腹仍需其他视角来补充。',93,954,31)
 }
 if(i===7){
  title('再给它 135 个视角')
  for(let j=0;j<6;j++)g.drawImage(photos[j],91+j%2*277,281+(j/2|0)*199,262,185)
  model(673,229,1182,633,{kind:v?'cloud':'arch',az:-.39+az,el:.3+el,pan:.32,span:2.69})
  small('六张实拍样例  /  已知相机标定',92,924)
  type(v?'融合点云  /  共 3,737,275 点，画面为抽样':'PatchMatch 多视图立体   →   点云融合   →   纹理网格',755,924,30)
 }
 if(i===8){
  title('把相机放回留出的机位')
  let w=proof.width/2,h=proof.height/3
  for(let j=0;j<2;j++){g.drawImage(proof,j*w,v*h,w,h,131+j*881,240,780,588);small(j?'同机位网格投影':'留出实拍照片',131+j*881,883)}
  type('古桥共评估 5 个留出视角。右图深色区域在网格之外。',93,957,30)
  type('VIEW  0'+(v+1)+'    /    PSNR  '+held[v].psnr.toFixed(2)+' dB',1828,958,26,muted,500,mono,'right')
 }
 if(i===9){
  let p=v*.56+.44*ease(v),eye=vec(-.07+.13*p,-1.85+2.22*p,.294)
  let grad=g.createLinearGradient(0,120,0,955);grad.addColorStop(0,'#85b1c8');grad.addColorStop(.66,'#f3e5c9');grad.addColorStop(1,'#6d878c');rect(89,133,1742,829,grad)
  model(89,133,1742,829,{kind:'arch',eye,look:eye.clone().add(vec(.057,1,.075-.07*v)),fov:59})
  rect(116,162,445,79,'#0d232ede');type('从桥下穿过',142,218,40,white,600,serif)
  type('CAM  /  '+Math.floor(100*v)+'%',529,212,18,sand,500,mono,'right')
 }
 frame()
}
function go(j,q){
 cancelAnimationFrame(raf);i=Math.max(0,Math.min(count-1,j));v=q??(i===10?1:0);az=el=0
 $('num').textContent=n2(i+1)+' / '+count
 $('action').textContent=notes[i][2];$('action').hidden=!notes[i][2]
 $('back').disabled=i===0;$('next').disabled=i===count-1;draw()
}
function act(){
 cancelAnimationFrame(raf)
 if(!notes[i][2])return go(i+1)
 if([1,3,7,8].includes(i)){v=(v+1)%(i===3?4:i===8?3:2);draw();return}
 let start=performance.now(),ms=[1800,0,2300,0,6000,0,1400,0,0,6300,5500][i],b=[0,2,6].includes(i)&&v>.5
 if(i===9&&v>.8){v=0;draw();return}
 function tick(t){
  let p=clamp((t-start)/ms);v=b?1-ease(p):[0,2,6].includes(i)?ease(p):p
  draw();if(p<1)raf=requestAnimationFrame(tick)
 }
 raf=requestAnimationFrame(tick)
}
function help(){$('heading').textContent=notes[i][0];$('info').textContent=notes[i][1];$('notes').showModal()}
function full(){if(document.fullscreenElement)document.exitFullscreen();else document.documentElement.requestFullscreen?.()}
$('help').onclick=help;$('action').onclick=act;$('full').onclick=full
$('back').onclick=()=>go(i-1);$('next').onclick=()=>go(i+1)
let timeout
function visible(){clearTimeout(timeout);$('nav').classList.add('visible');timeout=setTimeout(()=>$('nav').classList.remove('visible'),2400)}
addEventListener('keydown',e=>{
 if($('notes').open)return
 if(['ArrowRight','PageDown','Enter'].includes(e.key))go(i+1)
 else if(['ArrowLeft','PageUp'].includes(e.key))go(i-1)
 else if(e.key===' ')act()
 else if(e.key.toLowerCase()==='n')help()
 else if(e.key.toLowerCase()==='f')full()
 else if(e.key.toLowerCase()==='r')go(i)
 else if(e.key==='Home')go(0)
 else if(e.key==='End')go(count-1)
 else return
 e.preventDefault()
})
c.onpointerdown=e=>{drag=[e.clientX,e.clientY,az,el];c.setPointerCapture(e.pointerId);visible()}
c.onpointermove=e=>{
 if(!drag){visible();return}
 if(![0,4,6,7,10].includes(i))return
 az=drag[2]+(drag[0]-e.clientX)*.008;el=Math.max(-.28,Math.min(.95,drag[3]+(e.clientY-drag[1])*.006));draw()
}
c.onlostpointercapture=()=>drag=null
window.slide=(j,q)=>{go(j,q);return c.toDataURL('image/jpeg',.966).split(',')[1]}
await document.fonts.ready
go(0);$('loading').hidden=true;$('nav').hidden=false;visible()
