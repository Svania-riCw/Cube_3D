import * as THREE from 'three';
import {RubiksCube3D} from './cube3d.js';

const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const film = params.has('film');
if (film) document.body.classList.add('film');
const folder = './assets/picture_cube/exhibit/';
const example = await fetch(folder+'result.json').then(r => r.json());
const faces = ['U','R','F','D','L','B'];
const moves = example.solve_result.moves;
const chapters = [
  [0,'山海六景','一颗魔方，六幅浮世绘。\n从打乱的画面中找回山与海。','54 枚碎片　/　无原图盲拼'],
  [3,'展开','沿着魔方的棱线展开六面。\n保留每枚碎片的位置与朝向。','06 个中心　12 个棱块　08 个角块'],
  [6,'拼合','比对纹理与轮廓，让相邻的\n线条在画面中重新接续。','DINOv2　/　物理块关系推理'],
  [10,'浮雕','在整幅画上估计深度，\n让浪尖、山脊与花瓣浮起。','Depth Anything V2　/　整面建模'],
  [14,'合拢','沿九宫格切分浮雕，\n再让六幅画沿棱线合拢。','真实网格　/　表面明暗与光泽'],
  [18,'复原','回到最初的打乱状态。\n按求解序列逐层转动魔方。',''],
  [25,'山海归位','山、海与花，重聚于方寸间。\n每一枚碎片都回到了原位。','54 / 54　位置与朝向全部吻合']
];
const end = 31;
const stage = new RubiksCube3D($('stage'), {manual:true});
if (!stage.renderer) {
  $('desc').textContent = '此展映需要 WebGL 2，请启用浏览器硬件加速。';
  throw new Error('WebGL 2 unavailable');
}
stage.controls.enabled = false;
const {scene, camera, renderer} = stage;
const lights = scene.children.filter(o=>o.isLight);
lights[0].color.setHex(0xfff9ef);
lights[0].groundColor.setHex(0xc9c2b1);
lights[0].intensity = 1.69;
lights[1].intensity = 1.7;
lights[2].intensity = .82;
const urls = Object.fromEntries(faces.map(f=>[f,folder+f+'.jpg']));
await stage.enablePictureMode(urls,{inset:0});
await stage.buildRelief(example.height_maps,2.4,film ? 44 : 72);
for (const cubie of stage.cubies) {
  cubie.children[0].material.color.setHex(0x212327);
}
const tiles = [...stage.stickerMeshes].sort((a,b)=>a.userData.homeSlot-b.userData.homeSlot);
const panels = faces.map(()=>{
  const panel = new THREE.Group();
  scene.add(panel);
  return panel;
});
const sheets = tiles.map((s,i)=>{
  const tile = new THREE.Mesh(s.geometry,s.material);
  panels[Math.floor(i/9)].add(tile);
  return tile;
});
const turn = Math.PI/2;
const V = THREE.Vector3;
const net = [[0,3],[3,0],[0,0],[0,-3],[-3,0],[6,0]];
const ease = t=> (t=THREE.MathUtils.clamp(t,0,1), t*t*(3-2*t));
const ramp = (t,a,b)=>ease((t-a)/(b-a));
const mix = THREE.MathUtils.lerp;
const angle = k=>k>2 ? k-4 : k;
const source = Array(54);
example.tile_ids.forEach((id,i)=>source[id]=i);
function layout(t, fold) {
  const a=fold*turn;
  // Front stays on its plane. The back leaf rotates around the right leaf's far edge.
  for (const [i,g] of panels.entries()) {
    const [x,y]=net[i];
    g.rotation.set(-a*Math.sign(y),a*Math.sign(x),0);
    g.position.set(x/2,y/2,1.482).add(new V(x/2,y/2,0).applyQuaternion(g.quaternion));
  }
  const back=panels[5];
  back.rotation.y=2*a;
  back.position.copy(panels[1].position)
    .add(new V(1.5,0,0).applyQuaternion(panels[1].quaternion))
    .add(new V(1.5,0,0).applyQuaternion(back.quaternion));
  for (let i=0;i<54;i++) {
    const j=source[i], f=Math.floor(i/9), from=Math.floor(j/9);
    const m=sheets[i];
    const q=ramp(t,6+.4*((i*17)%11)/10,9.25+.4*((i*23)%13)/12);
    const parent=panels[q===0 ? from : f];
    if (m.parent!==parent) parent.add(m);
    const dx=q===0 ? 0 : net[from][0]-net[f][0];
    const dy=q===0 ? 0 : net[from][1]-net[f][1];
    const arc=Math.sin(Math.PI*q);
    m.position.set(mix(dx+j%3-1,i%3-1,q),mix(dy+1-Math.floor(j%9/3),1-Math.floor(i%9/3),q),
      arc*(.4+(i%7)*.18));
    m.rotation.z=-angle(example.oris[j])*turn*(1-q);
    m.scale.setScalar(1-.29*arc);
  }
}

let baseStep = null;
async function cubePose(k, progress) {
  if (baseStep!==k) {
    stage.cancelAnimations();
    await stage.setPictureScramble([...example.scramble,...moves.slice(0,k)]);
    baseStep=k;
    if (k<moves.length) stage.animateMove(moves[k]);
  }
  if (stage.activeAnimation) {
    const anim=stage.activeAnimation;
    stage.pivot.rotation[anim.axis]=anim.targetAngle*progress;
    stage.pivot.updateMatrixWorld(true);
  }
}

const tabButtons = chapters.map(([t,title],i)=>{
  const b=document.createElement('button');
  b.textContent=(i+1).toString().padStart(2,'0')+' '+title;
  b.onclick=()=>{time=t;playing=true;last=performance.now();};
  $('chapters').appendChild(b);
  return b;
});
let lastChapter=-1, lastHeight=2.4;
async function draw(t) {
  const chapter=chapters.findLastIndex(([s])=>s<=t);
  if (lastChapter!==chapter) {
    const [,title,desc,stat]=chapters[chapter];
    $('number').textContent='0'+(chapter+1)+'    /    07';
    $('title').textContent=title;
    $('desc').textContent=desc;
    $('stat').textContent=stat;
    tabButtons.forEach((b,i)=>b.classList.toggle('active',i===chapter));
    lastChapter=chapter;
  }
  $('bar').style.width=100*t/end+'%';
  const netMode=t>=3 && t<17.95;
  const unfold=ramp(t,3,5.5)-ramp(t,14.2,16.85);
  const height=1.7*ramp(t,10.95,12.1) + 1.3*(ramp(t,11.05,12.3)-ramp(t,13,14));
  if (lastHeight!==height) {stage.setRelief(height); lastHeight=height;}
  stage.cubeGroup.visible=!netMode;
  panels.forEach(g=>g.visible=netMode);
  if (netMode) layout(t,1-unfold);
  const moveTime=THREE.MathUtils.clamp((t-18.45)/6.25,0,1)*moves.length;
  const k=Math.min(moves.length,Math.floor(moveTime));
  if (!netMode) await cubePose(k,ramp(moveTime-k,0,.89));
  if (chapter===5) $('stat').textContent=k===moves.length ? '复原完成' :
    '第 '+String(k+1).padStart(2,'0')+' 步　 /　'+moves.length+'　　 '+moves[k];
  const isolate=ramp(t,10,10.86)-ramp(t,13.45,14.1);
  panels.forEach((panel,i)=>{
    if(i!==2) {
      panel.scale.setScalar(1-isolate);
      if (isolate>=1) panel.visible=false;
    }
  });
  const zoom=ramp(t,10.25,11.65)-ramp(t,13.16,14.05);
  const final=ramp(t,25,31);
  const yaw=mix(t<3 ? .30+.093*t : .58,0,unfold)+zoom*(.05+.88*ramp(t,11.3,13.12))+final*1.25;
  const pitch=mix(.39,0,unfold)+zoom*.22-.16*final;
  const z=Math.max(15.45,19/camera.aspect);
  const radius=mix(8.38,z,unfold)-zoom*(z-6.15)+1.92*Math.sin(Math.PI*unfold);
  const target=new V(1.5*unfold*(1-zoom),0,1.48*unfold);
  camera.position.set(radius*Math.cos(pitch)*Math.sin(yaw),radius*Math.sin(pitch),radius*Math.cos(pitch)*Math.cos(yaw)).add(target);
  camera.lookAt(target);
  lights[0].intensity = 1.68 - .48*zoom;
  lights[1].position.set(3.8*Math.cos(t*.58)-1-zoom*7,4,4.3-zoom*2.6);
  lights[1].intensity = 1.72 + zoom*.9;
  $('sun').style.opacity=.85*(1-unfold)+.16*zoom;
  $('shadow').style.opacity=1-unfold;
  renderer.render(scene,camera);
}
let time=0, last=performance.now(),playing=!film;
$('play').onclick=()=>{if(time>=end)time=0;playing=!playing;};
async function tick(now) {
  if(playing) {
    time=Math.min(end,time+Math.max(0,now-last)/1000);
    await draw(time);
    if(time>=end)playing=false;
  }
  last=now;
  $('play').textContent=playing?'暂停':time>=end?'重播':'继续';
  requestAnimationFrame(tick);
}
await draw(0);
window.exhibit={draw,end,stage};
if(!film)requestAnimationFrame(tick);
