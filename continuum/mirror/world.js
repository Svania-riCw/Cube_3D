import {streetModel} from './lod.js'
import * as T from 'three'
import {copySite,renderScene,pi,vec} from '../core.js'

// A 90 degree sector of a long street. The floor and the right wall
// hinge separately. Two orthogonal mirror planes complete the volume.
export function city(ids,live=false){
 const buffers=[],total=live?6:9
 const world=new T.Scene(),camera=new T.PerspectiveCamera(61,16/9,.06,55)
 const sun=new T.DirectionalLight(0xffd8a6,2.15),rim=new T.DirectionalLight(0xaaedff,1.36)
 sun.position.set(-3.1,5,3);rim.position.set(-2,-5,-3)
 world.add(sun,rim,new T.HemisphereLight(0xfffbef,0xaac6f9,1.55))
 world.fog=new T.FogExp2(0x659aab,.066)
 const group=()=>new T.Group(),box=new T.BoxGeometry(),base=new T.MeshStandardMaterial({color:0x153142,roughness:.22,metalness:.38})
 const trims=[0xffbc66,0xffefd1,0x8ee7ee,0xf98e46].map(color=>new T.MeshBasicMaterial({color}))
 const boxAt=(root,mat,x,y,z,w,h,d)=>{
  const m=new T.Mesh(box,mat);m.position.set(x,y,z);m.scale.set(w,h,d);root.add(m);return m
 }
 const rows=[]
 let seed=78
 const rnd=()=>((seed=(1664525*seed+1013904223)>>>0)/4294967296)
 const tex=document.createElement('canvas');tex.width=128;tex.height=256
 const ctx=tex.getContext('2d')
 ctx.fillStyle='#152c3d';ctx.fillRect(0,0,128,256)
 for(let i=0;i<16;i++)for(let j=0;j<30;j++){
  ctx.fillStyle=['#062034','#0b1826','#46829c','#fed891','#26485d','#41586b'][rnd()*6|0]
  ctx.fillRect(1+i*8,3+j*8,5,5)
 }
 const map=new T.CanvasTexture(tex);map.colorSpace=T.SRGBColorSpace
 const high=new T.MeshLambertMaterial({map})
 const samples=ids.map(id=>live?streetModel(copySite(id),buffers):copySite(id))
 for(let k=0;k<total;k++){
  let row=group();world.add(row);rows.push(row)
  for(let j=0;j<2;j++){
   const axis=group(),bank=group();axis.add(bank);row.add(axis)
   const m=samples[(k*2+j)%ids.length].clone()
   m.rotation.x=-pi/2;m.scale.z=1.25
   m.position.set(1.53,0,0)
   if(j)m.scale.x*=-1
   bank.add(m)
   boxAt(bank,base,1.52,-.138,0,3.08,.26,3.09)
   for(let x of [.025,3.02])boxAt(bank,trims[j*2],x,.025,0,.018,.022,3.096)
   for(let z of [-1.523,1.523])boxAt(bank,trims[j*2],1.52,.02,z,3.05,.018,.019)
   for(let i=0;i<7;i+=live?3:1){
    const x=3.24+rnd()*1.54,z=(i-3)*.427,h=.51+2.08*rnd()
    boxAt(bank,high,x,h*.5,z,.33,h,.39)
    if(i%2===0)boxAt(bank,trims[i%3],x,h+.006,z,.02,.014,.38)
   }
   for(let i=0;i<(live?1:4);i++){
    let len=.6+rnd()*2.2
    boxAt(bank,high,.37+i*.76,-.29-len*.5,.52,.69,len,1.5)
   }
  }
 }
 return {
  draw(w,h,travel,roll,fold=1,height=3.08,fov=61){
   const hw=Math.ceil(w/2),hh=Math.ceil(h/2)
   camera.aspect=w/h;camera.fov=fov
   camera.setViewOffset(hw*2,hh*2,hw,hh,hw,hh);camera.updateProjectionMatrix()
   for(const [k,row] of rows.entries()){
    const period=total*3.12
    let d=(((k*3.12-travel+1.7)%period)+period)%period-1.7
    row.position.z=-d
    let twist=roll+.39*Math.sin(d*.55-travel*.11)+.048*d
    // Continue the street across the right-angle seam so a rotating row
    // never leaves the visible mirror sector.
    row.rotation.z=twist
    if(!row.userData.copies){
     const copies=[-1,1,2].map(n=>{let clone=row.clone();world.add(clone);return clone})
     row.userData.copies=copies
    }
    row.children.forEach((axis,j)=>{
     axis.rotation.z=j*pi/2*fold
     let a=axis.children[0];a.position.y=-height
     a.position.x=j?-3.08:0
     a.rotation.x=.06*Math.sin(k*3+travel*.23)
    })
    const replicas=[row,...row.userData.copies]
    replicas.forEach((obj,i)=>{
     let angle=twist+[0,-1,1,2][i]*pi/2
     obj.visible=Math.cos(angle)>-.58
     if(!i)return
     obj.rotation.z=angle;obj.position.z=-d
     obj.children.forEach((axis,j)=>{
      axis.rotation.copy(row.children[j].rotation)
      axis.children[0].position.copy(row.children[j].children[0].position)
      axis.children[0].rotation.copy(row.children[j].children[0].rotation)
     })
    })
   }
   return renderScene(world,camera,hw,hh)
  },
  dispose(){buffers.forEach(b=>b.dispose());box.dispose();map.dispose();high.dispose();base.dispose();trims.forEach(m=>m.dispose());world.clear()}
 }
}
export function reflect(g,sector,w,h){
 g.save();g.translate(w/2,h/2)
 for(let i=0;i<4;i++){
  g.scale(i%2?1:-1,i%2?-1:1)
  g.drawImage(sector,-.25,-.25,w/2+.5,h/2+.5)
 }
 g.restore()
}
