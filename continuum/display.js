import * as T from 'three'
import {copySite,ensureSites,order,rot,axes,renderScene} from './core.js'

// The three visible faces are sufficient for the limited orbit of a shelf item.
// Share the GLB buffers, leaving the live puzzle and its move history untouched.
export function displayCase(grid){
 const scene=new T.Scene()
 const camera=new T.OrthographicCamera(-4.8,4.8,3.9,-3.9,.1,40)
 const sun=new T.DirectionalLight(0xffedcc,1.32)
 sun.position.set(4,7,6)
 scene.add(sun,new T.HemisphereLight(0xfff7e7,0xb4d4f0,2.1))
 const base=new T.Mesh(new T.BoxGeometry(3,3,3),new T.MeshLambertMaterial({color:0x302b2c}))
 scene.add(base)
 const entries=new Map()
 let disposed=false,queue=Promise.resolve(),active,frame=0,last=0
 const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches
 function draw(entry,angle){
  for(const child of base.children)child.visible=child===entry.model
  camera.position.set(10*Math.sin(angle),6,10*Math.cos(angle))
  camera.lookAt(0,0,0)
  const ctx=entry.canvas.getContext('2d')
  ctx.clearRect(0,0,384,312)
  ctx.drawImage(renderScene(scene,camera,384,312),0,0)
 }
 function animate(now){
  if(!active||disposed)return
  if(now-last>65){
   draw(active,.68+.42*Math.sin((now-active.start)*.0016))
   last=now
  }
  frame=requestAnimationFrame(animate)
 }
 function stop(){
  cancelAnimationFrame(frame)
  if(active)draw(active,.68)
  active=null
 }
 const observer=new IntersectionObserver(changes=>{
  for(const change of changes){
   if(!change.isIntersecting)continue
   const card=change.target
   observer.unobserve(card)
   queue=queue.then(async()=>{
    if(disposed)return
    const {cube,preview}=entries.get(card)
    const faces=[0,1,2]
    const ids=faces.map(f=>cube.ids[order.indexOf(f)])
    await ensureSites(ids)
    if(disposed)return
    const model=new T.Group()
    faces.forEach((f,i)=>{
     const site=copySite(ids[i])
     site.quaternion.copy(rot[f])
     site.position.copy(axes[f]).multiplyScalar(1.501)
     model.add(site)
    })
    base.add(model)
    const canvas=document.createElement('canvas')
    canvas.width=384;canvas.height=312
    const entry={canvas,model}
    draw(entry,.68)
    preview.querySelector('.mosaic,.cubeShot').replaceWith(canvas)
    preview.onpointerenter=()=>{
     if(reduced||disposed)return
     stop();active=entry;active.start=performance.now()
     frame=requestAnimationFrame(animate)
    }
    preview.onpointerleave=stop
   }).catch(error=>console.warn('保留图鉴预览',error.message))
  }
 },{root:grid})
 return {
  add(card,cube,preview){entries.set(card,{cube,preview});observer.observe(card)},
  dispose(){
   disposed=true;observer.disconnect();cancelAnimationFrame(frame)
   base.geometry.dispose();base.material.dispose();base.clear();entries.clear()
  }
 }
}
