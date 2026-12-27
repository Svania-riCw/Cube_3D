// Local XY is the drawing plane. Z points out of the miniature.
import * as T from 'three'
import hulls from './data/hulls.json'
export const pi=Math.PI, {sin,cos}=Math
const add=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]),mul=(a,k)=>a.map(x=>x*k)
const cross=([x,y,z],[a,b,c])=>[y*c-z*b,z*a-x*c,x*b-y*a],unit=a=>mul(a,1/Math.hypot(...a))
const same=(a,b)=>a.every((v,i)=>Math.abs(v-b[i])<1e-7)
const cache=new Map()
function paint(c){if(!cache.has(c))cache.set(c,new T.Color(c).toArray());return cache.get(c)}
function cut(fs,k,h,s){
 let next=[],cap=[]
 for(let f of fs){
   let p=f.at(-1),d=(p[k]-h)*s,o=[]
   for(let q of f){
     let e=(q[k]-h)*s
     if((d>=0)!=(e>=0)){
       let x=add(p,mul(sub(q,p),d/(d-e)))
       x[k]=h
       if(!cap.some(y=>same(y,x)))cap.push(x)
       if(Math.abs(d)>1e-9&&Math.abs(e)>1e-9)o.push(x)
     }
     if(e>=0)o.push(q)
     p=q;d=e
   }
   if(o.length>=3)next.push(o)
 }
 if(cap.length>=3){
   let m=mul(cap.reduce(add),1/cap.length),i=(k+1)%3,j=(k+2)%3
   let arg=p=>Math.atan2(p[j]-m[j],p[i]-m[i])
   cap.sort((a,b)=>-s*(arg(a)-arg(b)))
   next.push(cap)
 }
 return next
}
export class Kit{
 constructor(ctx){
   this.tiles=Array.from({length:9},()=>({p:[],c:[]}));this.ctx=ctx;this.split=0;this.count=0
 }
 solid(rings,c){
   const all=rings.flat(),n=rings[0].length
   const fs=[rings[0].slice().reverse(),rings.at(-1)]
   for(let k=1;k<rings.length;k++){
     let a=rings[k-1],b=rings[k]
     for(let i=0;i<n;i++){let j=(i+1)%n;fs.push([a[i],a[j],b[j],b[i]])}
   }
   const x=all.map(v=>v[0]),y=all.map(v=>v[1]),x0=Math.min(...x),x1=Math.max(...x),y0=Math.min(...y),y1=Math.max(...y)
   let rgb=paint(c),pieces=0
   for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++){
     let l=i-.496,r=i+.496,b=j-.496,t=j+.496
     if(x0>=r||x1<=l||y0>=t||y1<=b)continue
     let parts=fs
     if(x0<l)parts=cut(parts,0,l,1)
     if(x1>r)parts=cut(parts,0,r,-1)
     if(y0<b)parts=cut(parts,1,b,1)
     if(y1>t)parts=cut(parts,1,t,-1)
     if(!parts.length)continue
     pieces++
     let dest=this.tiles[4+i-j*3]
     for(let f of parts){
       for(let u=2;u<f.length;u++){
         for(let v of [f[0],f[u-1],f[u]]){
           dest.p.push(v[0]-i,v[1]-j,v[2])
           let factor=.73+.27*Math.min(1,v[2]*6)
           dest.c.push(rgb[0]*factor,rgb[1]*factor,rgb[2]*factor)
         }
       }
     }
   }
   this.count++;if(pieces>1)this.split++
 }
 box(x,y,z,w,d,h,c,a=0){
   this.solid([z,z+h].map(t=>[[-1,-1],[1,-1],[1,1],[-1,1]].map(([u,v])=>[x+u*w/2*cos(a)-v*d/2*sin(a),y+v*d/2*cos(a)+u*w/2*sin(a),t])),c)
 }
 cone(x,y,z,r,s,h,c,n=12,a=0){
   this.solid([r,s].map((u,k)=>Array.from({length:n},(_,i)=>[x+u*cos(i*2*pi/n+a),y+u*sin(i*2*pi/n+a),z+h*k])),c)
 }
 beam(p,q,r,c,n=6,s=r){
   let v=unit(sub(q,p)),u=unit(cross(v,Math.abs(v[2])>.95?[1,0,0]:[0,0,1])),w=cross(v,u)
   this.solid([p,q].map((pt,k)=>Array.from({length:n},(_,i)=>add(pt,add(mul(u,(k?s:r)*cos(i*2*pi/n)),mul(w,(k?s:r)*sin(i*2*pi/n)))))),c)
 }
 gem(x,y,z,r,c,t=1,n=7){
   let a=x*37+y*17
   this.solid([[-.87,.44],[-.25,1],[.46,.88],[.91,.36]].map(([h,b])=>Array.from({length:n},(_,i)=>[x+b*r*cos(a+i*pi*2/n),y+b*r*sin(a+i*pi*2/n),z+h*r*t])),c)
 }
 hull(name,x,y,z,w,h,c,angle=0){
   let rings=hulls.shapes[name].rings.map(f=>f.map(([a,b,t])=>[x+w*(a*cos(angle)-b*sin(angle)),y+w*(b*cos(angle)+a*sin(angle)),z+t*h]))
   for(let i=1;i<rings.length;i++)this.solid([rings[i-1],rings[i]],typeof c==='function'?c(i):c)
 }
 ao(x,y,w,d=w,opacity=.55){
   let g=this.ctx;g.save();g.translate(x,y);g.scale(w,d)
   let grd=g.createRadialGradient(0,0,0,0,0,1)
   grd.addColorStop(0,'rgba(15,26,37,'+opacity+')');grd.addColorStop(.5,'rgba(22,26,41,'+opacity*.56+')');grd.addColorStop(1,'rgba(15,33,46,0)')
   g.fillStyle=grd;g.fillRect(-1,-1,2,2);g.restore()
 }
 geometry(i){
   const {p,c}=this.tiles[i],g=new T.BufferGeometry()
   g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('color',new T.Float32BufferAttribute(c,3))
   g.computeVertexNormals()
   return g
 }
}
