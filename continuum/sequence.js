import {vec,ease,pi,mix,pic,gallery} from './core.js'
import rules from '../journey/data/rules.json'
import tests from '../journey/data/audit.json'
export const sample=await pic('sample'),rectified=await pic('front','image/png')
export const a100=tests.trials[0]
await gallery('bridge')
const ramp=(x,a,b)=>ease((x-a)/(b-a))
export function state(moves){
 let p=Array.from({length:54},(_,i)=>[i,0])
 for(let step of moves){let [to,d]=rules.m[step],out=[];p.forEach(([k,r],i)=>out[to[i]]=[k,(r+d[i])%4]);p=out}
 return p
}
export function net(g,images,slots,u,box,highlight=false){
 const [x,y,w,h]=box,z=Math.min(w/9.7,h/6.6)
 const pos=j=>[x+w/2+((j/9|0)%3*3.3+(j%3)-4.3)*z,y+h/2+((j/27|0)*3.35+(j/3|0)%3-2.675)*z]
 slots.forEach(([k,r],s)=>{
  const img=images[k/9|0],d=img.width/3,[a,b]=pos(s),[c,e]=pos(k),q=ramp(u,(k%9)*.016,.82+(k%9)*.02),j=Math.sin(q*pi),size=(.915+.074*q-.19*j)*z
  g.save();g.translate(mix(a,c,q),mix(b,e,q)-j*z*(.2+(k%7)*.06));g.rotate((r===3?-1:r)*(1-q)*pi/2)
  g.drawImage(img,(k%3)*d,((k/3|0)%3)*d,d,d,-size/2,-size/2,size,size)
  if(highlight&&q>.87&&u<1){
   g.strokeStyle='rgba(255,214,98,'+Math.sin((q-.87)/.13*pi)+')'
   g.lineWidth=Math.max(1,z*.034);g.strokeRect(-size/2,-size/2,size,size)
  }
  g.restore()
 })
}
export const approach=(p)=>{const v=vec(-.07+.13*p,-1.85+2.22*p,.294);return {kind:'arch',eye:v,look:v.clone().add(vec(.057,1,.075-.07*p)),fov:59}}
