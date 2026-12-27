import rules from './data/rules.json'
export function observe(images,steps){
 const edges=[],size=256,c=document.createElement('canvas');c.width=c.height=3*size
 let g=c.getContext('2d',{willReadFrequently:true})
 for(let im of images){
  g.drawImage(im,0,0,c.width,c.height)
  const d=g.getImageData(0,0,c.width,c.height).data
  for(let i=0;i<9;i++){
   let a=[]
   for(let side=0;side<4;side++){
    let rgb=new Uint8Array(size*3)
    for(let p=0;p<size;p++){
     let t=size-1,x=i%3*size+[p,t,t-p,0][side],y=(i/3|0)*size+[0,p,t,t-p][side],idx=4*(y*c.width+x)
     rgb.set(d.subarray(idx,idx+3),3*p)
    }
    a.push(rgb)
   }
   edges.push(a)
  }
 }
 let arr=edges
 for(let m of steps){
  let [dest,turn]=rules.m[m],b=[]
  arr.forEach((a,i)=>b[dest[i]]=a.map((_,j)=>a[(j+4-turn[i])%4]))
  arr=b
 }
 return arr.flat()
}
