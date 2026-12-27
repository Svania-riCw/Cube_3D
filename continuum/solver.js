// Worker receives either a 54-letter colour scan or clockwise RGB borders.
// No solution, reference image or scramble is available in this module.
import Cube from 'cubejs'
import rules from '../journey/data/rules.json'
const F='URFDLB',seq=(n,fn)=>Array.from({length:n},(_,i)=>fn(i))
const sum=a=>a.reduce((x,y)=>x+y,0)
function parity(a){return sum(a.map((v,i)=>a.slice(i+1).filter(x=>x<v).length))%2}
let ready=false
function validate(s){
 const c=Cube.fromString(s)
 if(s.length!==54||c.asString()!==s||c.center.join('')!=='012345'||new Set(c.cp).size!==8||new Set(c.ep).size!==12||sum(c.co)%3||sum(c.eo)%2||parity(c.ep)!==parity(c.cp))throw Error('色块或朝向不符合三阶魔方约束，请核对上边方向与九格颜色。')
 return c
}
function colors(s){
 const c=validate(s)
 if(c.isSolved())return []
 if(!ready){Cube.initSolver();ready=true}
 let moves=c.solve()
 if(!c.move(moves).isSolved())throw Error('还原校验失败')
 return moves.trim().split(/\s+/)
}
// Minimum-cost perfect matching, preserving the physical edge and corner pieces.
function assign(rows){
 let n=rows.length,u=new Float64Array(n+1),v=u.slice(),p=new Int32Array(n+1),way=p.slice()
 for(let i=1;i<=n;i++){
  p[0]=i
  let j=0,d=new Float64Array(n+1).fill(Infinity),used=new Uint8Array(n+1)
  do{
   used[j]=1
   let r=p[j],lo=Infinity,nx
   for(let k=1;k<=n;k++)if(!used[k]){
    let a=rows[r-1][k-1].cost-u[r]-v[k]
    if(a<d[k]){d[k]=a;way[k]=j}
    if(d[k]<lo){lo=d[k];nx=k}
   }
   for(let k=0;k<=n;k++)if(used[k]){u[p[k]]+=lo;v[k]-=lo}else d[k]-=lo
   j=nx
  }while(p[j])
  do{let k=way[j];p[j]=p[k];j=k}while(j)
 }
 return {cost:-v[0],match:seq(n,j=>rows[p[j+1]-1][j])}
}
function match(borders){
 const cost=seq(216,i=>Float64Array.from(borders,b=>{
  let a=borders[i],s=0
  for(let k=0;k<a.length;k+=3){
   let q=b.length-k-3
   s+=Math.abs(a[k]-b[q])+Math.abs(a[k+1]-b[q+1])+Math.abs(a[k+2]-b[q+2])
  }
  return s/a.length
 }))
 let state=[],best=Infinity,res
 const sets=[rules.edges,rules.corners]
 const parts=rules.opts.map((pieces,k)=>pieces.map((options,i)=>options.map(([dest,tiles])=>{
  let changes=[],terms=[]
  tiles.forEach(([to,turn],j)=>{
   let from=sets[k][i][j]
   changes.push([to,from,turn])
   for(let side=0;side<4;side++){
    let cell=to%9,x=cell%3-1,y=(cell/3|0)-1
    if(!(y>0&&side===0||x<0&&side===1||y<0&&side===2||x>0&&side===3))continue
    terms.push([cost[4*from+((side-turn+4)%4)],to+[-3,1,3,-1][side],side+6])
   }
  })
  return {dest,changes,terms,cost:0}
 })))
 function place(k){
  let rows=parts[k].map(options=>{
   let row=[]
   for(let opt of options){
    let s=0
    for(let [a,to,side] of opt.terms){let [from,turn]=state[to];s+=a[from*4+(side-turn)%4]}
    opt.cost=s
    if(!row[opt.dest]||row[opt.dest].cost>s)row[opt.dest]=opt
   }
   return row
  })
  let {cost,match}=assign(rows)
  for(let part of match)for(let [d,f,t] of part.changes)state[d]=[f,t]
  return cost
 }
 for(let mask=0;mask<4096;mask++){
  for(let i=0;i<6;i++)state[i*9+4]=[i*9+4,mask>>(2*i)&3]
  let s=place(0)
  if(s>=best)continue
  s+=place(1)
  if(s<best){
   let a=[]
   state.forEach(([from,t],to)=>a[from]=to*4+(4-t)%4)
   try{validate(a.map(x=>F[x/36|0]).join(''))}catch{continue}
   best=s;res=a
  }
 }
 if(!res)throw Error('未找到满足物理约束的拼法，请换一组图案。')
 return {res,score:best/72}
}
const all=Object.keys(rules.m),goal=seq(54,i=>4*i),key=a=>String.fromCharCode(...a)
function move(a,m){
 let [dst,rot]=rules.m[m],b=[]
 for(let i=0;i<54;i++)b[dst[i]]=(a[i]&~3)+((a[i]+rot[i])&3)
 return b
}
let table
function walk(a,steps,depth,visit){
 let ok=visit(a,steps)
 if(ok||!depth)return ok
 for(let m of all){
  if(m[0]===steps.at(-1)?.[0])continue
  let out=walk(move(a,m),[...steps,m],depth-1,visit)
  if(out)return out
 }
}
function short(a){
 if(!table){
  table=new Map()
  walk(goal,[],4,(b,p)=>{let k=key(b);if((table.get(k)?.length??100)>p.length)table.set(k,p)})
 }
 let moves=walk(a,[],4,(b,p)=>{
  let q=table.get(key(b))
  if(q)return p.concat(q.slice().reverse().map(m=>m.endsWith('2')?m:m.length===1?m+"'":m[0]))
 })
 if(!moves){
  moves=colors(a.map(x=>F[x/36|0]).join(''))
  const c=moves.reduce(move,a)
  const delta=seq(6,i=>(4-(c[i*9+4]&3))%4)
  const odd=()=>seq(6,i=>i).filter(i=>delta[i]%2)
  if(odd().length%2)throw Error('中心朝向不满足魔方约束。')
  while(odd().length){
   const [i,j]=odd()
   moves.push(...rules.pair[F[i]+F[j]])
   delta[i]=(delta[i]+3)%4;delta[j]=(delta[j]+1)%4
  }
  delta.forEach((v,i)=>{if(v===2)moves.push(...rules.single[F[i]])})
 }
 if(key(moves.reduce(move,a))!==key(goal))throw Error('未通过全块核验，请尝试其他图案。')
 return moves
}
self.onmessage=({data})=>{
 try{
  if(data.colors)return postMessage({moves:colors(data.colors)})
  let {res,score}=match(data.borders)
  postMessage({moves:short(res),score,res})
 }catch(e){postMessage({error:e.message})}
}
