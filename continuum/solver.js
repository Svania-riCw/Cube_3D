// Worker receives either a 54-letter colour scan, RGB borders, degraded LI-MGC borders,
// or SO(2)-invariant 3D cut-plane geometry profiles (z, dz, n_perp, n_par, n_z, occ).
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

// --- Cost Matrix Builders ---

// 1. Legacy clean L1 RGB border cost
function costRgbL1(borders){
 return seq(216,i=>Float64Array.from(borders,b=>{
  let a=borders[i],s=0
  for(let k=0;k<a.length;k+=3){
   let q=b.length-k-3
   s+=Math.abs(a[k]-b[q])+Math.abs(a[k+1]-b[q+1])+Math.abs(a[k+2]-b[q+2])
  }
  return s/a.length
 }))
}

// 2. Baseline pure RGB L2 cost (no gradient extrapolation, no illumination invariance)
function costRawL2(borders){
 return seq(216,i=>Float64Array.from(borders,b=>{
  let a=borders[i],s=0
  for(let k=0;k<a.length;k+=3){
   let q=b.length-k-3
   let dr=a[k]-b[q],dg=a[k+1]-b[q+1],db=a[k+2]-b[q+2]
   s+=Math.sqrt(dr*dr+dg*dg+db*db)
  }
  return s/(a.length/3)
 }))
}

// Fast perceptual opponent color space (Ohta/Lab-like) for LI-MGC
function toPerceptual(rgb){
 const n=rgb.length/3,out=new Float32Array(rgb.length)
 for(let p=0;p<n;p++){
  const r=rgb[3*p],g=rgb[3*p+1],b=rgb[3*p+2]
  out[3*p]=0.299*r+0.587*g+0.114*b        // L (luminance)
  out[3*p+1]=0.5*(r-g)                    // a (red-green)
  out[3*p+2]=0.25*(r+g-2*b)               // b (yellow-blue)
 }
 return out
}

// 3. Self-developed LI-MGC (Affine Lighting-Invariant + Mahalanobis Gradient Extrapolation)
function costLiMgc(rawEdges,inEdges,deepEdges,bezel=false,lighting=false){
 const n=216,L=rawEdges[0].length/3
 const extrap=[],strip=[],zNorm=[],invStd=[],chromaMean=[]
 const alpha=bezel?0.42:0.20
 for(let i=0;i<n;i++){
  const e0=toPerceptual(rawEdges[i]),e1=toPerceptual(inEdges[i]),e2=toPerceptual(deepEdges[i])
  const ex=new Float32Array(L*3),st=new Float32Array(L*3),zn=new Float32Array(L*3)
  const gVar=[10,7,7],mean=[0,0,0],sq=[0,0,0]
  for(let p=0;p<L;p++){
   for(let c=0;c<3;c++){
    const k=3*p+c,v0=e0[k],v1=e1[k],v2=e2[k]
    const grad=v0-v1
    const xv=v0+alpha*grad
    const sv=0.46*v0+0.34*v1+0.20*v2
    ex[k]=xv;st[k]=sv
    gVar[c]+=grad*grad
    mean[c]+=sv
   }
  }
  mean[0]/=L;mean[1]/=L;mean[2]/=L
  for(let p=0;p<L;p++)for(let c=0;c<3;c++){const d=st[3*p+c]-mean[c];sq[c]+=d*d}
  const sd=[Math.sqrt(sq[0]/L+36),Math.sqrt(sq[1]/L+20),Math.sqrt(sq[2]/L+20)]
  for(let p=0;p<L;p++)for(let c=0;c<3;c++)zn[3*p+c]=(st[3*p+c]-mean[c])/sd[c]
  extrap.push(ex);strip.push(st);zNorm.push(zn);chromaMean.push(mean)
  invStd.push([1/Math.sqrt(gVar[0]/L+24),1/Math.sqrt(gVar[1]/L+16),1/Math.sqrt(gVar[2]/L+16)])
 }
 return seq(n,i=>{
  const ea=extrap[i],sa=strip[i],za=zNorm[i],ia=invStd[i],ma=chromaMean[i]
  const row=new Float64Array(n)
  for(let j=0;j<n;j++){
   const eb=extrap[j],sb=strip[j],zb=zNorm[j],ib=invStd[j],mb=chromaMean[j]
   let m0=0,m1=0,m2=0
   for(let p=0;p<L;p++){
    const q=L-1-p,kp=3*p,kq=3*q
    m0+=ea[kp]-eb[kq];m1+=ea[kp+1]-eb[kq+1];m2+=ea[kp+2]-eb[kq+2]
   }
   m0/=L;m1/=L;m2/=L
   let absSum=0,invSum=0,znSum=0
   const w0=(ia[0]+ib[0])*.5,w1=(ia[1]+ib[1])*.5,w2=(ia[2]+ib[2])*.5
   for(let p=0;p<L;p++){
    const q=L-1-p,kp=3*p,kq=3*q
    const d0=ea[kp]-eb[kq],d1=ea[kp+1]-eb[kq+1],d2=ea[kp+2]-eb[kq+2]
    absSum+=Math.abs(d0)*w0+Math.abs(d1)*w1+Math.abs(d2)*w2
    invSum+=Math.abs(d0-m0)*w0+Math.abs(d1-m1)*w1+Math.abs(d2-m2)*w2
    znSum+=Math.abs(za[kp]-zb[kq])+Math.abs(za[kp+1]-zb[kq+1])+Math.abs(za[kp+2]-zb[kq+2])
   }
   // Under cross-face lighting shifts, rely heavily on affine-invariant Z-norm + mean-centered MGC
   if(lighting){
    const mildTint=(Math.abs(ma[1]-mb[1])+Math.abs(ma[2]-mb[2]))*0.008
    row[j]=(0.52*invSum+0.48*znSum)/L+mildTint
   }else{
    row[j]=(0.42*absSum+0.36*invSum+0.22*znSum)/L
   }
  }
  return row
 })
}

// 4. Innovation 1: SO(2)-Invariant 3D Cut-Plane Geometry Seam Cost
// Each edge is Float32Array(L*6): [z, dz_perp, n_perp, n_par, n_z, occ]
// Antiparallel continuity across shared cut plane:
//   zA(p) = zB(q), dzA(p) = -dzB(q), nPerpA(p) = -nPerpB(q), nParA(p) = -nParB(q), nzA(p) = nzB(q), occA(p) = occB(q)
function costGeometry3D(geoBorders){
 const n=216,L=geoBorders[0].length/6
 return seq(n,i=>{
  const a=geoBorders[i],row=new Float64Array(n)
  for(let j=0;j<n;j++){
   const b=geoBorders[j]
   let s=0
   for(let p=0;p<L;p++){
    const q=L-1-p,ka=p*6,kb=q*6
    const occA=a[ka+5],occB=b[kb+5]
    const occDiff=Math.abs(occA-occB)
    if(occA>0.5&&occB>0.5){
     const zDiff=Math.abs(a[ka]-b[kb])
     const dzDiff=Math.abs(a[ka+1]+b[kb+1])
     const npDiff=Math.abs(a[ka+2]+b[kb+2])
     const ntDiff=Math.abs(a[ka+3]+b[kb+3])
     const nzDiff=Math.abs(a[ka+4]-b[kb+4])
     s+=16.0*zDiff+9.0*dzDiff+1.35*npDiff+1.35*ntDiff+1.65*nzDiff
    }else if(occDiff>0.5){
     // Strong penalty when a building wall meets empty ground across the cut
     s+=3.6+12.0*Math.abs(a[ka]-b[kb])
    }else{
     // Both empty ground: small neutral tie cost
     s+=0.08
    }
   }
   row[j]=s/L
  }
  return row
 })
}

// Core 26-cubie rigid-body solver with optional strict 4-invariant Supercube ECC
function matchCost(cost,enforceECC=true){
 let state=[],best=Infinity,res,valid=false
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
  let {cost:c,match}=assign(rows)
  for(let part of match)for(let [d,f,t] of part.changes)state[d]=[f,t]
  return c
 }
 for(let mask=0;mask<4096;mask++){
  for(let i=0;i<6;i++)state[i*9+4]=[i*9+4,mask>>(2*i)&3]
  let s=place(0)
  if(s>=best)continue
  s+=place(1)
  if(s<best){
   let a=[]
   state.forEach(([from,t],to)=>a[from]=to*4+(4-t)%4)
   let ok=true
   try{
    const cube=validate(a.map(x=>F[x/36|0]).join(''))
    // Exact O(1) 4th Supercube Group Invariant: sum(center quarter-turns) === parity(edge_perm) (mod 2)
    const centerSum=seq(6,i=>a[i*9+4]&3).reduce((x,y)=>x+y,0)
    if((centerSum&1)!==parity(cube.ep))ok=false
   }catch{ok=false}
   if(enforceECC&&!ok)continue
   best=s;res=a;valid=ok
  }
 }
 if(!res)throw Error('未找到满足物理约束的拼法，请换一组图案。')
 return {res,score:best/72,valid}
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
  if(data.mode==='baseline_l2'){
   const cost=costRawL2(data.borders)
   const {res,score,valid}=matchCost(cost,false)
   let moves=[]
   if(valid){try{moves=short(res)}catch{moves=[]}}
   return postMessage({moves,score,res,valid})
  }
  if(data.mode==='li_mgc_ecc'){
   const cost=costLiMgc(data.rawEdges,data.inEdges,data.deepEdges,!!data.bezel,!!data.lighting)
   const {res,score,valid}=matchCost(cost,true)
   return postMessage({moves:short(res),score,res,valid})
  }
  if(data.mode==='geo_only'){
   const cost=costGeometry3D(data.geoBorders)
   const {res,score,valid}=matchCost(cost,true)
   return postMessage({moves:short(res),score,res,valid})
  }
  if(data.mode==='geo_hybrid'){
   const cGeo=costGeometry3D(data.geoBorders)
   const cRgb=costRgbL1(data.borders)
   // Normalize scales and combine 3D geometry + 2D appearance
   const cost=seq(216,i=>{
    const r=new Float64Array(216)
    for(let j=0;j<216;j++)r[j]=cGeo[i][j]*1.25+cRgb[i][j]*0.045
    return r
   })
   const {res,score,valid}=matchCost(cost,true)
   return postMessage({moves:short(res),score,res,valid})
  }
  // Legacy default
  const cost=costRgbL1(data.borders)
  const {res,score}=matchCost(cost,true)
  postMessage({moves:short(res),score,res,valid:true})
 }catch(e){postMessage({error:e.message})}
}
