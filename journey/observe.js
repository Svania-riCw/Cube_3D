import rules from './data/rules.json'

// Standard border observation (legacy compatibility)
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

// Per-observed-face illumination & color-temperature shift presets (directional room lighting without dead 0/255 clipping)
const FACE_LIGHTS=[
 {g:[1.13,1.15,1.18],b:[10,10,14]},   // U: cool bright overhead
 {g:[0.78,0.82,0.90],b:[-14,-10,-4]}, // R: cool shadow
 {g:[1.15,1.03,0.87],b:[12,3,-10]},   // F: warm tungsten lamp
 {g:[0.74,0.76,0.82],b:[-16,-14,-10]},// D: dim underside
 {g:[0.92,0.86,0.80],b:[-6,-9,-12]},  // L: warm muted shade
 {g:[0.83,0.91,1.06],b:[-10,-3,9]}    // B: cool twilight fill
]

// Build genuinely physically degraded 54 scrambled tiles (for BOTH live display AND solver input!)
// bezel: physically crops away 8px/side on 128px tile (=6px/side on 96px, 12.5% missing across every seam!) + draws visible black Rubik's bezel.
// lighting: applies strong per-observed-face affine lighting & color-temp shifts AFTER scrambling.
export function observeDegraded(images,steps,{bezel=false,lighting=false}={}){
 const S=128,crop=bezel?8:0,visBezel=bezel?8:0
 // 1. Slice 6 source images into 54 home tiles (with true physical crop if bezel=true)
 const srcC=document.createElement('canvas');srcC.width=srcC.height=3*S
 const srcG=srcC.getContext('2d',{willReadFrequently:true})
 const homeTiles=[]
 for(let f=0;f<6;f++){
  srcG.drawImage(images[f],0,0,3*S,3*S)
  for(let i=0;i<9;i++){
   const tc=document.createElement('canvas');tc.width=tc.height=S
   const tg=tc.getContext('2d',{willReadFrequently:true})
   const sx=(i%3)*S+crop,sy=(i/3|0)*S+crop,sw=S-2*crop
   if(bezel){
    tg.fillStyle='#101519';tg.fillRect(0,0,S,S)
    tg.drawImage(srcC,sx,sy,sw,sw,visBezel,visBezel,S-2*visBezel,S-2*visBezel)
   }else{
    tg.drawImage(srcC,sx,sy,sw,sw,0,0,S,S)
   }
   homeTiles.push(tc)
  }
 }
 // 2. Apply Rubik's cube scramble to the 54 tiles (position + physical rotation)
 let perm=Array.from({length:54},(_,i)=>[i,0])
 for(const m of steps){
  const [dest,turn]=rules.m[m],next=[]
  perm.forEach(([k,r],i)=>{next[dest[i]]=[k,(r+turn[i])%4]})
  perm=next
 }
 const scrambledTiles=[]
 const rawEdges=[] // Uint8Array(B*3) outermost visible pixel (downsampled into B=32 clean bins for speed & gap tolerance)
 const inEdges=[]  // Uint8Array(B*3) 3px inward pixel (for MGC gradient & bezel extrapolation)
 const deepEdges=[]// Uint8Array(B*3) 6px inward pixel (for robust strip average)
 const pad=visBezel
 const L=S-2*pad,B=32

 for(let s=0;s<54;s++){
  const [k,r]=perm[s]
  const c=document.createElement('canvas');c.width=c.height=S
  const g=c.getContext('2d',{willReadFrequently:true})
  g.save();g.translate(S/2,S/2);g.rotate((r===3?-1:r)*Math.PI/2)
  g.drawImage(homeTiles[k],-S/2,-S/2)
  g.restore()

  // Apply per-observed-face lighting shift on the inner sticker (leaving black plastic bezel dark)
  const imgData=g.getImageData(0,0,S,S),d=imgData.data
  if(lighting){
   const lt=FACE_LIGHTS[s/9|0]
   for(let y=pad;y<S-pad;y++)for(let x=pad;x<S-pad;x++){
    const idx=4*(y*S+x)
    d[idx]=Math.max(0,Math.min(255,d[idx]*lt.g[0]+lt.b[0]))
    d[idx+1]=Math.max(0,Math.min(255,d[idx+1]*lt.g[1]+lt.b[1]))
    d[idx+2]=Math.max(0,Math.min(255,d[idx+2]*lt.g[2]+lt.b[2]))
   }
   g.putImageData(imgData,0,0)
  }
  scrambledTiles.push(c)

  // Sample 4 directed clockwise borders strictly inside visible sticker [pad .. S-1-pad], box-averaged into B=32 bins
  const sampleRing=inset=>{
   const a=[]
   const lo=pad+inset,hi=S-1-pad-inset
   for(let side=0;side<4;side++){
    const rgb=new Uint8Array(B*3)
    for(let bin=0;bin<B;bin++){
     const p0=Math.floor(bin*L/B),p1=Math.max(p0+1,Math.floor((bin+1)*L/B))
     let rSum=0,gSum=0,bSum=0,cnt=0
     for(let p=p0;p<p1;p++){
      const px=pad+p,py=pad+p,pxr=S-1-pad-p,pyr=S-1-pad-p
      const x=[px,hi,pxr,lo][side]
      const y=[lo,py,hi,pyr][side]
      const idx=4*(y*S+x)
      rSum+=d[idx];gSum+=d[idx+1];bSum+=d[idx+2];cnt++
     }
     rgb[3*bin]=Math.round(rSum/cnt);rgb[3*bin+1]=Math.round(gSum/cnt);rgb[3*bin+2]=Math.round(bSum/cnt)
    }
    a.push(rgb)
   }
   return a
  }
  rawEdges.push(...sampleRing(0))
  inEdges.push(...sampleRing(3))
  deepEdges.push(...sampleRing(6))
 }
 return {tiles:scrambledTiles,rawEdges,inEdges,deepEdges,bezel,lighting}
}

// Innovation 1: SO(2)-Invariant Local-Frame 3D Geometry Cut-Plane Extraction
// Extracts 216 directed 3D cut-edge profiles: [z, dz_perp, n_perp, n_par, n_z, occ] per sample point.
export function observeGeometry(facesData,steps){
 const edges=[]
 const S=facesData[0].size/3 // 128 samples per tile edge
 const stride=2              // 64 crisp samples per edge -> fast & accurate
 const L=S/stride
 // Local cut-edge 3D frame (e_perp outward, e_par clockwise) in solo world coords (+X right, +Y up, +Z height):
 // side 0 Top:    e_perp=(0,+1), e_par=(+1,0)
 // side 1 Right:  e_perp=(+1,0), e_par=(0,-1)
 // side 2 Bottom: e_perp=(0,-1), e_par=(-1,0)
 // side 3 Left:   e_perp=(-1,0), e_par=(0,+1)
 const ePerp=[[0,1],[1,0],[0,-1],[-1,0]]
 const ePar=[[1,0],[0,-1],[-1,0],[0,1]]

 for(let f=0;f<6;f++){
  const {size:W,height,occ,nx,ny,nz}=facesData[f]
  for(let i=0;i<9;i++){
   const x0=(i%3)*S,y0=(i/3|0)*S
   const tileSides=[]
   // Sample 2px strictly inside the tile boundary to avoid vertical cut-wall raster artifacts!
   const pad=2,inD=5,span=S-2*pad
   for(let side=0;side<4;side++){
    const feat=new Float32Array(L*6)
    const [pxN,pyN]=ePerp[side],[txN,tyN]=ePar[side]
    for(let k=0;k<L;k++){
     const p=pad+Math.round(k*(span-1)/(L-1)),pr=S-1-p
     const x=x0+[p,S-1-pad,pr,pad][side]
     const y=y0+[pad,p,S-1-pad,pr][side]
     const xi=x0+[p,S-1-inD,pr,inD][side]
     const yi=y0+[inD,p,S-1-inD,pr][side]
     const idx=y*W+x,idxI=yi*W+xi
     const z=height[idx],zi=height[idxI]
     const dz=occ[idx]&&occ[idxI]?(z-zi):0
     const nPerp=nx[idx]*pxN+ny[idx]*pyN
     const nPar=nx[idx]*txN+ny[idx]*tyN
     const o=k*6
     feat[o]=z;feat[o+1]=dz;feat[o+2]=nPerp;feat[o+3]=nPar;feat[o+4]=nz[idx];feat[o+5]=occ[idx]
    }
    tileSides.push(feat)
   }
   edges.push(tileSides)
  }
 }
 // Apply Rubik's cube scramble (cyclic permutation of local-frame edge descriptors!)
 let arr=edges
 for(const m of steps){
  const [dest,turn]=rules.m[m],b=[]
  arr.forEach((a,i)=>{b[dest[i]]=a.map((_,j)=>a[(j+4-turn[i])%4])})
  arr=b
 }
 return arr.flat()
}
