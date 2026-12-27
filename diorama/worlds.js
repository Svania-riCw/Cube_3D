import {Kit,pi,sin,cos} from './solid.js'
export const names=['樱川五重塔','蔷薇城堡','潮汐灯岛','金砂绿洲','松谷风车','星港天际线']
export const en=['SAKURA','ROSEKEEP','TIDELIGHT','SOLARA','PINEVALE','STARPORT']
export const edges=['#458f77','#a692b1','#32afc8','#dc8546','#5c9771','#4e7ba5']
const ink='#25364e',cream='#fff0cc',white='#fff9ed',red='#cf3f31',tile='#225361',gold='#ffba4d',glass='#87edf0',brown='#874933',stone='#d0bba6'
export function world(id){
 const canvas=document.createElement('canvas');canvas.width=canvas.height=1152
 const ctx=canvas.getContext('2d');ctx.setTransform(384,0,0,-384,576,576)
 const kit=new Kit(ctx)
 const [box,cone,beam,gem,hull,ao]=['box','cone','beam','gem','hull','ao'].map(k=>kit[k].bind(kit))
 let seed=12387+231*id
 function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
 const pick=a=>a[Math.floor(rand()*a.length)]
 function stroke(arr,w,c){
   ctx.beginPath();for(let [x,y] of arr)ctx.lineTo(x,y)
   ctx.lineWidth=w;ctx.strokeStyle=c;ctx.lineJoin='round';ctx.lineCap='round';ctx.stroke()
 }
 function circle(x,y,r,c,d=r,a=0){
   ctx.beginPath();ctx.ellipse(x,y,r,d,a,0,pi*2);ctx.fillStyle=c;ctx.fill()
 }
 function trail(fn,w,colors,vertical=false){
   let pts=Array.from({length:161},(_,i)=>{let x=i/40-2;return vertical?[fn(x),x]:[x,fn(x)]})
   colors.forEach((c,i)=>stroke(pts,w*(1-i*.12),c))
 }
 function water(fn,w){
   trail(fn,w,['#bdad77','#f8e6b4','#87f0db','#36c7cb','#239bb8'])
   for(let i=0;i<105;i++){let x=rand()*3-1.5,y=fn(x)+(rand()-.5)*w*.62;stroke([[x,y],[x+.02+rand()*.09,y+.007]],.004+rand()*.006,'#beffebaa')}
 }
 function track(fn,w=.21,v=false){
   trail(fn,w,['#8d6a4855','#efd89e','#f8e5b9'],v)
   for(let x=-1.48;x<1.51;x+=.065){
    let y=fn(x);if(v)stroke([[y-w*.28,x],[y+w*.28,x]],.008,'#c8875f77')
    else stroke([[x,y-w*.28],[x,y+w*.28]],.008,'#c8875f77')
   }
 }
 const base=['#9fbf69','#b2bd79','#168eae','#f2b463','#77ab60','#2d4562'][id]
 ctx.fillStyle=base;ctx.fillRect(-1.5,-1.5,3,3)
 for(let i=0;i<3500;i++){
   let x=rand()*3-1.5,y=rand()*3-1.5,r=rand()**4*.19+.006
   circle(x,y,r,pick(['#eaed9f22','#ffffff21','#09435415','#0a433910']),r*.53,.36*sin(x*3+y*4))
 }
 function tree(x,y,h=.4,sakura=false){
   ao(x,y,h*.59)
   cone(x,y,0,h*.069,h*.039,h*.61,brown,7)
   if(sakura){
     for(let k=0;k<6;k++){
       let a=k*2.4,u=x+h*.24*cos(a),v=y+h*.24*sin(a),z=h*(.56+rand()*.22)
       beam([x,y,.23*h],[u,v,z],h*.036,brown,5)
       gem(u,v,z,h*(.2+rand()*.07),pick(['#f58499','#ffacb9','#f68ca7','#ffc3c9']),.94,6)
     }
     gem(x,y,h*.91,h*.272,'#ffd0ce',.82)
   }else{
     let dark=pick(['#236451','#235b51','#377751']),light=pick(['#66a05b','#408856','#599c69'])
     for(let j=0;j<3;j++)cone(x,y,h*(.15+j*.21),h*(.26-.045*j),.006,h*.47,[dark,light,'#82b65d'][j],8,j*.25)
   }
 }
 function forest(cx,cy,n,r=.3,pink=false){
   for(let i=0;i<n;i++){let a=i*2.4,r0=r*Math.sqrt(i/n);tree(cx+r0*cos(a),cy+r0*sin(a),.24+rand()*(pink?.29:.43),pink)}
 }
 function windows(x,y,z,w,d,h,n,col=ink){
   for(let j=0;j<4;j++){
     let a=j*pi/2,len=j%2?d:w,off=(j%2?w:d)/2
     for(let i=0;i<n;i++){
       let t=((i+.5)/n-.5)*len,u=x+t*cos(a)+off*sin(a),v=y+t*sin(a)-off*cos(a)
       box(u,v,z,len/n*.45,.012,h,col,a)
       box(u,v,z-.009,len/n*.61,.021,.012,cream,a)
     }
   }
 }
 function cottage(x,y,s=1,c=red,facade=cream){
   ao(x,y,.38*s,.32*s);box(x,y,0,.416*s,.312*s,.045*s,stone);box(x,y,.04*s,.39*s,.28*s,.224*s,facade)
   windows(x,y,.114*s,.39*s,.28*s,.085*s,2)
   box(x,y-.143*s,.038*s,.075*s,.017*s,.135*s,brown)
   for(let k of [-1,1]){
     const p=(u,v,z)=>[x+s*u,y+s*v,z*s]
     let g=[-.215,.215].map(u=>[p(u,-.172,.243),p(u,.172,.243),p(u,.002,.399),p(u,-.002,.399)])
     if(k===1)kit.solid(g,c)
     for(let i=0;i<4;i++)beam(p(-.225,k*(.168-.042*i),.247+i*.039),p(.225,k*(.168-.042*i),.247+i*.039),.011*s,c)
   }
   beam([x-.23*s,y,.4*s],[x+.23*s,y,.4*s],.017*s,c)
   box(x+.116*s,y+.03*s,.342*s,.049*s,.055*s,.1*s,facade)
   box(x+.116*s,y+.03*s,.427*s,.065*s,.068*s,.025*s,brown)
 }
 function flag(x,y,z,s,c){
   cone(x,y,z,.012*s,.008*s,.235*s,brown,6)
   for(let i=0;i<6;i++)box(x+(.016+i*.032)*s,y+.011*sin(i*1.2)*s,z+(.124+i*.009)*s,.033*s,.02*s,(.105-i*.015)*s,c)
   gem(x,y,z+.25*s,.02*s,gold)
 }
 function bridge(x,y,w=.31,l=.74,c=red){
   let last={}
   for(let i=0;i<15;i++){
     let t=i/14,v=y+l*(t-.5),z=.018+.11*sin(t*pi)
     box(x,v,z-.017,w,l/14+.004,.034,'#ad6037')
     for(let k of [-1,1]){
       let u=x+k*w*.46
       if(i%2===0)box(u,v,z,.022,.022,.125,c)
       if(i)beam(last[k],[u,v,z+.11],.016,c)
       last[k]=[u,v,z+.11]
     }
   }
 }
 function bushes(){
   for(let i=0;i<45;i++){
     let t=i*2.4,x=cos(t)*(1.2+rand()*.21),y=sin(t)*(1.2+rand()*.21)
     if((y<-.43&&y>-1.04)||(y<0&&Math.abs(x)<.27))continue
     gem(x,y,.032,.046+.043*rand(),pick(['#659744','#abc839','#328361']),.98,6)
     if(i%2)gem(x+.03,y,.089,.026,pick([cream,gold,'#f28489']),.88,5)
   }
 }
 if(id===0){
   track(y=>.12+.15*sin(y*4),.28,true);track(x=>.36+.26*sin(3*x),.176)
   water(x=>-.77+.135*sin(x*3.3),.56);bridge(.068,-.736,.318,.73)
   let x=-.09,y=.184
   ao(x,y,.89,.83);box(x,y,0,.946,.87,.073,'#a7a19b');box(x,y,.073,.88,.814,.044,cream)
   for(let i=0;i<5;i++){
     let s=1.15-i*.133,z=.117+i*.252,w=.56*s
     box(x,y,z,w,w*.91,.169,red)
     windows(x,y,z+.034,w,w*.91,.102,4,'#542a2b')
     for(let k of [-1,1])for(let m of [-1,1])box(x+k*w*.51,y+m*w*.47,z,.041,.041,.174,'#f4512c')
     for(let a=0;a<4;a++){
       let dx=cos(a*pi/2),dy=sin(a*pi/2)
       const p=(u,v,t)=>[x+(u*dx-v*dy)*s,y+(v*dx+u*dy)*s,z+t]
       const off=a%2?.333:.303
       beam(p(-.343,off,.062),p(.343,off,.062),.0085,'#f36938')
       for(let j=-3;j<=3;j++)beam(p(j*.102,off,.007),p(j*.102,off,.062),.007,red,5)
       for(let j=-4;j<=4;j++){
         let u=j*.084
         let h=a%2?.479:.436
         let v=[p(u,h,.184),p(u*.75,h*.739,.204),p(u*.529,h*.54,.238),p(u*.34,h*.366,.285)]
         for(let b=1;b<v.length;b++)beam(v[b-1],v[b],.0058,'#347574',5)
       }
     }
     box(x,y,z+.136,.745*s,.671*s,.025,gold)
     hull('eave',x,y,z+.158,s,.88,k=>k===1?'#387f77':tile)
     for(let k of [-1,1])for(let m of [-1,1]){
       let end=[x+k*.505*s,y+m*.46*s,z+.236]
       beam([x+k*.24*s,y+m*.218*s,z+.241],end,.018,'#4b9381')
       beam([x+k*.43*s,y+m*.394*s,z+.196],end,.018,tile)
       gem(...end,.021,gold)
       let u=x+k*.459*s,v=y+m*.416*s
       cone(u,v,z+.091,.009,.009,.073,gold,5)
       gem(u,v,z+.097,.022,'#f35128',1.34,6)
       cone(u,v,z+.052,.005,.008,.023,gold,6)
     }
   }
   cone(x,y,1.38,.039,.008,.308,gold)
   for(let i=0;i<6;i++)cone(x,y,1.432+i*.035,.084-i*.009,.049-i*.006,.02,gold)
   for(let k of [-1,1]){
     box(.04+k*.225,-1.245,0,.052,.05,.418,red)
     box(.04+k*.225,-1.245,0,.071,.073,.083,ink)
   }
   box(.04,-1.245,.322,.61,.058,.04,red);box(.04,-1.245,.41,.72,.085,.054,red)
   box(.04,-1.245,.464,.78,.103,.022,tile);box(.04,-1.28,.342,.065,.018,.091,gold)
   forest(-1.045,.71,5,.375,true);forest(1.045,-.018,4,.299,true);forest(-1.183,-.196,2,.206,true)
   forest(.56,1.114,5,.34);forest(-.49,1.18,4,.32)
   cottage(.98,.7,.92,tile);cottage(-.852,-1.133,.78,tile);forest(.99,-1.228,2,.212,true)
   bushes()
 }else if(id===1){
   track(y=>.15*sin(y*4),.393,true);track(x=>.36+.27*sin(x*4),.23)
   water(x=>-.94+sin(x*3)*.105,.44);bridge(.042,-.94,.342,.6,brown)
   let wall='#ffe1b4',roof='#4967a2'
   function turret(x,y,h,r,fl=false){
     ao(x,y,r*1.9);cone(x,y,0,r*1.12,r,.109,stone,12)
     cone(x,y,.105,r,r,h-.105,wall,12)
     for(let j=0;j<8;j++){
       let a=j*pi/4;box(x+r*.974*sin(a),y-r*.974*cos(a),h-.215,r*.297,.018,.123,ink,a)
     }
     for(let j=0;j<8;j++){
       let a=pi/8+j*pi/4
       let p=(d,t)=>[x+d*r*cos(a),y+d*r*sin(a),h+.028+t*r]
       beam(p(1.273,.148),p(1.082,.32),.0065,'#668cc2')
       beam(p(1.082,.32),p(.52,1.37),.0065,'#668cc2')
       beam(p(.52,1.37),p(.228,2.24),.0055,'#799cce')
     }
     for(let j=0;j<8;j++){
       let a=j*pi/4,u=x+r*.982*sin(a),v=y-r*.982*cos(a)
       box(u,v,h-.229,r*.381,.026,.014,cream,a)
       box(u,v,h-.167,r*.31,.018,.011,'#efaa67',a)
     }
     cone(x,y,h-.064,r*1.04,r*1.14,.043,'#d39e87',12)
     cone(x,y,h-.021,r*1.14,r*1.14,.049,cream,12)
     hull('spire',x,y,h+.028,r*5.27,r*5.08,k=>k==1?'#6593be':roof)
     gem(x,y,h+.04+2.61*r,.026,gold)
     if(fl)flag(x,y,h+.054+2.61*r,.85,red)
   }
   ao(0,.22,1.05,.97)
   box(0,.272,0,.86,.7,.739,wall);windows(0,.272,.475,.86,.7,.184,5)
   for(let k of [-1,1])for(let j=0;j<4;j++){
     box(k*(.312+.08*j),-.395,.164,.054,.012,.068,'#c98479')
     box(k*(.316+.08*j),-.389,.333,.054,.137,.055,cream)
   }
   box(0,.272,.735,.916,.746,.055,cream)
   turret(-.104,.386,1.011,.232,true);turret(.337,.424,.91,.159)
   for(let k of [-1,1]){
     box(k*.616,.124,0,.115,.95,.313,wall);box(k*.393,-.316,0,.43,.138,.336,wall)
     for(let i=0;i<8;i++)box(k*.616,-.282+i*.11,.305,.133,.065,.086,cream)
     turret(k*.618,.583,.655,.182,k===1);turret(k*.606,-.342,.485,.172)
     turret(k*.21,-.344,.43,.098)
     turret(k*.359,.009,.774,.149)
   }
   box(0,-.316,.275,.36,.15,.123,wall);box(0,-.346,0,.24,.077,.292,brown)
   for(let i=0;i<7;i++)box(-.101+i*.034,-.389,0,.011,.018,.256,'#ba7952')
   for(let k of [-1,1]){
     forest(k*1.07,.83,6,.374);forest(k*1.17,-.47,3,.247)
     cottage(k*1.035,.026,.91,'#a1434b');cottage(k*.715,-1.221,.816,roof)
     forest(k*1.217,-1.23,3,.219)
   }
   bushes()
 }else if(id===2){
   for(let i=0;i<260;i++){
     let x=rand()*3-1.5,y=rand()*3-1.5
     stroke([[x,y],[x+.068,y+.016],[x+.109,y+.009]],.004+rand()*.009,'#baf8ed70')
   }
   for(let [r,c] of [[1.18,'#23b6cc'],[1.085,'#68dcd6'],[1.003,'#e8fff0'],[.981,'#f5d399'],[.826,'#99b85b']]){
     ctx.beginPath()
     for(let i=0;i<=144;i++){
       let a=i*pi/72,d=r*(1+.14*sin(3*a)+.071*sin(5*a)+.058*cos(9*a))
       ctx.lineTo(d*cos(a),.146+d*sin(a)*.817)
     }
     ctx.fillStyle=c;ctx.fill()
   }
   stroke([[.16,-.734],[.16,-.47],[-.43,.02],[.363,.24],[.481,.542]],.116,'#ffebba')
   let x=-.231,y=.176;ao(x,y,.53);hull('beacon',x,y,0,1.16,1.08,white)
   for(let i=0;i<3;i++){
     let z=.12+i*.277,r=.251-.08*(z-.075)
     cone(x,y,z,r+.003,r-.008,.14,red,16,pi/16)
     for(let j=0;j<4;j++)box(x+r*sin(j*pi/2),y-r*cos(j*pi/2),z+.161,.048,.015,.079,ink,j*pi/2)
   }
   cone(x,y,.914,.202,.244,.051,ink,16);cone(x,y,.962,.145,.145,.221,'#ffce63',12)
   for(let i=0;i<12;i++){
     let a=i*pi/6;cone(x+.224*cos(a),y+.224*sin(a),.959,.008,.008,.111,ink,5)
     beam([x+.224*cos(a),y+.224*sin(a),1.065],[x+.224*cos(a+pi/6),y+.224*sin(a+pi/6),1.065],.008,ink)
     if(i%2===0)cone(x+.147*cos(a),y+.147*sin(a),.955,.011,.011,.231,ink,5)
   }
   cone(x,y,1.178,.189,.191,.027,ink);cone(x,y,1.205,.196,.025,.131,red);cone(x,y,1.32,.021,.009,.1,gold)
   for(let a=0;a<8;a++){
     let p=a*pi/4
     beam([x+.184*cos(p),y+.184*sin(p),1.207],[x+.026*cos(p),y+.026*sin(p),1.336],.008,'#f57c44')
   }
   for(let j=0;j<5;j++){
     let a=j*pi*.4
     cone(x+.225*cos(a),y+.225*sin(a),.018,.018,.015,.087,ink,6)
   }
   cottage(.408,.289,1.05,red);cottage(.6,-.084,.707,'#498194');cottage(-.547,-.211,.61,red)
   for(let i=0;i<12;i++)box(.153,-.55-i*.057,.04,.257,.052,.035,'#bc8252')
   for(let i=0;i<4;i++)for(let k of [-1,1])cone(.153+k*.13,-.57-i*.2,0,.02,.02,.136,brown,8)
   for(let i=0;i<53;i++){
     let a=i*2.4,r=.946*(1+.14*sin(3*a)+.071*sin(5*a)+.058*cos(9*a))
     if(sin(a)<0&&Math.abs(r*cos(a)-.15)<.239)continue
     gem(r*cos(a),.146+r*sin(a)*.817,.034,.04+rand()*.091,pick(['#77858a','#a7a29a','#596775','#f7d7a7']),.83,6)
   }
   forest(-.708,.361,4,.198);forest(.153,.707,4,.25)
   function boat(x,y,s){
     ao(x,y,.29*s,.095*s);box(x,y,.013,.327*s,.119*s,.071*s,brown)
     box(x,y,.072*s,.374*s,.123*s,.019*s,white);cone(x,y,.079*s,.011,.011,.359*s,brown,6)
     for(let k of [-1,1]){
       let p=(u,v,z)=>[x+u*s*k,y+v*s,z*s]
       let f=[-.009,.009].map(v=>[p(.013,v,.129),p(k===1?.193:.139,v,.129),p(.013,v,k===1?.426:.334)])
       kit.solid(k===1?f.reverse():f,k===1?white:'#ffab46')
     }
   }
   boat(-.814,-.923,1.11);boat(1.105,-.787,.79);boat(-1.066,.968,.619)
 }else if(id===3){
   for(let i=0;i<17;i++)trail(x=>-1.65+i*.2+.086*sin(4*x+i*.51)+.13*x,.019,['#ffda9177'])
   water(x=>-.885+.162*sin(x*3+.35),.676)
   track(y=>-.05+.42*sin(y*2),.132,true)
   function pyramid(x,y,s){
     ao(x,y,.99*s);hull('dune',x,y,0,s,s,'#e8a04a')
     for(let i=0;i<14;i++){
       let r=.628-i*.044
       cone(x,y,i*.0578*s,r*s*1.414,(r-.041)*s*1.414,.053*s,i>=12?gold:pick(['#f5bc68','#fec675','#fcd088']),4,pi/4)
     }
     for(let i=0;i<14;i++)box(x,y-(.633-i*.04)*s,i*.053*s,.17*s,.084*s,.055*s,'#ffda8f')
     box(x,y-.613*s,.09*s,.106*s,.042*s,.099*s,brown)
   }
   pyramid(-.219,.236,1.2);pyramid(.862,.63,.63);pyramid(.799,-.171,.41)
   function palm(x,y,h){
     ao(x,y,h*.55);beam([x,y,0],[x+.06,y,h],.033,brown,7,.02)
     for(let i=0;i<8;i++){
       let a=i*2.4,u=x+.06+.149*cos(a),v=y+.149*sin(a),z=h+.059+.04*rand(),c=pick(['#448654','#92b63b','#629742'])
       beam([x+.06,y,h],[u,v,z],.019,c,5,.057);beam([u,v,z],[u+.116*cos(a),v+.116*sin(a),z-.125],.058,c,5,.006)
     }
   }
   for(let [x,y] of [[-1.148,-.469],[-.834,-.601],[.31,-.436],[1.18,-.433],[.858,-1.27],[1.249,-1.119],[-.608,-1.29],[-1.141,.642],[-1.26,.287]])palm(x,y,.265+rand()*.22)
   for(let k of [-1,1]){
     for(let i=0;i<4;i++){
       let x=k*.293,y=-1.354+i*.114
       box(x,y,0,.131,.113,.055,cream);cone(x,y,.045,.049,.04,.272,cream,8);box(x,y,.302,.12,.112,.06,gold)
     }
     box(k*.293,-1.186,.36,.138,.512,.058,cream)
   }
   for(let i=0;i<44;i++)gem(rand()*3-1.5,1.11+rand()*.33,.027,.04+rand()*.06,'#ca7a40',.96)
 }else if(id===4){
   track(x=>.02+.38*cos(x*4.5),.215);water(x=>-.679+.201*sin(3*x-.3),.622)
   track(y=>-.42+.205*sin(y*4),.16,true);bridge(.447,-.51,.292,.737,brown)
   for(let i=0;i<7;i++){
     let x=-1.2+i*.397,y=1.04+.076*rand(),h=.489+rand()*.492
     cone(x,y,0,.387,.018,h,'#728388',7)
     cone(x,y,h*.58,.175,.009,h*.448,'#ffeedd',7)
   }
   let x=-.201,y=.1;ao(x,y,.564);hull('mill',x,y,0,1.123,1,cream)
   cone(x,y,.713,.306,.066,.242,red,12);gem(x,y,.962,.043,gold)
   cone(x,y,.471,.331,.33,.044,brown,12)
   for(let i=0;i<10;i++){
     let a=i*pi/5;box(x+.264*sin(a),y-.264*cos(a),.217,.067,.017,.114,ink,a)
   }
   let c=[x,y-.399,.714];beam([x,y,.714],c,.049,brown)
   for(let i=0;i<4;i++){
     let a=.523+i*pi/2
     let p=(r,d)=>[x+r*cos(a)-d*sin(a),c[1]-.015,.714+r*sin(a)+d*cos(a)]
     beam(p(0,0),p(.623,0),.024,brown)
     beam(p(.177,.117),p(.623,.117),.012,brown)
     for(let j=0;j<8;j++){let r=.195+j*.059;beam(p(r,0),p(r,.117),.026,'#ffdda2',4)}
   }
   gem(...[x,c[1]-.051,.714],.067,red)
   forest(-1.052,.414,9,.404);forest(1.108,.484,7,.389);forest(.52,.694,5,.251)
   forest(-.997,-1.207,6,.277);forest(1.035,-1.032,6,.281)
   cottage(.737,.064,.86,red);cottage(-.994,-.249,.77,brown);cottage(-.272,-1.21,.836,red)
   bushes()
 }else{
   for(let i=-3;i<=3;i++){
     for(let k of [-1,1]){
       let y=i*.524+.028*k
       stroke([[-1.5,y],[1.5,y]],.016,'#75b5bc')
       stroke([[y,-1.5],[y,1.5]],.016,'#6996b2')
     }
   }
   for(let i=0;i<3;i++)trail(x=>.81*sin(x*2+.84)+.061*i,.03,['#fbb482'])
   function tower(x,y,w,d,h,k){
     ao(x,y,w,d)
     box(x,y,0,w*1.16,d*1.16,.075,'#668094');box(x,y,.065,w,d,h,k%2?'#274465':'#415476')
     let c=pick([glass,'#6dc2ed','#ffb46e','#ff9495'])
     for(let i=1;i<h/.073;i++){
       box(x,y,.022+i*.073,w+.007,d+.007,.019,rand()>.35?c:'#456878')
     }
     for(let a of [-1,1])for(let b of [-1,1])box(x+a*w*.49,y+b*d*.49,0,.026,.026,h+.086,'#819eb7')
     box(x,y,h+.06,w*1.05,d*1.05,.034,'#99b5c9');box(x,y,h+.09,w*.64,d*.64,.068,ink)
     if(k%2){cone(x,y,h+.144,.013,.009,.154,cream,6);gem(x,y,h+.289,.022,'#ff7373')}
   }
   ao(0,0,.6);hull('crown',0,.055,0,1.153,1.29,i=>['',ink,'#6399b5','#33658c','#43809a','#e7b997','#426389','#6fa6c3','#cdd6d0'][i])
   for(let i=0;i<8;i++){
     let a=pi/8+i*pi/4
     for(let j=0;j<2;j++){
       let p=(r,z)=>[cos(a)*r,.055+sin(a)*r*.82,z]
       let list=[p(.378,0),p(.309,.801),p(.263,.985),p(.137,1.396),p(.017,1.618)]
       if(j===0)for(let k=1;k<list.length;k++)beam(list[k-1],list[k],.012,glass)
     }
   }
   cone(0,.055,1.575,.022,.008,.238,gold);gem(0,.055,1.816,.025,'#ff7677')
   for(let k of [-1,1]){
     tower(k*.622,.273,.317,.326,.793+rand()*.381,1)
     tower(k*.587,-.333,.277,.311,.398+rand()*.229,2)
     tower(k*.259,.792,.336,.352,.645,1)
     for(let j=0;j<5;j++)tower(k*1.095,-1.08+j*.532,.28+rand()*.092,.283,.15+rand()*.399,j)
     tower(k*.532,-1.093,.303,.244,.213,0)
   }
   for(let i=0;i<52;i++){
     let p=a=>[1.249*cos(a),.884*sin(a),.376]
     let a=i*pi/26;beam(p(a),p(a+pi/26),.035,'#b1cbd0')
     if(i%4===0)cone(...p(a).slice(0,2),0,.032,.027,.38,'#c7d1db',8)
     if(i>=30&&i<=34)beam(p(a),p(a+pi/26),.062,i%2?gold:'#e47137',8)
   }
 }
 return {canvas,kit}
}
