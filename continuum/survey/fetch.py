"""Query only the point tiles intersecting a site. Store coordinates in metres."""
from pathlib import Path
import sys,os,json,io,requests,laspy,pyproj,numpy as np,concurrent.futures as cf,time
from laspy.copc import Bounds
here=Path(__file__).parent
d=Path(os.getenv('SURVEY_DIR','/tmp/pixel/laz/sets'));d.mkdir(exist_ok=True,parents=True)
places=[l.split() for l in (here/'places.tsv').read_text().splitlines()]
def request(url):
 for i in range(3):
  try:
   r=requests.get(url,timeout=35);r.raise_for_status();return r
  except Exception:
   if i==2:raise
   time.sleep(i+1)
from threading import Lock
from laspy.copc import CopcReader
import re,threading
lock=Lock()
last=[0.]
class Remote:
 def __init__(self,url):
  self.url=url;self.offset=0;self.blocks=[]
 def seek(self,x,whence=0):
  self.offset=(self.offset if whence else 0)+x;return self.offset
 def tell(self):return self.offset
 def close(self):pass
 def query(self,start,end):
  out=d.parent/'ranges'/self.url.split('/')[-1]
  out.mkdir(parents=True,exist_ok=True);file=out/f'{start}-{end}'
  if file.is_file():return file.read_bytes()
  for i in range(6):
   with lock:
    time.sleep(max(0,last[0]+.39-time.monotonic()));last[0]=time.monotonic()
   try:
    resp=requests.get(self.url,headers={'Range':f'bytes={start}-{end-1}'},timeout=28)
    if resp.status_code==429:
     with lock:last[0]=time.monotonic()+max(4,int(resp.headers.get('retry-after','5')))
     continue
    resp.raise_for_status()
    assert resp.status_code==206
    file.write_bytes(resp.content);return resp.content
   except Exception:
    if i==5:raise
    time.sleep(2+i)
  raise RuntimeError('rate limited')
 def load(self,start,end):
  buf=self.query(start,end);self.blocks.append((start,start+len(buf),buf))
 def read(self,n):
  x=self.offset
  for a,b,buf in self.blocks:
   if a<=x and x+n<=b:
    self.offset=x+n
    return buf[x-a:x-a+n]
  self.load(x,x+max(n,98304))
  if len(self.blocks[-1][2])<n:raise EOFError
  return self.read(n)
class Subset(CopcReader):
 def _fetch_all_chunks(self,groups):
  groups=list(groups);ranges=[]
  for g in groups:
   a=g[0].offset;b=g[-1].offset+g[-1].byte_size
   if ranges and a-ranges[-1][1]<190000 and b-ranges[-1][0]<7800000:ranges[-1][1]=b
   else:ranges.append([a,b])
  for a,b in ranges:self.source.load(a,b)
  return super()._fetch_all_chunks(groups)
def fr(x,y,w,k):
 box=','.join(str(round(a,2)) for a in [x-w,y-w,x+w,y+w])
 u='https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature&TYPENAMES=IGNF_LIDAR-HD_METADONNEE:metadata&outputFormat=application/json&BBOX='+box+',EPSG:2154'
 a=request(u).json()['features']
 urls=[t['properties']['url_npl'].replace('http:','https:') for t in a if t['properties']['url_npl']]
 assert urls,box
 xyz=[];classes=[];b=Bounds(mins=np.array([x-w,y-w]),maxs=np.array([x+w,y+w]))
 for url in dict.fromkeys(urls):
  with Subset(Remote(url)) as reader:
   q=reader.query(bounds=b)
   xyz.append(np.stack([q.x-x,q.y-y,q.z],axis=1));classes.append(np.asarray(q.classification))
 ortho='https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=ORTHOIMAGERY.ORTHOPHOTOS&STYLES=&CRS=EPSG:2154&BBOX='+box+'&WIDTH=1536&HEIGHT=1536&FORMAT=image/jpeg'
 buf=request(ortho).content
 if buf[:2]!=b'\xff\xd8':raise ValueError(buf[:120])
 (d/(k+'.jpg')).write_bytes(buf)
 return np.vstack(xyz),np.hstack(classes),None,urls+[ortho]
def us(x,y,w,k):
 root='https://usgs-lidar-public.s3.amazonaws.com/NY_NewYorkCity/'
 m=request(root+'ept.json').json();b=m['bounds'];span=b[3]-b[0]
 scale=np.cosh(y/6378137.)
 wanted=[];pending=['0-0-0-0']
 while pending:
  t=pending.pop()
  a=request(root+'ept-hierarchy/'+t+'.json').json()
  for key,count in a.items():
   lev,i,j,l=map(int,key.split('-'));s=span/2**lev
   if abs(b[0]+(i+.5)*s-x)>s*.5+w*scale or abs(b[1]+(j+.5)*s-y)>s*.5+w*scale:continue
   if b[2]+(l+1)*s< -5 or b[2]+l*s>500:continue
   if count==-1:pending.append(key)
   elif count>0:wanted.append(key)
 def take(key):
  a=laspy.read(io.BytesIO(request(root+'ept-data/'+key+'.laz').content),laz_backend=laspy.LazBackend.Lazrs)
  pts=np.stack([(a.x-x)/scale,(a.y-y)/scale,a.z],1)
  keep=(abs(pts[:,:2]).max(1)<w)&(pts[:,2]>-8)
  return pts[keep],np.asarray(a.classification)[keep],np.stack([a.red,a.green,a.blue],1)[keep]
 with cf.ThreadPoolExecutor(4) as e:arr=list(e.map(take,wanted))
 return np.vstack([a[0] for a in arr]),np.hstack([a[1] for a in arr]),np.vstack([a[2] for a in arr]),[root+'ept.json']
def fetch(row):
 k,name,loc,lat,lon,sz,*other=row
 if (d/(k+'.npz')).exists():return
 try:
  usa=loc=='纽约';w=round(float(sz)*.553,2)
  xy=pyproj.Transformer.from_crs(4326,3857 if usa else 2154,always_xy=True).transform(float(lon),float(lat))
  p,cl,rgb,src=(us if usa else fr)(*xy,w,k)
  keep=~np.isin(cl,[7,18]);p=p[keep];cl=cl[keep]
  if rgb is not None:rgb=rgb[keep]
  assert len(p)>400
  np.savez_compressed(d/(k+'.npz'),p=p.astype('f'),cl=cl.astype('uint8'),rgb=rgb if usa else [],w=w)
  (d/(k+'.json')).write_text(json.dumps(dict(sources=src,count=len(p),xy=xy)))
  print(k,len(p),np.round(np.percentile(p[:,2],[1,50,99.8]),1),'color',np.percentile(rgb,90) if usa else 'ortho',flush=True)
 except Exception as e:print('ERR',k,repr(e)[:270],flush=True)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(int(os.getenv('THREADS','3'))) as e:list(e.map(fetch,[s for s in places if len(sys.argv)==1 or s[0] in sys.argv[1:] or ('us' if s[2]=='纽约' else 'fr') in sys.argv[1:]]))
