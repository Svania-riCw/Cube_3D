"""Retrieve the credited lead photo at higher resolution and candidate overlapping views."""
import os,concurrent.futures as cf,re,unicodedata,time,urllib.parse as u,json,subprocess,sys,threading
from pathlib import Path
from bs4 import BeautifulSoup
from PIL import Image
root=Path(os.getenv('PHOTO_CACHE','/tmp/globe/images'));root.mkdir(parents=True,exist_ok=True)
c=json.load(open('continuum/atlas/credits.json'))
sites=[s for s in json.load(open('postmark/sites.json'))[6:] if s['id'] not in [52,53,54,55,69,73,77]]
names=Path('continuum/atlas/titles.txt').read_text().splitlines()
lock=threading.Lock()
last=[0.]
def get(url,f):
 if f.exists():return True
 with lock:
  time.sleep(max(0,last[0]+.38-time.monotonic()));last[0]=time.monotonic()
 tmp=Path(str(f)+'.part')
 res=subprocess.run(['curl','-sLf','-A','CubeAtlas-CV/1.0 academic image reconstruction','--max-time','17','-w','%{http_code}',url,'-o',str(tmp)],stdout=subprocess.PIPE)
 if res.stdout==b'429':
  with lock:last[0]=time.monotonic()+4
 if res.returncode==0:
  tmp.replace(f);return True
 return False
def download(url,f):
 if f.exists():return True
 try:
  if not get(url,f):return False
  with Image.open(f) as im:im.verify()
  f.with_suffix('.url').write_text(url);return True
 except Exception:
  f.unlink(missing_ok=True);return False
def width(url,n):
 return re.sub(r'/\d+px-','/'+str(n)+'px-',url.split('?')[0].replace('thumb.wikimedia','upload.wikimedia'))
def lead(s):
 i=str(s['id']);q=root/i;q.mkdir(exist_ok=True)
 url=c[i]['thumbnail']
 for w in (960,500,330):
  if download(width(url,w),q/'0.jpg'):return
 import shutil
 shutil.copy('continuum/atlas/shots/'+i+'.jpg',q/'0.jpg');(q/'0.url').write_text(url)
def views(s):
 i=str(s['id']);q=root/i;q.mkdir(exist_ok=True)
 page=q/'wiki.html'
 if not get('https://en.wikipedia.org/wiki/'+u.quote(names[int(i)-6],safe='_(),'),page):return
 images=BeautifulSoup(page.read_bytes(),'lxml').select('img[src]')
 possible=[]
 for im in images:
  url=im['src'].split('?')[0]
  if url.startswith('//'):url='https:'+url
  if '/wikipedia/commons/thumb/' not in url or not re.search(r'\.jpe?g$',url.lower()):continue
  key=u.unquote(url.split('/')[-2])
  if key==c[i]['file'] or key in [a[1] for a in possible]:continue
  if re.search(r'detail|interior|inside|floor|portrait|paint|ruin_map|plan_|drawing|section|statue_of|mosaic|tomb|entrance_to|map_|_map|_artwork|_diagram|sketch|engraving|stamp|_18[0-9]{2}|_19[01234][0-9]|doorway|painting|ceiling|panoram|relief|coin|window|interieur|wall_|bust_of',key,re.I):continue
  score=sum(2 for n in re.split('[^a-zA-Z]+',names[int(i)-6].lower()) if len(n)>3 and n in key.lower())+int(bool(re.search('view|aerial|exterior|front',key,re.I)))
  possible.append((score,key,url))
 for j,(_,key,url) in enumerate(sorted(possible,key=lambda a:-a[0])[:6],1):
  download(width(url,500),q/f'{j}.jpg')
 print(i,len(list(q.glob('*.jpg'))),flush=True)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(4) as pool:
  list(pool.map(lead,sites))
  print('lead images ready',flush=True)
  list(pool.map(views,sites))
