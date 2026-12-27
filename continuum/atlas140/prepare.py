from pathlib import Path
import json,sys,shutil,os
from photos import width,download,root,cf
out=Path('.cube-local/atlas140/input')
views=json.load(open('continuum/atlas140/views.json'))
def prepare(item):
 i,selection=item;q=root/i
 files=[k for k in selection if (q/(k+'.jpg')).exists()]
 assert files and files[0]==selection[0],item
 dest=out/i;dest.mkdir(exist_ok=True,parents=True)
 urls=[]
 for j,k in enumerate(files):
  url=(q/(k+'.url')).read_text()
  if j==0 and k!='0' and download(width(url,960),q/'lead.jpg'):
   key='lead';url=width(url,960)
  else:key=k
  shutil.copyfile(q/(key+'.jpg'),dest/(k+'.jpg'))
  urls.append(url)
 info=dict(files=files,urls=urls)
 (dest/'index.json').write_text(json.dumps(info))
 print(i,files,flush=True)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(4) as e:list(e.map(prepare,views.items()))
