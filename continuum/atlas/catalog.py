from pathlib import Path
import os,json,sys,re,zipfile
from PIL import Image
from io import BytesIO
base=Path(__file__).parent
raw=Path(os.getenv('ARCHIVE_DIR','.cube-local/heritage/raw'))
photos=base/'shots'
d=Path(os.getenv('SURVEY_DIR','/tmp/pixel/laz/sets'))
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=1))
extra={'hain':('美国·约克',145),'poli':('日本·东京',44),'coff':('美国·布鲁克黑文',19),'xida':('中国·河北',81),'gyeo':('韩国·庆州',251),'bulg':('韩国·庆州',21),'kent':('美国·芒福德维尔',110),'shang':('中国·深圳',52),'sund':('新加坡',10),'biff':('韩国·釜山',652),'ali-':('土耳其·埃迪尔内',155)}
codes=['yuh','seli','cend','fulle','det','sri'];names=['Yuhuang','Selimiye','Cendere','Fullerton','Detroit','Mariamman']
sel=[204,1121,24,0,46,150]
catalog=read('postmark/sites.json')
for a in catalog:a.pop('t',None);a.update(shot=str(a['id']))
info=read(base/'crops.json')
skip=set(os.getenv('SKIP','bethesda stpatrick grandcentral unisphere pyramid Kentucky Sundial washington gard maison mont').split())
def attach(a,k,model,idx):
 f=read(('heritage/data/' if k in codes else str(base/'records')+'/')+k+'.json')
 a.update(kind='mvs',model=model,shot=k,views=f['mvs']['cameras'],points=f['points'])
 z=zipfile.ZipFile(raw/(f['name']+'.zip'))
 frames=json.loads(z.read(f['name']+'/transforms.json'))['frames']
 path=f['name']+'/images/'+Path(frames[idx]['file_path']).name
 a.update(sourcePhoto=path)
 im=Image.open(BytesIO(z.read(path)));im.thumbnail((520,390));im.convert('RGB').save(photos/(k+'.jpg'),quality=91)
for i,k in enumerate(codes):attach(catalog[i],k,names[i],sel[i])
for k,(town,idx) in extra.items():
 name=info[k]['name']
 if not Path(f'demo/CUBE_3D/{name}.glb').is_file() or name in skip:continue
 f=read(base/'records'/f'{k}.json')
 page=Path('/tmp/pixel/'+f['name']+'.html')
 if k in read(base/'coordinates.json'):lat,lon=read(base/'coordinates.json')[k]
 else:lat,lon=map(float,re.search(r'"latitude":([0-9.-]+),"longitude":([0-9.-]+)',page.read_text()).groups())
 a=dict(id=len(catalog),n=info[k]['label'],c=town,en=f['name'].replace('-',' ').title(),lat=lat,lon=lon,url='https://funes.world/entities/'+f['name'])
 attach(a,k,name,idx);catalog.append(a)
for row in Path('continuum/survey/places.tsv').read_text().splitlines():
 k,name,loc,lat,lon,sz,*old=row.split()
 if not Path(f'demo/CUBE_3D/{k}.glb').is_file() or k in skip:continue
 meta=read(base/'records'/f'{k}.json')
 if old:a=catalog[int(old[0])]
 else:
  link=dict(l.split() for l in Path('continuum/survey/titles.txt').read_text().splitlines())[k]
  a=dict(id=len(catalog),n=name,c=('美国·' if loc=='纽约' else '法国·')+loc,en=link.replace('_',' '),url='https://en.wikipedia.org/wiki/'+link,shot=k);catalog.append(a)
  if not (photos/(k+'.jpg')).exists():
   if not (photos/(k+'-aerial.jpg')).exists():
    im=Image.open(d/(k+'.jpg'));im.thumbnail((470,470));im.save(photos/(k+'-aerial.jpg'),quality=92)
   a.update(shot=k+'-aerial',aerial=True)
 a.update(kind='laser',model=k,lat=float(lat),lon=float(lon),points=meta['points'])
save(base/'catalog.json',catalog)
print('total, mvs, lidar, photo, ortho',len(catalog),sum(i.get('kind')=='mvs' for i in catalog),sum(i.get('kind')=='laser' for i in catalog),sum((photos/(i['shot']+'.jpg')).exists() for i in catalog),[i['model'] for i in catalog if i.get('aerial')])
