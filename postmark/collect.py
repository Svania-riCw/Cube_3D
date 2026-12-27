"""Rebuild local catalogue from UNESCO Datahub whc001 and FUNES entity metadata."""
import json,sys,re
from pathlib import Path
p=Path(sys.argv[1])
out=Path(__file__).resolve().parent
raw={a['id_no']:a for a in json.loads((p/'compact').read_text())}
meta=json.loads((p/'real.json').read_text())
rows=[]
for i,line in enumerate((p/'ch').read_text().splitlines()):
 key,name,region,msg=line.split(' ',3)
 if i<6:
  x=next(e for e in meta if e['entitySlug'].startswith(key))
  lat,lng=map(float,re.search(r'"latitude":([0-9.-]+),"longitude":([0-9.-]+)',(p/key).read_text()).groups())
  en,url=x['name'],x['entityUrl']
 else:
  sid,_,match=key.partition(':')
  item=raw[sid]
  x=next(t for t in json.loads(item['components_list']) if match in t['name'])
  lat,lng=x['latitude'],x['longitude']
  en=x['name']
  url='https://whc.unesco.org/en/list/'+sid+'/'
 rows.append(dict(id=i,n=name,c=region,t=msg,en=en,lat=round(lat,6),lon=round(lng,6),url=url))
assert len(set(x['n'] for x in rows))==len(rows)==100
(out/'sites.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))
land=[]
for x in json.loads((p/'base').read_text())['features']:
 g=x['geometry']
 for polygon in ([g['coordinates']] if g['type']=='Polygon' else g['coordinates']):
  if max(y for x,y in polygon[0])<-60:continue
  land.append([[round(x,3),round(y,3)] for x,y in polygon[0]])
(out/'land.json').write_text(json.dumps(land,separators=(',',':')))
