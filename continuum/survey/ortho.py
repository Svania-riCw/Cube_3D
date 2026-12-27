from fetch import *
def image(row):
 k,_,loc,lat,lon,sz,*x=row
 if loc!='纽约':return
 r=float(sz)*.553*np.cosh(pyproj.Transformer.from_crs(4326,3857,always_xy=True).transform(float(lon),float(lat))[1]/6378137)
 a,b=pyproj.Transformer.from_crs(4326,3857,always_xy=True).transform(float(lon),float(lat))
 box=','.join(f'{v:.3f}' for v in [a-r,b-r,a+r,b+r])
 for name in ['Latest','NAIP_2019']:
  try:
   u=f'https://orthos.its.ny.gov/arcgis/rest/services/wms/{name}/MapServer/export?bbox={box}&bboxSR=3857&imageSR=3857&size=1024,1024&format=jpg&f=image'
   buf=request(u).content
   if buf[:2]!=b'\xff\xd8' or len(buf)<24000:print(k,name,buf[:30],len(buf));continue
   (d/(k+'.jpg')).write_bytes(buf)
   record=d/(k+'.json');data=json.loads(record.read_text());data['sources']=data['sources'][:1]+[u];record.write_text(json.dumps(data))
   print(name,k,len(buf));return
  except Exception as e:print(str(e)[:100])
with cf.ThreadPoolExecutor(3) as t:list(t.map(image,places))
