"""One-way distances from estimated ETH3D points to the original laser returns."""
from cloud import *
from scipy.spatial import cKDTree
import xml.etree.ElementTree as ET
raw=D/'ref/courtyard/dslr_scan_eval'
def xyz(p):
 a=PlyData.read(p)['vertex']
 return np.stack([a[k] for k in 'xyz'],1).astype(float)
est=xyz(N/'courtyard/fused.ply')
g=np.full(len(est),np.inf)
counts=[]
for m in ET.parse(raw/'scan_alignment.mlp').iter('MLMesh'):
 mat=np.fromstring(m.find('MLMatrix44').text,sep=' ').reshape(4,4)
 scan=xyz(raw/m.attrib['filename'])
 counts.append(len(scan))
 print('measured',len(scan),flush=True)
 index=cKDTree(scan,balanced_tree=False)
 # Use the supplied rigid transform, without fitting to our reconstruction.
 d,_=index.query((est-mat[:3,3])@mat[:3,:3],workers=5,distance_upper_bound=1.)
 g=np.minimum(g,d)
 del index,scan
res=dict(views=38,samples=len(est),laser_counts=counts,percentiles_mm={str(i):round(float(np.percentile(g,i)*1000),2) for i in [10,25,50,75,90]},within_mm={str(i):float(np.mean(g<=i/1000)) for i in [5,10,20,50,100]})
print(res)
Path('heritage/data/eth3d.json').write_text(json.dumps(res,indent=2,allow_nan=False))
