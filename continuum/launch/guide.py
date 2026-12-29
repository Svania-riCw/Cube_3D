"""Embed the project's own frames and the regenerated trace in a portable handout."""
import base64, json, os, re, subprocess
from pathlib import Path

out = Path(os.environ['MIRROR_WORK'])
ff = os.environ.get('FFMPEG','.cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2')
template = Path(__file__).with_name('guide.html').read_text()
seq = json.loads((out/'sequence.json').read_text())
events = seq['events']
assert events[0]['board'] == '?'*54 and events[-1]['done'] and seq['moves']==20
assert all(re.fullmatch(r'[URFDLB?]{54}', e['board']) for e in events)
template = template.replace('/*EVENTS*/[]',json.dumps(events)).replace('@@MOVES@@',' '.join(seq['solution']))
def still(m):
    frame = out/'frames'/('%04d.jpg'%round(float(m[1])*24))
    data = subprocess.check_output([ff,'-v','error','-threads','1','-i',str(frame),'-vf','scale=848:-2','-q:v','3','-frames:v','1','-f','image2pipe','-vcodec','mjpeg','-'])
    return 'data:image/jpeg;base64,'+base64.b64encode(data).decode()
doc = re.sub(r'@frame\(([\d.]+)\)',still,template)
assert '@frame' not in doc and '@@' not in doc
dest = out/'CUBE_CV_Guide.html'
tmp = dest.with_suffix('.tmp')
tmp.write_text(doc)
tmp.replace(dest)
print(dest, len(doc), 'bytes with', doc.count('data:image/'), 'film frames')
