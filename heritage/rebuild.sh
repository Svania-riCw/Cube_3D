#!/usr/bin/env bash
# Run from the project root. Set ARCHIVE_DIR to a scratch directory with the six archives.
set -euo pipefail
export ARCHIVE_DIR=${ARCHIVE_DIR:-$PWD/.cube-local/heritage/raw}
export CLOUD_ROOT=${CLOUD_ROOT:-$PWD/.cube-local/heritage/clouds}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
mkdir -p "$ARCHIVE_DIR" "$CLOUD_ROOT"
case "${1:-help}" in
 fetch)
  python heritage/fetch.py $(python -c 'import json
for s in "yuh seli cend fulle det sri".split(): print(json.load(open("heritage/data/"+s+".json"))["name"])')
  ;;
 stereo)
  while read -r id size samples; do
   slug=$(python -c 'import json,sys;print(json.load(open("heritage/data/"+sys.argv[1]+".json"))["name"])' "$id")
   python -u heritage/stereo.py "$ARCHIVE_DIR/$slug.zip" "$CLOUD_ROOT/$slug" --size "$size" --samples "$samples" --selection "heritage/data/${id}_views.json" --gpus "${GPUS:-0,1,2,3,4,5,6,7}"
  done <<'SITES'
yuh 1120 7
seli 1152 7
cend 1152 8
fulle 1104 7
det 1120 7
sri 1120 7
SITES
  ;;
 mesh)
  g++ -O3 -std=c++17 -shared -fPIC heritage/bake.cpp -o "$ARCHIVE_DIR/bake.so"
  for id in yuh seli cend fulle det sri; do
   for cmd in model atlas preview cut points holdout; do
    python -u "heritage/$cmd.py" "$id"
   done
  done
  python heritage/assets.py
  python - <<'PY'
from pathlib import Path
import json,os,zipfile,shutil
v=Path('heritage/data')
c=json.loads((v/'capture.json').read_text())
a=Path(os.environ['ARCHIVE_DIR'])
with zipfile.ZipFile(a/(c['source']+'.zip')) as z:
 for i,n in enumerate(c['file_order']):
  (v/f'view{i}.jpg').write_bytes(z.read(c['source']+'/images/'+n))
for s,name in zip('yuh seli cend fulle det sri'.split(),'Yuhuang Selimiye Cendere Fullerton Detroit Mariamman'.split()):
 p=Path('demo/Heritage_Evidence')
 p.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(a/(s+'held.jpg'),p/(name+'.jpg'))
PY
  ;;
 *) echo "Usage: bash heritage/rebuild.sh fetch|stereo|mesh" >&2;exit 2;;
esac
