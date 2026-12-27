"""Populate the local model cache from the official Hugging Face repositories."""
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]/'.cube-local'
for folder, repo in [('dino','facebook/dinov2-small'), ('depth','depth-anything/Depth-Anything-V2-Small-hf')]:
    target = ROOT/folder
    target.mkdir(parents=True,exist_ok=True)
    for filename in ('config.json','preprocessor_config.json','model.safetensors'):
        dst = target/filename
        if dst.is_file() and dst.stat().st_size:
            continue
        tmp = dst.with_suffix('.download')
        with urlopen(f'https://huggingface.co/{repo}/resolve/main/{filename}',timeout=180) as src, tmp.open('wb') as f:
            shutil.copyfileobj(src,f)
        if filename.endswith('.json'):
            json.loads(tmp.read_text())
        else:
            from safetensors import safe_open
            with safe_open(tmp,framework='pt') as model:
                assert model.keys()
        tmp.replace(dst)
        print('Cached', repo, filename)
