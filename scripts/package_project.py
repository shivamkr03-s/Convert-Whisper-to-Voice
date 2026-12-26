from pathlib import Path
import zipfile
import json
import ast

root=Path(__file__).resolve().parents[1]
licenses=[]
for name in ('react','react-dom','scheduler','framer-motion','motion-dom','motion-utils','lucide-react','tailwindcss'):
    folder=root/'frontend/node_modules'/name
    file=next(folder.glob('LICENSE*'),None)
    if file:
        licenses.append(name+'\n'+file.read_text(encoding='utf8'))
if licenses:
    (root/'THIRD_PARTY.txt').write_text('\n\n'.join(licenses),encoding='utf8')
allowed=['backend','docs','ml','scripts','tests','sample_audio','frontend/src','frontend/preview']
files=[p for p in root.iterdir() if p.is_file() and p.suffix not in ('.zip','.db','.wav') and p.name!='.env']
files+=list(p for p in (root/'frontend').iterdir() if p.is_file() and p.name!='package-lock.lite.json')
files+=[root/'dataset/sentences.csv']
files+=[p for sub in allowed for p in (root/sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pt','.ckpt')]
with zipfile.ZipFile(root/'SwarAI.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(files):
        if p.suffix=='.py':
            ast.parse(p.read_text(encoding='utf-8-sig'))
        if p.suffix in ('.ipynb','.json'):
            json.loads(p.read_text(encoding='utf-8-sig'))
        z.write(p,'SwarAI/'+p.relative_to(root).as_posix())
with zipfile.ZipFile(root/'SwarAI.zip') as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(set(z.namelist()))
    print(len(z.namelist()),'files', (root/'SwarAI.zip').stat().st_size,'bytes')
