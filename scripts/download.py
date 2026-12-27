"""Fetch public model repositories only. No audio leaves the machine."""
import argparse
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download, model_info

repos={
 'asr':'collabora/faster-whisper-small-hindi',
 'tts':'facebook/mms-tts-hin',
 'tts_en':'facebook/mms-tts-eng',
 'wavlm':'microsoft/wavlm-base-plus',
 'ecapa':'speechbrain/spkrec-ecapa-voxceleb',
 'hifigan':'speechbrain/tts-hifigan-ljspeech'
}
root=Path(os.getenv('SWAR_MODELS',Path(__file__).resolve().parents[1]/'models'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+',choices=sorted(repos))
    p.add_argument('--pinned',action='store_true',help='Use the verified research pilot component revisions.')
    args=p.parse_args()
    pins=json.loads((Path(__file__).resolve().parents[1]/'docs/public-model-revisions.json').read_text()) if args.pinned else {}
    for name in args.names:
        repo=repos[name]
        folder=root/name
        revision=pins.get(name)
        marker=folder/'.ready'
        if revision and marker.is_file():
            if marker.read_text().strip()!=revision:
                raise RuntimeError(f'{name}: existing model revision differs; preserve it and use a separate pilot folder.')
            if any(f.stat().st_size>100000 for f in folder.iterdir() if f.suffix in {'.bin','.safetensors','.ckpt'}):
                print(name,revision,'already present');continue
        info=model_info(repo,revision=revision)
        print(repo,info.sha,info.card_data.license if info.card_data else 'Check card')
        patterns=['*.json','*.txt','*.yaml','*.ckpt','*.md','LICENSE*','*.py']
        files={f.rfilename for f in info.siblings}
        patterns+=['model.safetensors' if 'model.safetensors' in files else '*.bin']
        snapshot_download(repo,revision=info.sha,local_dir=folder,allow_patterns=patterns)
        if not any(f.stat().st_size>100000 for f in folder.iterdir() if f.suffix in {'.bin','.safetensors','.ckpt'}):
            raise RuntimeError('No weights downloaded')
        (folder/'.ready').write_text(info.sha)
