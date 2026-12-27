"""Private synthetic-only Hindi ASR adaptation using a pinned base model.
Fine-tune acoustic encoder layers, select on frozen validation; test only baseline
and selected candidate. No uploads, browser deployment, or real-whisper claims.
"""
import argparse,csv,hashlib,json,random,time,unicodedata
from pathlib import Path
import numpy as np
import torch
from jiwer import wer,cer
from transformers import WhisperProcessor,WhisperForConditionalGeneration
from ml.audio import clean,decode
from ml.features import read_rows
from ml.speech_quality import condition_hindi_whisper

BASE_REVISION='d2ec6a0cc6f6c2412391f0ddf7e50dddaa1d7a34'
BASE_SHA='48b504ee7f79fae6d9e0bfd165831d2b6476b4e7018ce08d6e97399f344c2916'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def normalize_text(s):
    return ' '.join(''.join(c if unicodedata.category(c)[0] in 'LMN' or c.isspace() else ' ' for c in unicodedata.normalize('NFC',s).casefold()).split())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--base-data',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--learning-rate',type=float,default=5e-5)
    a=p.parse_args()
    data,base,modeldir,out=a.data.resolve(),a.base_data.resolve(),a.model.resolve(),a.output.resolve()
    if 'onedrive' in str(out).casefold() or out.exists():raise ValueError('Use fresh non-synced private run')
    if not torch.cuda.is_available():raise RuntimeError('Actual local CUDA required')
    if not 1<=a.epochs<=5:raise ValueError('Choose 1-5 pilot epochs')
    if not 1e-6<=a.learning_rate<=1e-4:raise ValueError('Learning rate outside pilot bounds')
    if sha(modeldir/'model.safetensors')!=BASE_SHA:raise ValueError('Model weights hash mismatch')
    signature=sha(data/'metadata.csv')
    provenance=json.loads((data/'provenance.json').read_text(encoding='utf8'))
    if provenance['expanded_sha256']!=signature or provenance['frozen_base_sha256']!=sha(base/'metadata.csv'):
        raise ValueError('Dataset provenance mismatch')
    orig={r['sentence_id']:r for r in csv.DictReader((base/'metadata.csv').open(encoding='utf8')) if r['split']!='train'}
    now={r['sentence_id']:r for r in csv.DictReader((data/'metadata.csv').open(encoding='utf8')) if r['split']!='train'}
    if orig!=now:raise ValueError('Frozen validation/test metadata changed')
    for r in orig.values():
        for k in ('whisper','normal'):
            x=(base/r[k]).resolve();y=(data/r[k]).resolve()
            if not x.is_relative_to(base) or not y.is_relative_to(data) or sha(x)!=sha(y):raise ValueError('Frozen audio changed')
    rows=read_rows(data,synthetic=True)
    splits={s:[r for r in rows if r['split']==s] for s in ('train','validation','test')}
    if [len(splits[s]) for s in ('train','validation','test')]!=[337,32,31]:raise ValueError('Unexpected split sizes')
    out.mkdir(parents=True,exist_ok=False)
    report={'domain':'synthetic-pseudowhisper','base_model':'collabora/whisper-base-hindi','base_revision':BASE_REVISION,'base_sha256':BASE_SHA,'dataset_sha256':signature,'device':torch.cuda.get_device_name(0),'split_counts':{k:len(v) for k,v in splits.items()},'split_speakers':{k:len({r['speaker'] for r in v}) for k,v in splits.items()},'history':[],'selected':'incumbent','completed':False}
    def write():
        t=out/'report.tmp';t.write_text(json.dumps(report,indent=2),encoding='utf8');t.replace(out/'report.json')
    write()
    random.seed(27);np.random.seed(27);torch.manual_seed(27);torch.set_num_threads(4)
    processor=WhisperProcessor.from_pretrained(str(modeldir),local_files_only=True)
    processor.tokenizer.set_prefix_tokens(language='hi',task='transcribe',predict_timestamps=False)
    model=WhisperForConditionalGeneration.from_pretrained(str(modeldir),local_files_only=True,use_safetensors=True,attn_implementation='sdpa').to('cuda')
    def audio_features(r,kind='whisper'):
        x=clean(decode(Path(r[kind]).read_bytes()),False,trim=False)
        x=condition_hindi_whisper(x)
        return processor.feature_extractor(x,sampling_rate=16000,return_tensors='pt').input_features
    def labels(r):
        ids=processor.tokenizer(unicodedata.normalize('NFC',r['transcript'].strip()),return_tensors='pt').input_ids
        if ids[0,0].item()==model.config.decoder_start_token_id:ids=ids[:,1:]
        return ids
    def evaluate(split,tag):
        model.eval();t=time.monotonic();refs=[];hyp=[]
        with torch.inference_mode():
            for r in splits[split]:
                features=audio_features(r).to('cuda')
                with torch.autocast('cuda',dtype=torch.float16):
                    ids=model.generate(input_features=features,language='hi',task='transcribe',return_timestamps=False,num_beams=4,max_new_tokens=110)
                refs.append(normalize_text(r['transcript']));hyp.append(normalize_text(processor.tokenizer.batch_decode(ids,skip_special_tokens=True)[0]))
        m={'WER':wer(refs,hyp),'CER':cer(refs,hyp),'seconds':round(time.monotonic()-t,2),'utterances':len(refs)}
        print('ASR',split,tag,json.dumps(m),flush=True);return m
    report['baseline_validation']=evaluate('validation','incumbent')
    best=(report['baseline_validation']['WER'],report['baseline_validation']['CER']);write()
    # Freeze language decoder and lower acoustic extractor. Adapt only final two encoder layers + norm.
    for param in model.parameters():param.requires_grad_(False)
    for block in list(model.model.encoder.layers)[-2:]+[model.model.encoder.layer_norm]:
        for param in block.parameters():param.requires_grad_(True)
    trainable=[p for p in model.parameters() if p.requires_grad]
    report['trainable_parameters']=sum(p.numel() for p in trainable);report['learning_rate']=a.learning_rate;write()
    optimizer=torch.optim.AdamW(trainable,lr=a.learning_rate,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda')
    model.config.use_cache=False
    for e in range(1,a.epochs+1):
        model.train();order=list(splits['train']);random.Random(27+e).shuffle(order)
        mean=[];t=time.monotonic();optimizer.zero_grad(set_to_none=True)
        for i,r in enumerate(order):
            # Small normal speech replay reduces catastrophic forgetting on the licensed source.
            kind='normal' if (i+e)%5==0 else 'whisper'
            features=audio_features(r,kind).to('cuda');label=labels(r).to('cuda')
            group=min(8,len(order)-(i//8)*8)
            with torch.autocast('cuda',dtype=torch.float16):
                loss=model(input_features=features,labels=label,use_cache=False).loss
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            scaler.scale(loss/group).backward();mean.append(float(loss.item()))
            if (i+1)%8==0 or i+1==len(order):
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(trainable,1.)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
            if (i+1)%50==0:print('TRAIN',e,i+1,'/',len(order),'loss',round(float(np.mean(mean)),4),flush=True)
        row={'epoch':e,'train_loss':float(np.mean(mean)),'train_seconds':round(time.monotonic()-t,2)}
        row['validation']=evaluate('validation',str(e))
        report['history'].append(row)
        current=(row['validation']['WER'],row['validation']['CER'])
        if current<best:
            best=current;report['selected']=e
            # Unique checkpoint directories avoid corrupting a former candidate.
            checkpoint=out/('epoch-'+str(e));checkpoint.mkdir()
            model.config.use_cache=True
            model.save_pretrained(checkpoint,safe_serialization=True)
            processor.save_pretrained(checkpoint)
            model.config.use_cache=False
        write()
    if report['selected']!='incumbent':
        chosen=out/('epoch-'+str(report['selected']))
        # Evaluate incumbent and candidate once on unchanged held-out test after selection.
        del model,optimizer,trainable;torch.cuda.empty_cache()
        model=WhisperForConditionalGeneration.from_pretrained(str(modeldir),local_files_only=True,use_safetensors=True,attn_implementation='sdpa').to('cuda')
        report['baseline_test']=evaluate('test','incumbent');write()
        del model;torch.cuda.empty_cache()
        model=WhisperForConditionalGeneration.from_pretrained(str(chosen),local_files_only=True,use_safetensors=True,attn_implementation='sdpa').to('cuda')
        report['selected_test']=evaluate('test','candidate')
        report['selected_checkpoint_sha256']=sha(chosen/'model.safetensors')
    report['completed']=True;write()
    print('ASR_ADAPTATION_COMPLETE',json.dumps(report),flush=True)
if __name__=='__main__':main()
