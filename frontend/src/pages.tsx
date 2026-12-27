import {portable} from './portable'
import pilotBenchmark from './pilot-benchmark.json'
import {useEffect,useRef,useState} from 'react'
import {Database,Download,Trash2,ArrowRight,Check,Mic,BookOpen} from 'lucide-react'
import {Plot} from '@plots'
import {api,Input,Player,type Clip,type T} from './audio'
export const names:Record<string,string>={dsp:'Harmonic synthesis · DSP',regen:'Hindi / English ASR + TTS',baseline:'CNN + BiLSTM',conformer:'Conformer',proposed:'WavLM + ECAPA + Conformer'}
export const experimentalNames:Record<string,string>={baseline_exp:'CNN + BiLSTM (synthetic pilot)',conformer_exp:'Conformer (synthetic pilot)',proposed_exp:'WavLM + ECAPA + Conformer (synthetic pilot)',baseline_residual_exp:'Residual CNN + BiLSTM (synthetic pilot)',conformer_residual_exp:'Residual Conformer (synthetic pilot)',proposed_residual_exp:'Residual WavLM + ECAPA + Conformer (synthetic pilot)'}
const localNames={...names,...experimentalNames}
export function Recorder({t}:{t:T}){
 const [id,speaker]=useState(localStorage.speaker||''),[index,next]=useState(0),[s,sentence]=useState<any>(),[a,normal]=useState<Clip>(),[b,whisper]=useState<Clip>()
 const [stats,set]=useState<any>(),[ok,agree]=useState(false),[cond,condition]=useState('quiet'),[msg,info]=useState(''),[busy,wait]=useState(false)
 useEffect(()=>{api('dataset/statistics?speaker='+id).then(v=>{set(v);if(id){const n=Array.from({length:v.total},(_,i)=>i).find(i=>!v.done.includes('HI'+String(i+1).padStart(4,'0')));next(n??0)}}).catch(e=>info(String(e)))},[id])
 useEffect(()=>{let active=true;sentence(null);api('dataset/sentence?index='+index).then(v=>{if(active)sentence(v)}).catch(e=>info(String(e)));return()=>{active=false}},[index])
 function move(i:number){normal(undefined);whisper(undefined);next(i%stats.total)}
 async function action(kind:string){
  wait(true);info('')
  try{
   if(kind==='join'){
    const r=await api('dataset/speaker',{consent:ok});speaker(r.speaker);localStorage.speaker=r.speaker;localStorage.swarIds=JSON.stringify([...known,r.speaker]);agree(false)
   }else if(kind==='save'){
    const r=await api('dataset/save-pair',{speaker:id,sentence:s.sentence_id,normal:a?.audio,whisper:b?.audio,condition:cond})
    set(r);move(index+1);info(t('Pair saved','जोड़ी सहेजी गई'))
   }else if(confirm(t('Delete this speaker and all their local pairs?','इस वक्ता की सभी जोड़ियाँ हटाएँ?'))){
    await api('dataset/speaker/'+id,undefined,'DELETE');localStorage.swarIds=JSON.stringify(known.filter(k=>k!==id));localStorage.removeItem('speaker');speaker('');move(0)
   }
  }catch(e){info(String(e))}finally{wait(false)}
 }
 const saved=stats?.done.includes(s?.sentence_id)
 const known=JSON.parse(localStorage.getItem('swarIds')||'[]') as string[]
 return <>
 <div className="row wrap"><div><h1>{t('Dataset studio','डेटासेट स्टूडियो')}</h1><p>{stats?.pairs??0} {t('pairs','जोड़ियाँ')} · {stats?.speakers??0} {t('speakers','वक्ता')} · {((stats?.seconds||0)/60).toFixed(1)} min</p></div>
 {stats?.pairs>0&&<div className="flex gap-2 flex-wrap">{['zip','csv','json'].map(f=><a key={f} className="btn" href={'/api/dataset/export?format='+f} download={'dataset.'+f}><Download/>{f.toUpperCase()}</a>)}<a className="btn primary" href="/api/dataset/export?format=training-json" download="SwarAI-private-paired-recordings-local.json"><Download/>Private training export</a></div>}</div>
 {stats?.pairs>0&&<p>For research training, export the private JSON only after every participant has consented, then use the documented private intake. Never publish recordings. Use a single complete export; do not mix duplicate takes across exports.</p>}
 {!id&&known.length>0&&<select aria-label="Return to speaker" defaultValue="" onChange={e=>{if(e.target.value){speaker(e.target.value);localStorage.speaker=e.target.value}}}><option value="">{t('Resume a local speaker','वक्ता चुनें')}</option>{known.map(k=><option key={k}>{k}</option>)}</select>}
 {!id?<section><h2><Database/>{t('Join the recording study','रिकॉर्डिंग अध्ययन में शामिल हों')}</h2>
 <p>{t('Read the same Hindi prompt twice. Save only your own voice with permission for local research. A voice can identify you. You can withdraw your local recordings below. Exports must be removed separately.','एक वाक्य दो बार बोलें। अपनी आवाज़ ही रिकॉर्ड करें। आपकी आवाज़ से आपकी पहचान हो सकती है। सहेजी गई रिकॉर्डिंग यहाँ हटा सकते हैं। निर्यात की गई प्रतियाँ अलग से हटाएँ।')}</p>
 <label><input type="checkbox" checked={ok} onChange={e=>agree(e.target.checked)}/>{t('I consent to storing my recordings locally for research and training.','मैं शोध और प्रशिक्षण के लिए अपनी रिकॉर्डिंग यहाँ सहेजने की अनुमति देता हूँ।')}</label>
 <button className="btn primary mt-5" disabled={!ok||busy} onClick={()=>action('join')}>{t('Create speaker ID','वक्ता आईडी बनाएँ')}<ArrowRight/></button></section>:
 <><section><div className="row wrap"><small>{id} · {stats?.done.length} / {stats?.total}</small>
 <select value={cond} onChange={e=>condition(e.target.value)}>{['quiet','indoor','outdoor','other'].map(v=><option key={v}>{v}</option>)}</select></div>
 <progress className="w-full" value={stats?.done.length||0} max={stats?.total||500}/>
 <h2 className="my-6 text-2xl" lang="hi">{s?.transcript}</h2>
 <div className="row"><span>{s?.sentence_id} {saved?'✓':''}</span><button className="link" disabled={busy||!stats} onClick={()=>move(index+1)}>{t('Next prompt','अगला वाक्य')}<ArrowRight/></button></div></section>
 <div className="columns"><section><h2><Mic/>{t('Normal voice','सामान्य आवाज़')}</h2><Input t={t} clip={a} change={normal}/></section>
 <section><h2><Mic/>{t('Whisper','फुसफुसाहट')}</h2><Input t={t} clip={b} change={whisper}/></section></div>
 <div className="row wrap"><button className="btn primary" disabled={busy||!a||!b||!s||saved} onClick={()=>action('save')}><Check/>{t('Save pair','जोड़ी सहेजें')}</button>
 <button className="link" onClick={()=>{speaker('');localStorage.removeItem('speaker');move(0)}}>{t('New speaker','नया वक्ता')}</button>
 <button className="link" onClick={()=>action('delete')}><Trash2/>{t('Withdraw recordings','रिकॉर्डिंग हटाएँ')}</button></div></>}
 {msg&&<p role="alert">{msg}</p>}</>
}
function Graph({clip,title,t}:{clip:Clip,title:string,t:T}){
 const [v,set]=useState<any>(),[err,error]=useState('')
 const canvas=useRef<HTMLCanvasElement>(null)
 useEffect(()=>{let here=true;set(null);api('audio/analyze',{audio:clip.audio}).then(r=>{if(here)set(r)}).catch(e=>error(String(e)));return()=>{here=false}},[clip])
 useEffect(()=>{if(!v)return
  const g=canvas.current!.getContext('2d')!
  v.mel.forEach((col:number[],i:number)=>col.forEach((z,j)=>{g.fillStyle='hsl('+(250+z*.54)+' 85% '+(5+z*.31)+'%)';g.fillRect(i,79-j,1,1)}))
 },[v])
 return <section><h2>{title}</h2><Player t={t} clip={clip}/>
 {v?<><p>Mel · 0–8 kHz · 80 dB</p><canvas ref={canvas} width={v.mel.length} height={80} className="w-full h-36"/>
 <p>{t('RMS energy','ऊर्जा')}</p><Plot data={v.rms}/><p>{t('Estimated F0 in Hz · 0 means uncertain','अनुमानित F0 · 0 अनिश्चित')}</p><Plot data={v.f0} color="#31bddc"/>
 <p>{t('Spectrum','स्पेक्ट्रम')} · dB · 0–8 kHz</p><Plot data={v.spectrum}/>
 <p>{t('Periodic frames','आवर्ती फ्रेम')} {Math.round(v.voiced*100)}% · {t('Clipped','क्लिपिंग')} {(v.clipped*100).toFixed(2)}%</p>
 <small>Centroid {v.centroid} Hz · Bandwidth {v.bandwidth} Hz · ZCR {v.zcr}</small>
 <details><summary>MFCC</summary>{v.mfcc.join(', ')}</details></>:<p>{err||'…'}</p>}</section>
}
export function Analysis({a,b,t}:{a?:Clip,b?:Clip,t:T}){
 const [ref,set]=useState<Clip>()
 return <><h1>{t('Audio analysis','ऑडियो विश्लेषण')}</h1><p>{t('Weak periodicity can indicate a whisper or noise. Pitch estimates are unreliable for whispers.','कम आवृत्ति नियमितता फुसफुसाहट या शोर के कारण हो सकती है। पिच का अनुमान अनिश्चित है।')}</p>
 <div className="columns">{a&&<Graph clip={a} title={t('Original','मूल')} t={t}/>}{b&&<Graph clip={b} title={t('Generated','निर्मित')} t={t}/>}
 {ref?<div><Graph clip={ref} title={t('Reference','संदर्भ')} t={t}/><button className="link" onClick={()=>set(undefined)}>{t('Remove','हटाएँ')}</button></div>:<section><h2>{t('Add a reference or test clip','संदर्भ या परीक्षण ऑडियो जोड़ें')}</h2><Input t={t} change={set}/></section>}</div></>
}
export function History({t,open}:{t:T,open:(a:Clip,b:Clip,r:any)=>void}){
 const [rows,set]=useState<any[]>([]),[q,search]=useState(''),[method,filter]=useState(''),[err,error]=useState('')
 function refresh(){api('history').then(set).catch(e=>error(String(e)))}
 useEffect(refresh,[])
 async function remove(list:any[]){
  if(!confirm(t('Delete selected recordings?','रिकॉर्डिंग हटाएँ?')))return
  try{for(const r of list)await api('history/'+r.id,undefined,'DELETE')}catch(e){error(String(e))}finally{refresh()}
 }
 async function load(r:any){
  if (portable) return
  try{const [a,b]=await Promise.all(['input','output'].map(async k=>{
   const file=await (await fetch('/api/audio/'+r.id+'?kind='+k)).blob()
   if(!file.size)throw Error('Recording missing')
   const raw=await new Promise<string>((resolve,reject)=>{const rd=new FileReader();rd.onload=()=>resolve(String(rd.result).split(',')[1]);rd.onerror=reject;rd.readAsDataURL(file)})
   
   const view=new DataView(await file.arrayBuffer()),rate=view.getUint32(24,true)
   return {audio:raw,name:k+'.wav',rate,seconds:(file.size-44)/(2*rate)}
  }));open(a,b,r)}catch(e){error(String(e))}
 }
 return <><h1>{t('Conversion history','पुराने रूपांतरण')}</h1><div className="row wrap">
 <input placeholder={t('Search transcripts','लिखित शब्द खोजें')} value={q} onChange={e=>search(e.target.value)}/>
 <select value={method} onChange={e=>filter(e.target.value)}><option value="">{t('All methods','सभी तरीके')}</option>{Object.entries(localNames).map(([k,v])=><option value={k} key={k}>{v}</option>)}</select>
 <button className="link" disabled={!rows.length} onClick={()=>remove(rows)}>{t('Clear all','सभी हटाएँ')}</button></div>
 {!rows.length&&<p>{t('No saved conversions. Enable history before converting to keep a copy.','अभी कोई रूपांतरण नहीं है। कॉपी रखने के लिए इतिहास चालू करें।')}</p>}
 {rows.filter(r=>(!method||method===r.method)&&r.transcript.includes(q)).map(r=><section key={r.id}><div className="row wrap"><b>{localNames[r.method]}</b><small>{new Date(r.created*1000).toLocaleString()} · {r.seconds} s</small>
 <button className="link" onClick={()=>load(r)}>{t('Compare','तुलना')}<ArrowRight/></button><button title="Delete" onClick={()=>remove([r])}><Trash2/></button></div>{r.transcript}</section>)}{err}</>
}
export function Models({t,status}:{t:T,status:any}){
 const [data,set]=useState<any[]>([])
 useEffect(()=>{Promise.all(['model/training-history','model/metrics','dataset/statistics'].map(p=>api(p))).then(set).catch(()=>set([]))},[])
 return <><BenchmarkSummary/><h1>{t('Model performance','मॉडल प्रदर्शन')}</h1><p>{status?.device} · {data[2]?.pairs??0} {t('recorded pairs','जोड़ियाँ')}</p>
 {Object.entries(localNames).map(([m,n])=><section key={m}><div className="row wrap"><h2>{n}</h2><span>{status?.models[m]?(m.endsWith('_exp')?'Local pilot · not real-whisper validated':t('Installed','उपलब्ध')):t('Weights required','वेट आवश्यक')}</span></div>
 {data[0]?.[m]&&['train','validation','lr','pitch','mel'].map(k=><div key={k}><p>{k}</p><Plot data={data[0][m].map((e:any)=>e[k])}/></div>)}
 {data[1]?.[m]?Object.entries(data[1][m]).filter(([k,v])=>k!=='Evaluation identity'&&(typeof v!=='object'||v===null)).map(([k,v])=><div className="row wrap" key={k}><span>{k}</span><b style={{overflowWrap:'anywhere'}}>{typeof v==='number'?(['WER','CER'].includes(k)?`${(v*100).toFixed(2)}%`:v.toFixed(Number.isInteger(v)?0:3)):String(v??'Not evaluated')}</b></div>):<small>{t('Not evaluated','मूल्यांकन बाकी है')}</small>}</section>)}</>
}
function BenchmarkSummary(){return <section><div className="row wrap"><div><div className="eyebrow">FROZEN SYNTHETIC TEST SET</div><h2><BookOpen/>Measured research comparison</h2></div><small className="pill warn">Not real-whisper validation</small></div><p>160 synthetic pairs; 31 held-out utterances from 13 unseen speakers. Lower WER is better; it is not an accuracy percentage.</p><div className="gpu-grid">{pilotBenchmark.map(m=><article className="gpu-card" key={m.key}><small>GPU residual · epoch {m.epoch}</small><h3>{m.name}</h3><div className="gpu-stats"><div><small>Word error rate</small><b>{(m.wer*100).toFixed(2)}%</b></div><small>vs {(m.oldWer*100).toFixed(2)}% previous</small></div><small>Character error: {(m.cer*100).toFixed(2)}%</small></article>)}</div><div className="bench-chart mt-5">{pilotBenchmark.map(m=><div className="bench-row" key={m.key}><span>{m.name}</span><div className="bench-track"><div className="bench-fill" style={{width:Math.min(100,m.wer*100)+'%'}}/></div><b>{(m.wer*100).toFixed(2)}%</b></div>)}</div><p className="review-tip">Speaker similarity proxies remain weak. Real recordings and blinded listening tests are required.</p><div className="row wrap"><a className="btn" target="_blank" rel="noopener noreferrer" href="https://github.com/shivamkr03-s/Convert-Whisper-to-Voice/blob/main/docs/ResearchResults.html">Benchmark graphs <ArrowRight/></a><a className="btn" target="_blank" rel="noopener noreferrer" href="https://github.com/shivamkr03-s/Convert-Whisper-to-Voice/blob/main/docs/Paper.tex">Paper draft <ArrowRight/></a></div></section>}
export function About({t}:{t:T}){
 return <><h1>{t('Research at SwarAI','SwarAI शोध')}</h1><BenchmarkSummary/><section><h2><BookOpen/>From Whispers to Words</h2>
 <p>{t('How much of a Hindi speaker’s pronunciation and identity can we retain when vocal fold vibration is missing? Our study compares supervised acoustic reconstruction with text regeneration.','फुसफुसाहट में स्वर तंत्रियों का कंपन नहीं होता। हमारा लक्ष्य हिंदी उच्चारण और वक्ता की पहचान को यथासंभव बनाए रखना है।')}</p>
 <h2>{t('Direct conversion','सीधा रूपांतरण')}</h2>
 <p>16 kHz → log-Mel / WavLM + optional ECAPA → CNN-BiLSTM / Conformer → predicted Mel → HiFi-GAN. Auxiliary F0 and voicing predictions contribute to the training objective; the vocoder consumes Mel.</p>
 <p>{t('Record consenting speakers in both modes, align frames and test with unseen speakers. Exact pitch, identity and emotion cannot be guaranteed.','दोनों तरह की रिकॉर्डिंग को मिलाकर प्रशिक्षण दें। नए वक्ताओं पर जाँच करें। सही पिच और पहचान की गारंटी नहीं है।')}</p>
 <p><strong>Evaluation note:</strong> WER and CER are error rates (lower is better); insertions can make them exceed 100%. A successful audio conversion or decreasing training loss does not prove intelligibility or speaker identity.</p>
 <p><strong>Training domain:</strong> licensed normal Hindi speech may be transformed into explicitly synthetic whisper inputs for pretraining. Synthetic checkpoints are separate local research pilots, not verified converters of real human whispers. Real held-out recordings are required for validated direct conversion. The hosted browser has no remote PyTorch GPU backend.</p>
 <h2>{t('Regeneration','पुनर्निर्माण')}</h2>
 <p>Faster-Whisper → हिंदी → MMS-TTS · CC BY-NC 4.0</p>
 <p>{t('This mode uses a synthetic voice. Transcription errors may change the words. The separate DSP experiment uses a pulse train and can sound robotic.','इस विकल्प में कृत्रिम आवाज़ है। पहचान में त्रुटि से शब्द बदल सकते हैं। DSP की आवाज़ रोबोट जैसी हो सकती है।')}</p>
 <div className="flex flex-wrap gap-4"><a href="https://arxiv.org/abs/2303.01639">WESPER</a><a href="https://arxiv.org/abs/2005.08100">Conformer</a><a href="https://arxiv.org/abs/2010.05646">HiFi-GAN</a></div>
 </section><small>SwarAI · Hindi speech research · React / FastAPI / PyTorch</small></>
}

