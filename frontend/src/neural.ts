import {durationWarning,matchDuration,durationMismatch,durationMatchWarning,languageRuns,joinSpeechParts,suspiciousTranscript,synthesisBudgetWarning} from './speech-quality'
type Progress=(stage:string)=>void
export function decodeWav(base64:string){
 const b=Uint8Array.from(atob(base64),c=>c.charCodeAt(0)),d=new DataView(b.buffer)
 if(b.length<46||d.getUint16(22,true)!==1||d.getUint32(24,true)!==16000||d.getUint16(34,true)!==16)throw Error('Expected a 16 kHz mono WAV')
 const n=(b.length-44)>>1,x=new Float32Array(n)
 let peak=0,rms=0
 for(let i=0;i<n;i++){const v=d.getInt16(44+2*i,true)/32768;x[i]=v;peak=Math.max(peak,Math.abs(v));rms+=v*v}
 if(peak<.002||Math.sqrt(rms/n)<.00015)throw Error('Recording is too quiet. Move closer to the microphone.')
 const gain=Math.min(12,.85/peak)
 for(let i=0;i<n;i++)x[i]*=gain
 return x
}
export function encodeWav(x:Float32Array,rate:number){
 if(!x.length||!Number.isFinite(rate)||rate<8000||rate>48000)throw Error('No valid generated waveform')
 let peak=0
 for(const v of x){if(!Number.isFinite(v))throw Error('Invalid generated audio');peak=Math.max(peak,Math.abs(v))}
 if(peak<.0001)throw Error('Generated audio is silent')
 const bytes=new Uint8Array(44+x.length*2),d=new DataView(bytes.buffer)
 const word=(i:number,s:string)=>[...s].forEach((c,j)=>d.setUint8(i+j,c.charCodeAt(0)))
 word(0,'RIFF');word(8,'WAVEfmt ');word(36,'data')
 for(const [i,v] of [[4,bytes.length-8],[16,16],[24,rate],[28,rate*2],[40,x.length*2]])d.setUint32(i,v,true)
 for(const [i,v] of [[20,1],[22,1],[32,2],[34,16]])d.setUint16(i,v,true)
 const gain=Math.min(4,.95/peak)
 for(let i=0;i<x.length;i++)d.setInt16(44+i*2,Math.round(Math.max(-1,Math.min(1,x[i]*gain))*32767),true)
 let out=''
 for(let i=0;i<bytes.length;i+=16384)out+=String.fromCharCode(...bytes.subarray(i,i+16384))
 return btoa(out)
}
function runWorker(worker:Worker,data:any,progress:Progress,transfer:Transferable[]=[],keep=false):Promise<any>{
 return new Promise((resolve,reject)=>{
  const timer=setTimeout(()=>finish(new Error('Neural model timed out. Check your connection and retry.')),15*60*1000)
  function finish(error?:Error,result?:any){clearTimeout(timer);worker.onmessage=null;worker.onerror=null;if(error||!keep)worker.terminate();error?reject(error):resolve(result)}
  worker.onmessage=({data:m})=>{if(m.error)finish(new Error(m.error));else if(m.done)finish(undefined,m);else if(m.stage)progress(m.stage)}
  worker.onerror=e=>finish(new Error(e.message||'Neural worker failed'))
  worker.postMessage(data,transfer)
 })
}
type Warmup={worker:Worker,promise:Promise<boolean>,listeners:Set<Progress>,idle?:ReturnType<typeof setTimeout>}
const warmups=new Map<string,Warmup>()
function makeWorker(){return new Worker(new URL('./neural-worker.ts',import.meta.url),{type:'module'})}
function warm(task:'prepare-asr'|'prepare-voice',language:'hi'|'en',progress:Progress){
 const key=task+':'+language
 let entry=warmups.get(key)
 if(entry){entry.listeners.add(progress);return entry.promise}
 const worker=makeWorker(),listeners=new Set<Progress>([progress])
 const promise=runWorker(worker,{task,language},stage=>listeners.forEach(fn=>fn(stage)),[],true).then(()=>true).catch(()=>false)
 entry={worker,promise,listeners};warmups.set(key,entry)
 const saved=entry
 void promise.then(ok=>{
  listeners.clear()
  if(warmups.get(key)!==saved)return
  if(!ok){warmups.delete(key);return}
  // Keep the initialized worker briefly to avoid loading the same model twice.
  saved.idle=setTimeout(()=>{if(warmups.get(key)===saved){saved.worker.terminate();warmups.delete(key)}},150000)
 })
 return promise
}
async function execute(data:any,progress:Progress,transfer:Transferable[]=[]):Promise<any>{
 const key=(data.task==='asr'?'prepare-asr':'prepare-voice')+':'+data.language
 const prepared=warmups.get(key)
 if(prepared){
  progress('Finishing automatic model preparation')
  const ok=await prepared.promise
  if(ok&&warmups.get(key)===prepared){clearTimeout(prepared.idle);warmups.delete(key);return runWorker(prepared.worker,data,progress,transfer)}
 }
 return runWorker(makeWorker(),data,progress,transfer)
}
export function prepareSpeech(language:'hi'|'en',progress:Progress){return warm('prepare-asr',language,progress)}
export function prepareVoice(language:'hi'|'en',progress:Progress){return warm('prepare-voice',language,progress)}
export async function regenerate(audio:string|undefined,language:'hi'|'en',corrected:string|undefined,progress:Progress,onTranscript?:(text:string)=>void,careful=true,reviewOnly=false,keepDuration=true){
 const start=performance.now()
 let transcript=corrected?.trim()||'',warning='',inputSeconds=audio?(atob(audio).length-44)/32000:0
 if(!transcript){
  if(!audio)throw Error('Record or upload a whisper first.')
  const samples=decodeWav(audio)
  progress('Loading speech recognizer (first use downloads model)')
  const result=await execute({task:'asr',samples,language,careful},progress,[samples.buffer])
  transcript=String(result.text||'').trim()
  if(!transcript)throw Error('No speech recognized. Try a clearer whisper.')
  if(result.missing?.length)warning='No words recognized in part(s): '+result.missing.join(', ')+'. Review the text before generating voice.'
 }
 onTranscript?.(transcript)
 warning=warning||(!corrected?suspiciousTranscript(transcript):'')||synthesisBudgetWarning(transcript,reviewOnly)
 if(reviewOnly||warning)return {stage:'Done',transcript,warning,seconds:(performance.now()-start)/1000}
 if(/[\u0600-\u06ff]/u.test(transcript)||!/[A-Za-z\u0900-\u097f]/u.test(transcript))throw Error('Recognition produced text in an unsupported script. Edit the transcript in Devanagari and select Generate from transcript.')
 progress('Loading neural voice (first use downloads model)')
 const runs=languageRuns(transcript,language),parts:Float32Array[]=new Array(runs.length)
 let rate=0
 // One worker per language releases memory after all its runs, then reconstruct
 // the original order. The bilingual voices differ; words aren't discarded.
 for(const lang of ['hi','en'] as const){
  const ids=runs.map((r,i)=>r.language===lang?i:-1).filter(i=>i>=0)
  if(!ids.length)continue
  const batch=await execute({task:'tts',texts:ids.map(i=>runs[i].text),language:lang},progress)
  if(rate&&rate!==batch.rate)throw Error('Bilingual voice model sample rates differ')
  rate=batch.rate
  ids.forEach((id,j)=>parts[id]=batch.audioParts[j])
 }
 const result={audio:joinSpeechParts(parts,rate),rate}
 const rawSeconds=result.audio.length/result.rate
 const mismatch=durationMismatch(inputSeconds,rawSeconds)
 // A large automatic word-count/tempo discrepancy can be hallucinated repetition
 // or omitted speech. Do not mask that by forcing the duration.
 if(mismatch&&!corrected&&keepDuration)return {stage:'Done',transcript,warning:mismatch+' Use Generate from transcript after reviewing.',seconds:(performance.now()-start)/1000}
 const audioOut=keepDuration?matchDuration(result.audio,result.rate,inputSeconds):result.audio
 const bilingual=runs.some(r=>r.language!==language)?'Mixed Hindi-English text uses two neural voices. For a consistent Hindi synthesis voice, use Devanagari spellings of English words; this is not original-speaker reconstruction. ':''
 const paceNote=keepDuration?durationMatchWarning(inputSeconds,rawSeconds):mismatch

 return {stage:'Done',output:encodeWav(audioOut,result.rate),rate:result.rate,seconds:(performance.now()-start)/1000,transcript,warning:bilingual+(paceNote||'')}
}
