import {recognitionInput} from './recognition-input'
import {SingleModelSession} from './worker-session'
import {forVoice,unsupportedSpeech,matchDuration,durationMismatch,durationMatchWarning,languageRuns,joinSpeechParts,suspiciousTranscript,synthesisBudgetWarning} from './speech-quality'
type Progress=(stage:string)=>void
export function decodeWav(base64:string){
 const b=Uint8Array.from(atob(base64),c=>c.charCodeAt(0)),d=new DataView(b.buffer)
 if(b.length<46||d.getUint16(22,true)!==1||d.getUint32(24,true)!==16000||d.getUint16(34,true)!==16)throw Error('Expected a 16 kHz mono WAV')
 const n=(b.length-44)>>1,x=new Float32Array(n)
 for(let i=0;i<n;i++)x[i]=d.getInt16(44+2*i,true)/32768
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
const aborters=new WeakMap<Worker,()=>void>()
export function cancelSpeech(){session.cancel(worker=>aborters.get(worker)?.())}
function runWorker(worker:Worker,data:any,progress:Progress,transfer:Transferable[]=[],keep=false):Promise<any>{
 return new Promise((resolve,reject)=>{
  const timer=setTimeout(()=>finish(new Error('Neural model timed out. Check your connection and retry.')),15*60*1000)
  let stalled:ReturnType<typeof setTimeout>|undefined
  function track(stage:string){
   clearTimeout(stalled)
   if(/Downloading|Loading neural voice file/.test(stage)){
    stalled=setTimeout(()=>finish(new Error('Download stopped progressing. Check the connection, then retry or use Instant enhancement.')),90000)
   }
   progress(stage)
  }
  function finish(error?:Error,result?:any){clearTimeout(stalled);aborters.delete(worker);clearTimeout(timer);worker.onmessage=null;worker.onerror=null;if(error||!keep)worker.terminate();error?reject(error):resolve(result)}
  aborters.set(worker,()=>finish(new Error('Cancelled')))
  worker.onmessage=({data:m})=>{if(m.error)finish(new Error(m.error));else if(m.done)finish(undefined,m);else if(m.stage)track(m.stage)}
  worker.onerror=e=>finish(new Error(e.message||'Neural worker failed'))
  worker.postMessage(data,transfer)
 })
}
function makeWorker(){return new Worker(new URL('./neural-worker.ts',import.meta.url),{type:'module'})}
const session=new SingleModelSession(makeWorker,(worker,data,progress,transfer)=>runWorker(worker,data,progress,transfer,true))
function warm(task:'prepare-asr'|'prepare-voice',language:'hi'|'en',progress:Progress,small=false){
 return session.prepare(task+':'+language+(small?'-small':''),{task,language,small},progress)
}
async function execute(data:any,progress:Progress,transfer:Transferable[]=[]):Promise<any>{
 const key=(data.task==='asr'?'prepare-asr':'prepare-voice')+':'+data.language+(data.small?'-small':'')
 return session.execute(key,data,progress,transfer)
}
export function prepareSpeech(language:'hi'|'en',progress:Progress,small=false){return warm('prepare-asr',language,progress,small&&language==='hi')}
export function prepareVoice(language:'hi'|'en',progress:Progress){return warm('prepare-voice',language,progress)}
export async function regenerate(audio:string|undefined,language:'hi'|'en',corrected:string|undefined,progress:Progress,onTranscript?:(text:string)=>void,careful=true,reviewOnly=false,keepDuration=false,compare=false,small=false,recheck=false){
 const start=performance.now()
 let transcript=corrected?.trim()||'',warning='',alternative='',inputSeconds=audio?(atob(audio).length-44)/32000:0
 if(!transcript){
  if(!audio)throw Error('Record or upload a whisper first.')
  const {samples,reason,humHz}=recognitionInput(decodeWav(audio))
  if(reason)throw Error(reason)
  // Lift quiet speech only after checking the original noise level.
  let peak=0
  for(const v of samples)peak=Math.max(peak,Math.abs(v))
  if(peak<.05){
   const gain=Math.min(12,.05/peak)
   for(let i=0;i<samples.length;i++)samples[i]*=gain
  }
  progress((humHz?'Reduced '+humHz+' Hz hum. ':'')+'Loading speech recognizer (first use downloads model)')
  const result=await execute({task:'asr',samples,language,careful,compare,recheck,small:small&&language==='hi'},progress,[samples.buffer])
  transcript=String(result.text||'').trim()
  if(!transcript)throw Error('No speech recognized. Try a clearer whisper.')
  alternative=String(result.alternative||'')
  warning=String(result.warning||'')
  if(result.missing?.length)warning='No words recognized in part(s): '+result.missing.join(', ')+'. Review the text before generating voice.'
 }
 onTranscript?.(transcript)
 warning=warning||(!corrected?suspiciousTranscript(transcript):'')||synthesisBudgetWarning(transcript,reviewOnly)
 if(reviewOnly||warning)return {stage:'Done',transcript,warning,alternative,seconds:(performance.now()-start)/1000}
 if(!/[A-Za-zअ-ह0-9०-९]/u.test(transcript)||unsupportedSpeech(transcript))throw Error('Use Devanagari Hindi or English text. Edit the transcript before generating.')
 progress('Loading neural voice (first use downloads model)')
 const runs=languageRuns(transcript.normalize('NFC'),language).map(r=>({...r,text:forVoice(r.text,r.language)})),parts:Float32Array[]=new Array(runs.length)
 if(runs.length>100||runs.reduce((n,r)=>n+r.text.length,0)>4000)
  throw Error('Expanded speech exceeds the interactive limit. Split the text into shorter sections.')
 let rate=0
 // Only one model is resident; switching languages releases the previous worker, then reconstruct
 // the original order. The bilingual voices differ; words aren't discarded.
 for(const lang of ['hi','en'] as const){
  const ids=runs.map((r,i)=>r.language===lang?i:-1).filter(i=>i>=0)
  if(!ids.length)continue
  const batch=await execute({task:'tts',texts:ids.map(i=>runs[i].text),language:lang},progress)
  if(rate&&rate!==batch.rate)throw Error('Bilingual voice model sample rates differ')
  rate=batch.rate
  ids.forEach((id,j)=>parts[id]=batch.audioParts[j])
 }
 const result={audio:parts.length===1?parts[0]:joinSpeechParts(parts,rate),rate}
 const rawSeconds=result.audio.length/result.rate
 const mismatch=durationMismatch(inputSeconds,rawSeconds)
 // A large automatic word-count/tempo discrepancy can be hallucinated repetition
 // or omitted speech. Do not mask that by forcing the duration.
 if(mismatch&&!corrected)return {stage:'Done',transcript,warning:mismatch+' Use Generate from transcript after reviewing.',seconds:(performance.now()-start)/1000}
 const extreme=keepDuration&&inputSeconds>0&&(rawSeconds/inputSeconds>1.35||rawSeconds/inputSeconds<.75)
 const audioOut=keepDuration&&!extreme?matchDuration(result.audio,result.rate,inputSeconds):result.audio
 const bilingual=runs.some(r=>r.language!==runs[0].language)?'Mixed Hindi-English text uses two neural voices. For a consistent Hindi synthesis voice, use Devanagari spellings of English words; this is not original-speaker reconstruction. ':''
 const paceNote=extreme?'Kept natural pace because matching this duration would distort the voice.':keepDuration?durationMatchWarning(inputSeconds,rawSeconds):mismatch

 return {stage:'Done',output:encodeWav(audioOut,result.rate),rate:result.rate,seconds:(performance.now()-start)/1000,transcript,warning:bilingual+(paceNote||'')}
}
