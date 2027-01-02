// Private, pause-aware recognition. No samples are discarded or transmitted.
export const RATE=16000
type Span={start:number,end:number}
export function planSpeechChunks(x:Float32Array,careful=true,maxPasses=5):Span[]{
 if(!careful||x.length<4*RATE)return [{start:0,end:x.length}]
 const hop=320,frames:number[]=[]
 for(let i=0;i<x.length;i+=hop){
  let power=0;const n=Math.min(hop,x.length-i)
  for(let j=0;j<n;j++)power+=x[i+j]**2
  frames.push(Math.sqrt(power/n))
 }
 const sorted=[...frames].sort((a,b)=>a-b),p90=sorted[Math.floor(.9*(sorted.length-1))],floor=sorted[Math.floor(.15*(sorted.length-1))]
 if(p90<.00015)return [{start:0,end:x.length}]
 // Relative threshold plus noise floor; capped so quiet whisper syllables are not discarded.
 const threshold=Math.max(.00006,Math.min(p90*.22,Math.max(p90*.055,floor*2.2)))
 const pauses:number[]=[]
 for(let i=0;i<frames.length;){
  if(frames[i]>threshold){i++;continue}
  const start=i
  while(i<frames.length&&frames[i]<=threshold)i++
  if(i-start>=12&&start>0&&i<frames.length)pauses.push(Math.round((i+start)*hop/2))
 }
 // Only split in sustained pauses, with sufficient context on both sides. Bound
 // the number of decoder passes to keep short interactive recordings responsive.
 const cuts:number[]=[0]
 for(const at of pauses){
  if(cuts.length>=Math.max(1,maxPasses))break
  if(at-cuts[cuts.length-1]>=2.2*RATE&&x.length-at>=1.4*RATE)cuts.push(at)
 }
 cuts.push(x.length)
 return cuts.slice(0,-1).map((start,i)=>({start,end:cuts[i+1]}))
}
export function normalizeChunk(x:Float32Array){
 const y=new Float32Array(x.length)
 let dc=0,peak=0,power=0
 for(let i=0;i<x.length;i++){
  dc+=.003*(x[i]-dc)
  y[i]=x[i]-dc;peak=Math.max(peak,Math.abs(y[i]));power+=y[i]**2
 }
 const rms=Math.sqrt(power/Math.max(1,x.length))
 // Gain only; no VAD gate or clipping of low-energy syllables.
 const gain=Math.min(24,.92/Math.max(peak,1e-9),.09/Math.max(rms,1e-9))
 for(let i=0;i<y.length;i++)y[i]*=gain
 return y
}
/** Mild low-frequency tilt, preserving every input sample (ASR only). */
export function conditionHindiWhisper(x:Float32Array){
 const output=new Float32Array(x.length)
 const k=Math.tan(Math.PI*1200/RATE),b=k/(1+k),a=(k-1)/(k+1)
 let prevX=0,prevY=0
 for(let i=0;i<x.length;i++){
  const sample=x[i],low=b*(sample+prevX)-a*prevY
  prevX=sample;prevY=low;output[i]=sample+.7*low
 }
 return output
}
type RecognizedSegment={text:string,timeStart?:number,timeEnd?:number}
type RecognitionDecoder=(samples:Float32Array)=>Promise<RecognizedSegment[]>
// Restrict the extra WASM decoder calls to genuinely uncertain clips. Every
// input sample is included in the initial pass (preserving context and words).
// Acoustic timing is a conservative warning, not a model confidence score.
function activeSpeech(x:Float32Array){
 const hop=320,frames:number[]=[]
 for(let i=0;i<x.length;i+=hop){
  let p=0;const n=Math.min(hop,x.length-i)
  for(let j=0;j<n;j++)p+=x[i+j]**2
  frames.push(Math.sqrt(p/n))
 }
 const sorted=[...frames].sort((a,b)=>a-b)
 const p90=sorted[Math.floor(.9*(sorted.length-1))]||0
 const floor=sorted[Math.floor(.15*(sorted.length-1))]||0
 const threshold=Math.max(.00006,Math.min(p90*.20,Math.max(p90*.05,floor*1.8)))
 return frames.map((v,i)=>({active:v>threshold,time:(i+.5)*hop/RATE}))
}
// A decoder can emit incomplete Unicode at a token boundary. Mark the
// affected token explicitly and retain surrounding words for human review.
export function markUnreadable(text:string){
 return text.replace(/\S+/gu,word=>/[\uFFFD\p{Cs}\p{Co}\p{Cn}\p{Cc}]/u.test(word)?'[…]':word)
}
export function transcriptDownload(text:string){
 // Lone UTF-16 surrogates in pasted text must never throw during React render.
 return 'data:text/plain;charset=utf-8,'+encodeURIComponent(text.replace(/\p{Cs}/gu,'\uFFFD'))
}
function segmentText(segments:RecognizedSegment[]){
 // Whisper can emit these explicit non-speech markers; never pass them into TTS.
 // Match bracketed whole segments only, so real spoken content is retained.
 return segments.map(s=>({...s,text:markUnreadable(s.text)
  .replace(/<\|(?:startoftranscript|endoftext|hi|en|transcribe|notimestamps|nospeech|\d+\.\d+)\|>/giu,' ')
  .replace(/\[(?:BLANK_AUDIO|NO_SPEECH)\]/giu,' ')
  .replace(/\s+/gu,' ').trim()})).filter(s=>s.text&&!/^\s*[\[(]\s*(?:blank_audio|no speech|silence|music|applause|inaudible|noise|unintelligible)\s*[\])]\s*$/iu.test(s.text))
}
export function unsupportedSpeech(text:string){
 return text.includes('[…]')||/[\uFFFD\p{Cs}]/u.test(text)||/[\p{L}\p{M}]/u.test(text.replace(/[A-Za-z\u0900-\u097f]/gu,''))
}
export function recognitionWarning(samples:Float32Array,segments:RecognizedSegment[]){
 const retained=segmentText(segments),text=retained.map(s=>s.text).join(' ').trim()
 if(!text)return 'No words recognized. Try a clearer recording or enter a transcript.'
 if(text.includes('[…]'))return 'Unclear characters marked […]. Listen and fill in the word before generating.'
 const loop=suspiciousTranscript(text)
 if(loop)return loop
 if(unsupportedSpeech(text)||!/[A-Za-z0-9अ-ह०-९]/u.test(text))return 'The recognizer returned unsupported script or non-speech text. Review before generation.'
 const active=activeSpeech(samples).filter(f=>f.active)
 const seconds=active.length*.02
 const words=text.match(/[\p{L}\p{M}\p{N}]+/gu)||[]
 if(/(?:\uFFFD|<\|[^>]*\|>|(?:^|\s)[\u0900-\u0903\u093c-\u094d])/u.test(text))return 'Incomplete characters in the draft. Check the original words.'
 const timed=retained.filter(s=>Number.isFinite(s.timeStart)&&Number.isFinite(s.timeEnd)&&s.timeEnd!>s.timeStart!)
 // Do not infer a coverage failure when a decoder does not return timestamps.
 if(timed.length&&seconds>=1.5){
  const last=Math.max(...timed.map(s=>s.timeEnd!))/1000
  const first=Math.min(...timed.map(s=>s.timeStart!))/1000
  if(active.filter(f=>f.time<first-.34).length>=20)return 'Audible speech before the first recognized phrase. Check the opening words.'
  const tail=active.filter(f=>f.time>last+.34)
  if(tail.length>=20)return 'Audible speech outside the last recognized phrase. Check the final words.'

  const uncovered=active.filter(f=>!timed.some(s=>f.time>=s.timeStart!/1000-.4&&f.time<=s.timeEnd!/1000+.4)).length*.02
  if(uncovered>=1.8&&uncovered>=seconds*.35)return 'Some audible parts appear outside the recognized time spans. Review for missing words.'
 }
 if(seconds>=3.4&&words.length<seconds*.82)return 'Very few words recognized despite several seconds of audible input. Check the transcript.'
 if(words.length>Math.max(9,seconds*6+4))return 'Unusually many words recognized for the recording length. Check for inserted words.'
 return ''
}
export async function recognizeSpeech(samples:Float32Array,decode:RecognitionDecoder,careful=true,progress?:(message:string)=>void,
 options:{raw?:Float32Array,compare?:boolean,recheck?:boolean,language?:'en'|'hi'}={}){
 const check=(input:Float32Array,segments:RecognizedSegment[])=>{
  const text=segmentText(segments).map(x=>x.text).join(' ')
  const wrongLanguage=options.language==='hi'&&!/[अ-ह]/u.test(text)&&/[a-z]/i.test(text)
    ||options.language==='en'&&/[अ-ह]/u.test(text)
  return recognitionWarning(input,segments)||(wrongLanguage?'Check the speech language and spelling before generating.':'')
 }
 // A user-requested recheck already has a draft. Decode only the new
 // reading. Add context on the analysis copy without cutting the last word.
 if(options.recheck){
  progress?.('Rechecking words against your recording')
  const lead=Math.max(0,Math.min(RATE*.24,30*RATE-samples.length))
  const x=new Float32Array(samples.length+lead)
  x.set(lead?samples:options.raw&&options.raw!==samples?options.raw:conditionHindiWhisper(samples),lead)
  const segments=await decode(normalizeChunk(x))
  return {text:segmentText(segments).map(s=>s.text).join(' ').trim(),missing:[],parts:1,warning:check(x,segments)}
 }
 progress?.('Recognizing full recording (one pass)')
 const whole=await decode(normalizeChunk(samples))
 const firstText=segmentText(whole).map(s=>s.text).join(' ').trim()
 const warning=check(samples,whole)
 // Fast mode always performs exactly one pass. Adaptive mode only retries a
 // visibly suspicious output, never splitting a good full-context decode.
 const spans=warning&&careful&&!options.compare?planSpeechChunks(samples,true,3):[]
 // For continuous speech there is no safe split. Retry from the unfiltered
 // waveform with extra leading context, keeping the entire clip within 30 s.
 if(careful&&options.raw&&(options.compare||warning&&spans.length<2)){
  progress?.('Checking a second reading against the original audio')
  const raw=options.raw,lead=Math.max(0,Math.min(RATE*.24,30*RATE-raw.length))
  const alternate=new Float32Array(raw.length+lead)
  alternate.set(lead===0&&samples===raw?conditionHindiWhisper(raw):raw,lead)
  let second:RecognizedSegment[]
  try{second=await decode(normalizeChunk(alternate))}
  catch(error){
   if(!firstText)throw error
   return {text:firstText,missing:[],parts:2,warning:'Second reading failed. Check this first draft against your recording.'}
  }
  const secondText=segmentText(second).map(s=>s.text).join(' ').trim()
  const secondWarning=check(alternate,second)
  const preferSecond=!!secondText&&(!firstText||!!warning&&!secondWarning)
  const text=preferSecond?secondText:firstText
  const other=preferSecond?firstText:secondText
  const differs=!!other&&transcriptKey(other)!==transcriptKey(text)
  const note=differs?'The two readings differ. Check the highlighted words before generating.':
   preferSecond?'The second pass recovered speech. Review the words before generating.':
   !secondText?'The second pass found no speech. Check the first reading.':''
  return {text,alternative:differs?other:'',missing:[],parts:2,warning:[preferSecond?secondWarning:warning,note].filter(Boolean).join(' ')}
 }
 if(spans.length<2)return {text:firstText,missing:[],warning,parts:1}
 const parts:RecognizedSegment[]=[],missing:string[]=[]
 for(let i=0;i<spans.length;i++){
  const {start,end}=spans[i]
  progress?.('Checking uncertain transcript, part '+(i+1)+' of '+spans.length)
  let local:RecognizedSegment[]
  try{local=segmentText(await decode(normalizeChunk(samples.subarray(start,end))))}
  catch(error){
   if(!firstText)throw error
   return {text:firstText,missing:[],parts:i+2,warning:'Retry failed. Review the original draft, especially the ending.'}
  }
  if(!local.some(s=>s.text.trim()))missing.push((start/RATE).toFixed(1)+'-'+(end/RATE).toFixed(1)+' s')
  parts.push(...local.map(s=>({...s,timeStart:Number.isFinite(s.timeStart)?s.timeStart!+start/RATE*1000:undefined,timeEnd:Number.isFinite(s.timeEnd)?s.timeEnd!+start/RATE*1000:undefined})))
 }
 const retryText=parts.map(s=>s.text).join(' ').trim()
 const retryWarning=check(samples,parts)
 // A retry may recover words, but it cannot establish which text is correct.
 // Preserve the best-supported draft, and require review instead of speaking
 // an uncertain alternative as if verified.
 const chooseRetry=!!retryText&&(!firstText||!retryWarning&&!missing.length)
 const reviewNote=chooseRetry?'Recognition needed an extra check. Review the recovered transcript before generation.':warning
 const alternative=transcriptKey(firstText)!==transcriptKey(retryText)?(chooseRetry?firstText:retryText):''
 return {text:chooseRetry?retryText:firstText,alternative,missing:chooseRetry?missing:[],warning:reviewNote,parts:1+spans.length}
}
function transcriptKey(text:string){
 return reviewWords(text).map(w=>w.key).join(' ')
}
export function splitText(text:string,limit=140){
 const words=text.trim().split(/\s+/u).filter(Boolean),out:string[]=[]
 let current=''
 for(const word of words){
  if(current&&(current.length+1+word.length>limit||(/[।.!?]$/u.test(current)&&current.length>=55))){out.push(current);current=''}
  current+=(current?' ':'')+word
 }
 if(current)out.push(current)
 return out
}
export function joinAudio(parts:Float32Array[],rate:number){
 const gap=Math.round(rate*.14),size=parts.reduce((n,v)=>n+v.length,0)+Math.max(0,parts.length-1)*gap
 const output=new Float32Array(size)
 let offset=0
 for(const part of parts){output.set(part,offset);offset+=part.length+gap}
 return output
}
export function durationWarning(input:number,output:number){
 return input>=3&&output<input*.67?'Generated audio is substantially shorter than the recording. Natural speaking pace can differ, but check the transcript for omitted words; regenerate from corrected text.':''
}

// Pitch-preserving overlap-add: search for a phase-compatible frame near the
// predicted input position. Never cut words or truncate longer generated speech.
// Used only after transcript has passed review, not to conceal missing words.
export function preserveDuration(x:Float32Array,rate:number,inputSeconds:number){
 const target=Math.max(x.length,Math.round(inputSeconds*rate))
 if(target<=x.length||x.length<64)return x
 const y=new Float32Array(target),frame=Math.min(x.length,Math.max(64,Math.round(rate*.04)))
 const hop=Math.floor(frame/2),overlap=frame-hop,search=Math.max(2,Math.round(rate*.009))
 const ratio=target/x.length
 y.set(x.subarray(0,frame))
 for(let pos=hop;pos<target;pos+=hop){
  const predicted=Math.min(x.length-frame,Math.round(pos/ratio))
  const lo=Math.max(0,predicted-search),hi=Math.min(x.length-frame,predicted+search)
  let best=predicted,bestScore=-Infinity
  // Compare the retained overlap against candidate input frames, using
  // normalized cross-correlation, sampled to bound CPU use.
  for(let at=lo;at<=hi;at+=2){
   let dot=0,a=0,b=0
   const n=Math.min(overlap,target-pos)
   for(let j=0;j<n;j+=4){const u=y[pos+j],v=x[at+j];dot+=u*v;a+=u*u;b+=v*v}
   const score=dot/Math.sqrt(Math.max(1e-15,a*b))-.005*Math.abs(at-predicted)/search
   if(score>bestScore){bestScore=score;best=at}
  }
  for(let j=0;j<frame&&pos+j<target;j++){
   const blend=j<overlap?j/overlap:1
   y[pos+j]=y[pos+j]*(1-blend)+x[best+j]*blend
  }
 }
 // A short fade avoids a discontinuity if the input ended mid-frame.
 const fade=Math.min(Math.round(rate*.01),y.length)
 for(let i=0;i<fade;i++)y[y.length-fade+i]*=1-i/fade
 return y
}

// MMS Hindi has no ASCII Latin letters in its published tokenizer vocabulary.
// Keep mixed Hindi-English words instead of silently losing them in Hindi TTS.
export function languageRuns(text:string,preferred:'hi'|'en'){
 const tokens=text.trim().match(/[\u0900-\u0963\u0970-\u097f]+|[A-Za-z]+(?:['’-][A-Za-z]+)*|[^\u0900-\u0963\u0970-\u097fA-Za-z]+/gu)||[]
 const runs:{language:'hi'|'en',text:string}[]=[]
 let pending=''
 for(const token of tokens){
  const lang=/[\u0900-\u0963\u0970-\u097f]/u.test(token)?'hi':/[A-Za-z]/u.test(token)?'en':null
  if(!lang){pending+=token;continue}
  if(runs.length&&runs.at(-1)!.language===lang){runs.at(-1)!.text+=pending+token}
  else{
   if(runs.length)runs.at(-1)!.text+=pending
   runs.push({language:lang,text:(runs.length?'':pending)+token})
  }
  pending=''
 }
 if(runs.length)runs.at(-1)!.text+=pending
 return (runs.length?runs:[{language:preferred,text}]).map(r=>({...r,text:r.text.trim()})).filter(r=>r.text)
}

// MMS tokenizers do not reliably contain every written numeral. Speak each
// digit in sequence rather than dropping unknown digits (e.g. IDs/dates).
export function spokenDigits(text:string,language:'hi'|'en'){
 const digits=language==='hi'?['शून्य','एक','दो','तीन','चार','पाँच','छह','सात','आठ','नौ']:['zero','one','two','three','four','five','six','seven','eight','nine']
 return text.replace(/[0-9०-९]+/gu,s=>' '+Array.from(s,c=>digits[c.charCodeAt(0)>127?c.charCodeAt(0)-0x966:Number(c)]).join(' ')+' ').replace(/\s+/gu,' ').trim()
}

// The transcript stays visible and editable even when an exceptionally long
// text would exceed the interactive synthesis budget.
export function synthesisBudgetWarning(text:string,reviewOnly:boolean){
 return !reviewOnly&&text.length>4000?'Transcript preserved in full. For interactive synthesis, split text longer than 4,000 characters into smaller passages.':''
}
export function inputSampleCount(seconds:number){
 const n=Math.ceil(seconds*RATE)
 if(!Number.isFinite(seconds)||n<.35*RATE||n>30*RATE)throw Error('Choose audio from 0.35 to 30 seconds; no audio was truncated.')
 return n
}

// Interactive duration lock is bidirectional. WSOLA uses phase-compatible
// overlap-add, scans the entire source and explicitly anchors its final frame.
// Multiple moderate passes avoid an abrupt >2x time compression in one step.
function stretchToSamples(x:Float32Array,rate:number,target:number){
 if(target===x.length)return x
 if(x.length<64||target<64)throw Error('Duration target too short to match safely')
 const y=new Float32Array(target)
 const frame=Math.min(x.length,target,Math.max(64,Math.round(rate*.04)))
 const hop=Math.max(1,Math.floor(frame/2)),search=Math.max(2,Math.round(rate*.009))
 const finalPos=target-frame,sourceEnd=x.length-frame
 y.set(x.subarray(0,frame))
 let previous=0
 while(previous<finalPos){
  const pos=Math.min(previous+hop,finalPos),overlap=Math.max(1,previous+frame-pos)
  const predicted=Math.round(sourceEnd*pos/Math.max(1,finalPos))
  let best=predicted
  if(pos!==finalPos){
   const lo=Math.max(0,predicted-search),hi=Math.min(sourceEnd,predicted+search)
   let bestScore=-Infinity
   for(let at=lo;at<=hi;at+=2){
    let dot=0,a=0,b=0
    for(let j=0;j<overlap;j+=4){const u=y[pos+j],v=x[at+j];dot+=u*v;a+=u*u;b+=v*v}
    const score=dot/Math.sqrt(Math.max(1e-15,a*b))-.005*Math.abs(at-predicted)/search
    if(score>bestScore){bestScore=score;best=at}
   }
  }else best=sourceEnd
  for(let j=0;j<frame;j++){
   const blend=j<overlap?j/overlap:1
   y[pos+j]=y[pos+j]*(1-blend)+x[best+j]*blend
  }
  previous=pos
 }
 return y
}
export function matchDuration(x:Float32Array,rate:number,inputSeconds:number){
 if(!Number.isFinite(inputSeconds)||inputSeconds<=0||!x.length)return x
 const target=Math.round(inputSeconds*rate)
 let y=x
 // Keep each individual compression/expansion factor at most 1.6.
 while(y.length>target*1.6)y=stretchToSamples(y,rate,Math.max(target,Math.round(y.length/1.6)))
 while(y.length*1.6<target)y=stretchToSamples(y,rate,Math.min(target,Math.round(y.length*1.6)))
 return stretchToSamples(y,rate,target)
}
export function durationMismatch(input:number,output:number){
 if(input<3)return ''
 if(output<input*.67)return 'Generated speech is substantially shorter than the input. Verify omitted words before generating.'
 if(output>input*1.5)return 'Generated speech is substantially longer than the input. Verify repeated or extra words before generating.'
 return ''
}
export function durationMatchWarning(input:number,output:number){
 if(input<=0||output<=0||Math.abs(input-output)<.03)return ''
 const factor=output/input
 if(factor>1.15)return 'Duration matched without cutting the tail. Speech tempo is '+factor.toFixed(2)+'× faster; uncheck Keep original duration for natural pacing.'
 if(factor<.85)return 'Duration matched without cutting audio. Speech tempo is slower; verify the transcript.'
 return 'Duration matched with pitch-preserving tempo adjustment.'
}

// Keep segment loudness consistent and smooth boundaries without discarding
// voiced content. Only trim conservative outer silence of generated parts.
export function joinSpeechParts(parts:Float32Array[],rate:number){
 if(!parts.length)return new Float32Array(0)
 const gap=Math.round(rate*.055),fade=Math.round(rate*.006)
 const prepared=parts.map(part=>{
  let peak=0;for(const v of part)peak=Math.max(peak,Math.abs(v))
  const threshold=Math.max(.0005,peak*.006),edge=Math.round(rate*.026)
  let left=0,right=part.length
  while(left<right&&Math.abs(part[left])<threshold)left++
  while(right>left&&Math.abs(part[right-1])<threshold)right--
  // Retain 26ms around every active boundary.
  left=Math.max(0,left-edge);right=Math.min(part.length,right+edge)
  if(peak<.0001||!Number.isFinite(peak)||!part.length)throw Error('Voice model returned an invalid or silent segment. Review the text and retry.')
  const y=part.slice(left,right)
  let power=0,active=0,p=0
  for(const v of y){p=Math.max(p,Math.abs(v));if(Math.abs(v)>threshold){power+=v*v;active++}}
  if(!active)throw Error('No audible speech in one voice segment.')
  const rms=Math.sqrt(power/Math.max(1,active)),gain=Math.min(1.65,.92/Math.max(p,1e-9),.13/Math.max(rms,1e-9))
  const n=Math.min(fade,Math.floor(y.length/2))
  for(let i=0;i<y.length;i++)y[i]*=gain*Math.min(1,n?i/n:1,n?(y.length-1-i)/n:1)
  return y
 })
 const out=new Float32Array(prepared.reduce((n,p)=>n+p.length,0)+gap*(prepared.length-1))
 let offset=0
 for(const part of prepared){out.set(part,offset);offset+=part.length+gap}
 return out
}

// Detect only obvious repeated decoder loops; never silently delete or rewrite
// words from a person's recording. Normal intentional repetition can be reviewed.
export function suspiciousTranscript(text:string){
 const words=text.toLocaleLowerCase().replace(/[^\p{L}\p{M}\p{N}\s]/gu,' ').trim().split(/\s+/u).filter(Boolean)
 for(const size of [1,2,3,4,5]){
  for(let i=0;i+size*3<=words.length;i++){
   const f=words.slice(i,i+size).join(' ')
   if(f===words.slice(i+size,i+2*size).join(' ')&&f===words.slice(i+2*size,i+3*size).join(' '))return 'Repeated words or phrases detected. Review the transcript before generating speech.'
  }
 }
 return ''
}

// Analyze the resampled copy without a gate. Detect DC-only files and clipping
// without normalizing away the evidence first.
export function inspectSignal(x:Float32Array){
 let mean=0,power=0,over=0
 if(!x.length)throw Error('Empty audio file.')
 for(const value of x){
  if(!Number.isFinite(value))throw Error('Invalid audio sample.')
  mean+=value;power+=value*value
  if(Math.abs(value)>=.999)over++
 }
 if(Math.sqrt(Math.max(0,power/x.length-(mean/x.length)**2))<.00015)
  throw Error('No audible signal. Move closer to the microphone and try again.')
 return over>=Math.max(3,x.length*.0001)
}

// MMS has a restricted vocabulary. Normalize only the copy used for speech.
// The displayed transcription and its downloadable text remain verbatim.
export function forVoice(text:string,language:'hi'|'en'){
 const source=text.normalize('NFC').replace(/[\u200c\u200d]/gu,'')
 const expanded=spokenDigits(source,language).replace(/\b[A-Z]{2,8}\b/g,s=>s.split('').join(' '))
 const letters=expanded.replace(/[\s.!?,'"“”‘’():;…\u0964\u0965–—-]/gu,'')
 const unsupported=language==='hi'
  ? /[^\u0901-\u0903\u0905-\u090a\u090f-\u0911\u0913-\u0918\u091a-\u0928\u092a-\u0930\u0932\u0935-\u0939\u093c\u093e-\u0943\u0945\u0947-\u0949\u094b-\u094d]/u
  : /[^A-Za-z]/u
 if(!letters||unsupported.test(letters)||!/[A-Za-z\u0905-\u0939]/u.test(letters))
  throw Error('Some characters have no voice token. Spell out symbols and use supported Hindi or English letters.')
 if(expanded.split(/\s+/u).some(word=>word.length>140))throw Error('Separate words with spaces before generating.')
 return expanded
}

export function hindiInitials(text:string){
 const names='ए बी सी डी ई एफ जी एच आई जे के एल एम एन ओ पी क्यू आर एस टी यू वी डब्ल्यू एक्स वाई ज़ेड'.split(' ')
 return text.replace(/\b[A-Z]{2,8}\b/g,token=>Array.from(token,ch=>names[ch.charCodeAt(0)-65]).join(' '))
}


// Align word spans without editing the user's text. Compare normalized keys
// only. Keep offsets into the original so accepting one change is reversible.
function reviewWords(s:string){
 return Array.from(s.matchAll(/\[…\]|[\p{L}\p{M}\p{N}]+(?:['’.-][\p{L}\p{M}\p{N}]+)*/gu),
  m=>({key:m[0].normalize('NFC').toLowerCase(),start:m.index!,end:m.index!+m[0].length}))
}
export function reviewDifferences(draft:string,other:string){
 const a=reviewWords(draft),b=reviewWords(other)
 const out:{start:number,end:number,from:string,to:string}[]=[]
 // A 30 s recognition result fits easily. Fall back to the full alternative
 // for manually pasted documents instead of allocating an unlimited table.
 if(!a.length||!b.length||a.length>300||b.length>300)return out
 const lcs=Array.from({length:a.length+1},()=>new Uint16Array(b.length+1))
 for(let i=a.length-1;i>=0;i--)for(let j=b.length-1;j>=0;j--)
  lcs[i][j]=a[i].key===b[j].key?1+lcs[i+1][j+1]:Math.max(lcs[i+1][j],lcs[i][j+1])
 let i=0,j=0
 while(i<a.length||j<b.length){
  if(a[i]&&a[i].key===b[j]?.key){i++;j++;continue}
  const ai=i,bj=j
  while((i<a.length||j<b.length)&&a[i]?.key!==b[j]?.key){
   if(j===b.length||(i<a.length&&lcs[i+1][j]>=lcs[i][j+1]))i++
   else j++
  }
  const start=a[ai]?.start??a[a.length-1].end
  const end=i>ai?a[i-1].end:start
  if(i-ai===j-bj&&i-ai>1){
   for(let k=0;k<i-ai;k++){
    const word=a[ai+k],replacement=b[bj+k]
    out.push({start:word.start,end:word.end,from:draft.slice(word.start,word.end),to:other.slice(replacement.start,replacement.end)})
   }
  }else out.push({start,end,from:draft.slice(start,end),to:j>bj?other.slice(b[bj].start,b[j-1].end):''})
 }
 return out
}

export function acceptDifference(text:string,diff:ReturnType<typeof reviewDifferences>[number]){
 const {start,end,from,to}=diff
 if(text.slice(start,end)!==from)return text
 const left=text.slice(0,start),right=text.slice(end)
 if(!to){
  if(!right||/^[,.!?।]/u.test(right))return left.trimEnd()+right
  return left+right.trimStart()
 }
 const gap=(s:string)=>/[\p{L}\p{M}\p{N}]/u.test(s)?' ':''
 return left+gap(left.slice(-1))+to+gap(right.slice(0,1))+right
}
