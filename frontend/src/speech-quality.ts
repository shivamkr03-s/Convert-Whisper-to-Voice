// Private, pause-aware recognition. No samples are discarded or transmitted.
export const RATE=16000
type Span={start:number,end:number}
export function planSpeechChunks(x:Float32Array,careful=true):Span[]{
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
  if(cuts.length>=5)break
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
 const tokens=text.trim().match(/[\u0900-\u097f]+|[A-Za-z]+(?:['’-][A-Za-z]+)*|[^\u0900-\u097fA-Za-z]+/gu)||[]
 const runs:{language:'hi'|'en',text:string}[]=[]
 let pending=''
 for(const token of tokens){
  const lang=/[\u0900-\u097f]/u.test(token)?'hi':/[A-Za-z]/u.test(token)?'en':null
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
