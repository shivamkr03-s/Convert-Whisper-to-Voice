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
function execute(data:any,progress:Progress,transfer:Transferable[]=[]):Promise<any>{
 return new Promise((resolve,reject)=>{
  const worker=new Worker(new URL('./neural-worker.ts',import.meta.url),{type:'module'})
  const timer=setTimeout(()=>finish(new Error('Neural model timed out. Check your connection and retry.')),15*60*1000)
  function finish(error?:Error,result?:any){clearTimeout(timer);worker.terminate();error?reject(error):resolve(result)}
  worker.onmessage=({data:m})=>{if(m.error)finish(new Error(m.error));else if(m.done)finish(undefined,m);else if(m.stage)progress(m.stage)}
  worker.onerror=e=>finish(new Error(e.message||'Neural worker failed'))
  worker.postMessage(data,transfer)
 })
}
export async function regenerate(audio:string|undefined,language:'hi'|'en',corrected:string|undefined,progress:Progress,onTranscript?:(text:string)=>void){
 const start=performance.now()
 let transcript=corrected?.trim()||''
 if(!transcript){
  if(!audio)throw Error('Record or upload a whisper first.')
  const samples=decodeWav(audio)
  progress('Loading speech recognizer (first use downloads model)')
  const result=await execute({task:'asr',samples,language},progress,[samples.buffer])
  transcript=String(result.text||'').trim()
  if(!transcript)throw Error('No speech recognized. Try a clearer whisper.')
 }
 if(transcript.length>500)throw Error('Limit the transcript to 500 characters.')
 onTranscript?.(transcript)
 if(language==='hi'&&(!/[\u0900-\u097f]/u.test(transcript)||/[\u0600-\u06ff]/u.test(transcript)))throw Error('Recognition produced text in an unsupported script. Edit the transcript in Devanagari and select Generate from transcript.')
 progress('Loading neural voice (first use downloads model)')
 const result=await execute({task:'tts',text:transcript,language},progress)
 return {stage:'Done',output:encodeWav(result.audio,result.rate),rate:result.rate,seconds:(performance.now()-start)/1000,transcript}
}
