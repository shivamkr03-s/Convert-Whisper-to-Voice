import {enhanceSpeech} from './browser-enhance.ts'
// Offline HTML experiment. Shape a voiced excitation using a filter bank of
// energy envelopes derived from the user's signal. No speech model or network.
export const portable=import.meta.env?.MODE==='hosted' || location.protocol==='file:'
let pending:any
export const browserNeural=import.meta.env?.MODE==='hosted'
export function local(path:string,body:any,verb:string){
 if(path==='system/status')return {device:'Browser',models:{dsp:true,regen:browserNeural}}
 if(path.startsWith('jobs/')){
  if(verb==='DELETE'){pending=undefined;return {}}
  return pending
 }
 if(path==='audio/convert'&&body.method==='regen'&&browserNeural){
 const job:any={stage:'Preparing neural conversion'}
 pending=job
 void import('./neural').then(m=>m.regenerate(body.audio,body.language==='en'?'en':'hi',body.transcript,(s:string)=>{job.stage=s},(s:string)=>{job.transcript=s},body.careful!==false,!!body.reviewOnly,body.keepDuration!==false)).then(r=>Object.assign(job,r)).catch(e=>Object.assign(job,{stage:'Error',error:String(e)+' (Check internet access and try again; no DSP fallback was used.)'}))
 return {id:'portable'}
 }
 if(path!=='audio/convert'||body.method!=='dsp')throw Error('Start the local server for this format or feature.')
 const start=performance.now(),raw=atob(body.audio)
 const bytes=Uint8Array.from(raw,c=>c.charCodeAt(0))
 if(bytes.length<46||((bytes.length-44)%2)!==0)throw Error('No usable signal')
 const d=new DataView(bytes.buffer)
 if(d.getUint32(0,false)!==0x52494646||d.getUint32(24,true)!==16000||d.getUint16(22,true)!==1||d.getUint16(34,true)!==16)throw Error('Expected a prepared 16 kHz mono WAV')
 const x=new Int16Array(bytes.buffer,44)
 x.set(enhanceSpeech(x,!!body.denoise))
 let out=''
 for(let i=0;i<bytes.length;i+=16384)out+=String.fromCharCode(...bytes.subarray(i,i+16384))
 pending={stage:'Done',output:btoa(out),rate:16000,seconds:(performance.now()-start)/1000,transcript:''}
 return {id:'portable'}
}
