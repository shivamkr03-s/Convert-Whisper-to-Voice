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
 const x=new Int16Array(bytes.buffer,44),n=x.length
 const y=new Float32Array(n),energy=new Float32Array(n)
 let power=0,avg=0,peak=0
 for(let i=0;i<n;i++){
  avg+=.004*(x[i]/32768-avg)
  const a=x[i]/32768-avg
  power+=.005*(a*a-power)
  energy[i]=Math.sqrt(Math.max(0,power))
  peak=Math.max(energy[i],peak)
 }
 if(peak<.0004)throw Error('Please record a louder phrase.')
 const pulse=new Float32Array(n)
 let phase=0
 for(let i=0;i<n;i++){
  phase+=(115+50*Math.sqrt(energy[i]/peak))/16000
  if(phase>=1){pulse[i]=1;phase-=1}
 }
 // A matched pair of resonators estimates and reapplies each band envelope.
 for(const f of [170,300,440,610,800,1030,1280,1570,1910,2320,2800,3370,4000]){
  const r=Math.exp(-Math.PI*(120+f*.11)/16000)
  const a=2*r*Math.cos(2*Math.PI*f/16000),b=r*r
  let u=0,v=0,p=0,q=0,env=0
  for(let i=0;i<n;i++){
   const z=x[i]/32768-(i?x[i-1]/32768:0)+a*u-b*v
   v=u;u=z
   env+=.009*(Math.abs(z)-env)
   const s=pulse[i]-(i?pulse[i-1]:0)+a*p-b*q
   q=p;p=s
   y[i]+=s*env*Math.sqrt(1-r)
  }
 }
 let yy=0,xx=0,max=0
 for(let i=0;i<n;i++){yy+=y[i]**2;xx+=(x[i]/32768)**2}
 if(yy<1e-10)throw Error('No usable signal')
 const ratio=Math.sqrt(xx/yy)
 for(let i=0;i<n;i++){
  const gate=body.denoise?Math.min(1,.45+energy[i]*11/peak):1
  y[i]=gate*(.52*x[i]/32768+.72*y[i]*ratio)
  max=Math.max(max,Math.abs(y[i]))
 }
 for(let i=0;i<n;i++)x[i]=Math.round(29000*y[i]/max)
 let out=''
 for(let i=0;i<bytes.length;i+=16384)out+=String.fromCharCode(...bytes.subarray(i,i+16384))
 pending={stage:'Done',output:btoa(out),rate:16000,seconds:(performance.now()-start)/1000,transcript:''}
 return {id:'portable'}
}

