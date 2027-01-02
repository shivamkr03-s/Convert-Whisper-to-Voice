import {stereoAnalysis} from './recognition-input'
import {useState,useRef,useEffect} from 'react'
import {Mic,Upload,Pause,Play,Square,Trash2,Download} from 'lucide-react'
import {local,portable} from './portable'
import {inputSampleCount,inspectSignal} from './speech-quality'
import {Wave} from '@plots'
export type T=(a:string,b:string)=>string
export type Clip={audio:string,name:string,seconds:number,rate:number,source?:Blob,clipped?:boolean}
export const src=(c:Clip)=>'data:audio/wav;base64,'+c.audio
export async function api(path:string,body?:unknown,method=body?'POST':'GET'){
 if(portable)return local(path,body,method)
 const r=await fetch('/api/'+path,{method,headers:body?{'Content-Type':'application/json'}:{},body:JSON.stringify(body)})
 const j=await r.json().catch(()=>({detail:'Local API unavailable'}))
 if(!r.ok) throw Error(typeof j.detail==='string'?j.detail:'Check the audio and try again.')
 return j
}
function encode(a:ArrayBuffer){
 let s=''
 const bytes=new Uint8Array(a)
 for(let i=0;i<bytes.length;i+=16384)s+=String.fromCharCode(...bytes.subarray(i,i+16384))
 return btoa(s)
}
export async function prepare(file:Blob,name:string):Promise<Clip>{
 if(!file.size)throw Error('This file is empty.')
 if(file.size>12000000)throw Error('12 MB maximum')
 // Decode at the recognizer's rate directly. Going through the hardware
 // sample rate first can change consonants even in native 16 kHz WAVs.
 const buf=await file.arrayBuffer(),ctx=new OfflineAudioContext(1,1,16000)
 const audio=await ctx.decodeAudioData(buf.slice(0)).catch(()=>null)
 if(!audio){
  if(portable)throw Error('This browser cannot decode this audio file. Try a PCM WAV or MP3.')
  const r=await api('audio/upload',{audio:encode(buf)})
  return {audio:r.audio,name,source:file,seconds:(atob(r.audio).length-44)/32000,rate:16000}
 }
 const sampleCount=inputSampleCount(audio.duration)
 let x=audio.getChannelData(0)
 if(audio.numberOfChannels===2){
  x=stereoAnalysis(x,audio.getChannelData(1))
 }else if(audio.numberOfChannels>2){
  const offline=new OfflineAudioContext(1,sampleCount,16000)
  const node=offline.createBufferSource()
  node.buffer=audio;node.connect(offline.destination);node.start()
  x=(await offline.startRendering()).getChannelData(0)
 }
 const clipped=inspectSignal(x)
 const arr=new ArrayBuffer(44+x.length*2),d=new DataView(arr)
 function word(i:number,s:string){[...s].forEach((ch,k)=>d.setUint8(i+k,ch.charCodeAt(0)))}
 word(0,'RIFF');word(8,'WAVEfmt ');word(36,'data')
 for(const [i,v] of [[4,arr.byteLength-8],[16,16],[24,16000],[28,32000],[40,x.length*2]])d.setUint32(i,v,true)
 for(const [i,v] of [[20,1],[22,1],[32,2],[34,16]])d.setUint16(i,v,true)
 x.forEach((v,i)=>d.setInt16(44+i*2,Math.max(-32768,Math.min(32767,Math.round(v*32768))),true))
 return {name,clipped,source:file,seconds:x.length/16000,rate:16000,audio:encode(arr)}
}
export function Player({clip,remove,t}:{clip:Clip,remove?:()=>void,t:T}){
 const [audio,set]=useState<HTMLAudioElement|null>(null)
 const [raw,setRaw]=useState('')
 const [wav,setWav]=useState<{data:string,url:string}>()
 useEffect(()=>{
  const data=clip.audio
  const url=URL.createObjectURL(new Blob([Uint8Array.from(atob(data),c=>c.charCodeAt(0))],{type:'audio/wav'}))
  setWav({data,url})
  return ()=>URL.revokeObjectURL(url)
 },[clip.audio])
 useEffect(()=>{
  if(!clip.source){setRaw('');return}
  const url=URL.createObjectURL(clip.source);setRaw(url)
  return ()=>URL.revokeObjectURL(url)
 },[clip.source])
 if(!wav||wav.data!==clip.audio)return <div role="status">Preparing WAV…</div>
 return <div className="player"><div className="row"><b className="truncate">{clip.name}</b>
 <div className="flex gap-2 items-center"><a title={t('Download','डाउनलोड')} href={wav.url} download={clip.name.replace(/\.[^.]+$/,'')+'.wav'}><Download/></a>
 {remove&&<button title={t('Delete','हटाएँ')} onClick={remove}><Trash2/></button>}</div></div>
 {raw&&<a className="link" href={raw} download={clip.name}>Save original file</a>}
 {audio&&<Wave audio={audio}/>}
 <audio controls ref={set} src={wav.url} onPlay={e=>document.querySelectorAll('audio').forEach(a=>{if(a!==e.currentTarget)a.pause()})}/>
 <div className="row"><small>{clip.seconds.toFixed(2)} s · {clip.rate/1000} kHz · {Math.round(clip.audio.length*.75/1024)} KB</small>
 <select aria-label="Playback speed only" title="Playback only. Set WAV speed in Conversion settings." onChange={e=>{if(audio)audio.playbackRate=+e.target.value}} defaultValue="1">{[.75,1,1.25,1.5,2].map(n=><option key={n} value={n}>{n}×</option>)}</select></div></div>
}
export function Input({clip,change,t,onStart}:{clip?:Clip,change:(c?:Clip)=>void,t:T,onStart?:()=>void}){
 const input=useRef<HTMLInputElement>(null),rec=useRef<MediaRecorder|null>(null),canvas=useRef<HTMLCanvasElement>(null)
 const [state,set]=useState(''),[error,err]=useState(''),[time,tick]=useState(0),[drag,over]=useState(false)
 const alive=useRef(true),latest=useRef(change)
 latest.current=change
 useEffect(()=>{alive.current=true;return ()=>{alive.current=false;rec.current?.stream.getTracks().forEach(a=>a.stop())}},[])
 async function load(f:Blob,name:string){
  onStart?.();set('loading');err('')
  try{const c=await prepare(f,name);if(alive.current)latest.current(c)}
  catch(e){err(String(e))}finally{set('')}
 }
 async function record(){
  onStart?.();err('');set('waiting')
  let stream:MediaStream|undefined
  try{
   if(!navigator.mediaDevices?.getUserMedia||typeof MediaRecorder==='undefined')throw Error('Recording not supported')
   stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false,noiseSuppression:false,autoGainControl:false}})
   if(!alive.current){stream.getTracks().forEach(a=>a.stop());return}
   const preference=['audio/webm;codecs=opus','audio/mp4','audio/webm'].find(type=>MediaRecorder.isTypeSupported(type))
   const m=new MediaRecorder(stream,preference?{mimeType:preference}:undefined),chunks:Blob[]=[]
   const ctx=new AudioContext(),an=ctx.createAnalyser()
   ctx.createMediaStreamSource(stream).connect(an);an.fftSize=1024
   const values=new Uint8Array(an.fftSize)
   let duration=0,last=performance.now()
   rec.current=m
   m.ondataavailable=e=>chunks.push(e.data)
   let deadline:ReturnType<typeof setTimeout>
   const arm=()=>{deadline=setTimeout(()=>{if(m.state==='recording')m.stop()},Math.max(1,29600-duration*1000))}
   m.onpause=()=>clearTimeout(deadline)
   m.onresume=()=>{last=performance.now();arm()}
   m.onstop=()=>{clearTimeout(deadline);m.stream.getTracks().forEach(a=>a.stop());void ctx.close()
    if(alive.current)void load(new Blob(chunks,{type:m.mimeType}),m.mimeType.includes('mp4')?'Recording.m4a':m.mimeType.includes('ogg')?'Recording.ogg':'Recording.webm')}
   m.start();arm();set('recording')
   function draw(){
    if(m.state==='inactive'||!alive.current)return
    const now=performance.now()
    if(m.state==='recording'){
     duration+=(now-last)/1000;tick(duration)
     if(duration>=29.6){m.stop();return}
     const g=canvas.current?.getContext('2d')
     an.getByteTimeDomainData(values)
     if(g){g.clearRect(0,0,400,70);g.strokeStyle='#958aff';g.lineWidth=2;g.beginPath()
      values.forEach((v,i)=>g.lineTo(i*400/values.length,35+(v-128)*1.8));g.stroke()}
    }
    last=now;requestAnimationFrame(draw)
   }
   draw()
  }catch{stream?.getTracks().forEach(a=>a.stop());err(t('Check microphone permission in your browser, or upload an audio clip. Open this site in Chrome or Safari if recording is unsupported.','Chrome में साइट सेटिंग से माइक की अनुमति दें और पेज दोबारा खोलें या ऑडियो चुनें।'));set('')}
 }
 const m=rec.current
 if(clip)return <Player clip={clip} remove={()=>change()} t={t}/>
 return <div className={'drop '+(drag?'over':'')} onDragOver={e=>{e.preventDefault();over(true)}} onDragLeave={()=>over(false)} onDrop={e=>{e.preventDefault();over(false);const f=e.dataTransfer.files[0];if(!state&&f)void load(f,f.name)}}>
 <input hidden ref={input} type="file" accept="audio/*,.m4a,.webm" onChange={e=>{const f=e.target.files?.[0];if(f)void load(f,f.name);e.target.value=''}}/>
 {state==='recording'||state==='paused'?<><strong>{time.toFixed(1)} s</strong><canvas className="w-full" ref={canvas} width={400} height={70}/>
 <div className="flex gap-3"><button className="btn" onClick={()=>{if(state==='paused'){m?.resume();set('recording')}else{m?.pause();set('paused')}}}>{state==='paused'?<Play/>:<Pause/>}{state==='paused'?t('Resume','जारी रखें'):t('Pause','रोकें')}</button>
 <button className="btn primary" onClick={()=>m?.stop()}><Square/>{t('Stop','समाप्त')}</button></div></>:state?<p>{t('Please wait…','प्रतीक्षा करें…')}</p>:<>
 <button className="mic" onClick={record}><Mic size={24}/>{t('Record audio','रिकॉर्ड करें')}</button>
 <strong>{t('Speak a short phrase','हिंदी में एक छोटा वाक्य फुसफुसाएँ')}</strong>
 <button className="link" onClick={()=>input.current?.click()}><Upload/>{t('Upload audio','ऑडियो चुनें')}</button>
 <small>{t('or drop a file here · Up to 30 sec','या फ़ाइल यहाँ छोड़ें · 30 सेकंड')}</small></>}
 {error&&<span role="alert">{error}</span>}</div>
}
