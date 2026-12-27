import {recognizeSpeech,conditionHindiWhisper,splitText,joinSpeechParts,spokenDigits} from './speech-quality'
// A single resident model worker is reused for repeated same-stage conversions.
const RUNTIME='https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6/dist/transformers.min.js'
const WHISPER_RUNTIME='/vendor/whisper-wasm/index.es.js'
const WHISPER_MODEL='https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base-q5_1.bin'
const HINDI_FULL_MODEL='https://huggingface.co/khidrew/whisper-base-hindi-ggml/resolve/3f9a634b0f5ff626620c48034f9201084660d440/ggml-base-hi.bin'
// Quantized form of the same Collabora Hindi base (CC BY 4.0).
const HINDI_FAST_MODEL='https://huggingface.co/winshades/whisper-base-hindi-ggml/resolve/fa99016baaa7d1f2ad01885d98d693c49dea4b69/ggml-whisper-base-hindi-q8_0.bin'
const HINDI_FAST_BYTES=81768602
const HINDI_FAST_SHA='9b33b6720f0a5ee7e979ecc63765e995ef932d9c24d259639aca32b7f005d955'
// Optional Hindi fine-tune of Whisper Small. Load only after explicit selection.
const HINDI_SMALL_MODEL='https://huggingface.co/Manish881/voicyos-whisper-hindi-small-ggml/resolve/f476c92dde59ab1acf6eaa2d8df2d337c506abb5/ggml-hindi-small-q5_1.bin'
async function loadHindi(manager:any,send:(stage:string)=>void,small:boolean){
 const url=small?HINDI_SMALL_MODEL:HINDI_FAST_MODEL
 const bytes=small?190085487:HINDI_FAST_BYTES
 const expected=small?'6813fed7ffa6c3fa14490c1f1788d2d8b6e3b7badf59a2f75fb4c5c21cf00f3f':HINDI_FAST_SHA
 const label=small?'Hindi Small':'compact Hindi',size=Math.round(bytes/1048576)
 async function valid(model:Uint8Array){
  const hash=await crypto.subtle.digest('SHA-256',model as Uint8Array<ArrayBuffer>)
  return Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('')===expected
 }
 const cached=await manager.getCachedModelByUrl(url)
 if(cached?.length===bytes&&await valid(cached)){send('Using cached '+label+' recognizer');return cached}
 if(!small){
  const full=await manager.getCachedModelByUrl(HINDI_FULL_MODEL)
  if(full?.length>100000000){send('Using previously cached Hindi recognizer');return full}
 }
 send('Downloading '+label+' recognizer ('+size+' MiB, first use)')
 const response=await fetch(url)
 if(!response.ok||!response.body)throw Error('Recognizer download failed: '+response.status)
 const reader=response.body.getReader(),model=new Uint8Array(bytes)
 let offset=0,last=0
 try{
  for(;;){
   const {done,value}=await reader.read()
   if(done)break
   if(value){if(offset+value.length>model.length)throw Error('Unexpected recognizer size');model.set(value,offset);offset+=value.length}
   const now=Date.now()
   if(now-last>=300){send('Downloading '+label+' recognizer '+Math.floor(100*offset/model.length)+'% ('+(offset/1048576).toFixed(1)+' / '+size+' MiB)');last=now}
  }
 }finally{reader.releaseLock()}
 if(offset!==model.length)throw Error('Recognizer download incomplete; retry on a stable connection')
 send('Verifying '+label+' recognizer')
 if(!await valid(model))throw Error('Recognizer integrity check failed')
 try{await manager.saveModelToCacheByUrl(url,model)}catch{send('Model loaded; browser cache unavailable. This session can still use it.')}
 return model
}
const models={
 hi:['Xenova/mms-tts-hin','3fc18cc9d5ce10023fb0d22e8339e318fdcae9d9'],
 en:['Xenova/mms-tts-eng','3f8955a2adbd6487ce57420620d4916de22b9dac']
} as const
const scope=self as any
let readyASR:any,readyASRLanguage:string|undefined,readyVoice:any,readyVoiceLanguage:string|undefined
scope.onmessage=async({data}:MessageEvent)=>{
 let phase='Initializing'
 const send=(stage:string)=>{phase=stage;scope.postMessage({stage})}
 try{
  if(data.task==='asr'||data.task==='prepare-asr'){
   const lang=data.language==='en'?'en':'hi'
   const small=lang==='hi'&&data.small===true
   const asrKey=small?'hi-small':lang
   let service=readyASRLanguage===asrKey?readyASR:undefined
   if(!service){
    // The recognition runtime requires shared memory. Avoid a 78 MiB download on incompatible browsers.
    if(typeof SharedArrayBuffer==='undefined')throw Error('Speech recognition needs a recent browser with secure WebAssembly shared memory. Use Instant enhancement (DSP) on this device.')
    send('Loading Whisper recognition runtime')
    const {WhisperWasmService,ModelManager}=await import(/* @vite-ignore */ WHISPER_RUNTIME)
    service=new WhisperWasmService({logLevel:0})
    if(!await service.checkWasmSupport())throw Error('Browser WebAssembly not supported')
    const manager=new ModelManager({logLevel:0})
    const model=lang==='hi'?await loadHindi(manager,send,small):await manager.loadModelByUrl(WHISPER_MODEL,(p:number)=>send('Downloading speech recognizer '+Math.round(p)+'%'))
    send(small?'Initializing Whisper Small':'Initializing Whisper base');await service.initModel(model)
    readyASR=service;readyASRLanguage=asrKey
   }else send('Using already prepared recognizer')
   if(data.task==='prepare-asr'){scope.postMessage({done:true,prepared:true});return}
   const input=lang==='hi'&&!small&&data.careful!==false?conditionHindiWhisper(data.samples):data.samples
   const result=await recognizeSpeech(input,async samples=>{
    const decoded=await service.transcribe(samples,undefined,{language:lang,translate:false,threads:2})
    return decoded.segments
   },data.careful!==false,send,{raw:data.samples,language:lang,compare:data.compare===true})
   scope.postMessage({done:true,...result})
   return
  }
  const lib=await import(/* @vite-ignore */ RUNTIME)
  lib.env.allowLocalModels=false
  lib.env.useBrowserCache=true
  lib.env.backends.onnx.wasm.numThreads=1
  lib.env.backends.onnx.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6/dist/'
  const key:keyof typeof models=data.language==='en'?'en':'hi'
  const [repo,revision]=models[key]
  let pipe=readyVoiceLanguage===key?readyVoice:undefined
  if(!pipe){
   pipe=await lib.pipeline('text-to-speech',repo,{revision,device:'wasm',dtype:'q8',progress_callback:(p:any)=>{
    if(p.status==='progress')send('Loading neural voice file '+Math.round(p.progress||0)+'%')
    else if(p.status==='initiate')send('Loading voice model')
   }})
   readyVoice=pipe;readyVoiceLanguage=key
  }else send('Using already prepared neural voice')
  if(data.task==='prepare-voice'){scope.postMessage({done:true,prepared:true});return}
  const texts:string[]=Array.isArray(data.texts)?data.texts:[data.text],audioParts:Float32Array[]=[]
  let rate=0
  for(let j=0;j<texts.length;j++){
   const chunks=splitText(spokenDigits(texts[j],key)),parts:Float32Array[]=[]
   for(let i=0;i<chunks.length;i++){
    send('Synthesizing '+(key==='hi'?'Hindi':'English')+' speech · run '+(j+1)+' of '+texts.length+', part '+(i+1)+' of '+chunks.length)
    const result=await pipe(chunks[i])
    if(!result.audio?.length)throw Error('Voice model produced an empty part')
    if(rate&&rate!==result.sampling_rate)throw Error('Voice model sample rate changed')
    rate=result.sampling_rate;parts.push(new Float32Array(result.audio))
   }
   audioParts.push(joinSpeechParts(parts,rate))
  }
  scope.postMessage({done:true,audioParts,rate},audioParts.map(a=>a.buffer))
 }catch(e){scope.postMessage({error:phase+': '+String(e)})}
}
