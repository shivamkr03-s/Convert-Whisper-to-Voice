import {planSpeechChunks,normalizeChunk,splitText,joinSpeechParts,RATE,spokenDigits} from './speech-quality'
// A single resident model worker is reused for repeated same-stage conversions.
const RUNTIME='https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6/dist/transformers.min.js'
const WHISPER_RUNTIME='/vendor/whisper-wasm/index.es.js'
const WHISPER_MODEL='https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base-q5_1.bin'
const HINDI_FULL_MODEL='https://huggingface.co/khidrew/whisper-base-hindi-ggml/resolve/3f9a634b0f5ff626620c48034f9201084660d440/ggml-base-hi.bin'
// Quantized form of the same Collabora Hindi base (CC BY 4.0).
const HINDI_FAST_MODEL='https://huggingface.co/winshades/whisper-base-hindi-ggml/resolve/fa99016baaa7d1f2ad01885d98d693c49dea4b69/ggml-whisper-base-hindi-q8_0.bin'
const HINDI_FAST_BYTES=81768602
const HINDI_FAST_SHA='9b33b6720f0a5ee7e979ecc63765e995ef932d9c24d259639aca32b7f005d955'
async function loadHindi(manager:any,send:(stage:string)=>void){
 const cached=await manager.getCachedModelByUrl(HINDI_FAST_MODEL)
 if(cached?.length===HINDI_FAST_BYTES){send('Using cached compact Hindi recognizer');return cached}
 // Preserve existing full model downloads rather than forcing a fresh download.
 const full=await manager.getCachedModelByUrl(HINDI_FULL_MODEL)
 if(full?.length>100000000){send('Using previously cached Hindi recognizer');return full}
 send('Downloading compact speech recognizer (78 MiB, first use)')
 const response=await fetch(HINDI_FAST_MODEL)
 if(!response.ok||!response.body)throw Error('Recognizer download failed: '+response.status)
 const reader=response.body.getReader(),model=new Uint8Array(HINDI_FAST_BYTES)
 let offset=0,last=0
 try{
  for(;;){
   const {done,value}=await reader.read()
   if(done)break
   if(value){if(offset+value.length>model.length)throw Error('Unexpected recognizer size');model.set(value,offset);offset+=value.length}
   const now=Date.now()
   if(now-last>=300){send('Downloading compact speech recognizer '+Math.floor(100*offset/model.length)+'% ('+(offset/1048576).toFixed(1)+' / 78 MiB)');last=now}
  }
 }finally{reader.releaseLock()}
 if(offset!==model.length)throw Error('Recognizer download incomplete; retry on a stable connection')
 send('Verifying compact speech recognizer')
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',model)),b=>b.toString(16).padStart(2,'0')).join('')
 if(hash!==HINDI_FAST_SHA)throw Error('Recognizer integrity check failed')
 try{await manager.saveModelToCacheByUrl(HINDI_FAST_MODEL,model)}catch{send('Model loaded; browser cache unavailable. This session can still use it.')}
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
   let service=readyASRLanguage===lang?readyASR:undefined
   if(!service){
    send('Loading Whisper recognition runtime')
    const {WhisperWasmService,ModelManager}=await import(/* @vite-ignore */ WHISPER_RUNTIME)
    service=new WhisperWasmService({logLevel:0})
    if(!await service.checkWasmSupport())throw Error('Browser WebAssembly not supported')
    const manager=new ModelManager({logLevel:0})
    const model=lang==='hi'?await loadHindi(manager,send):await manager.loadModelByUrl(WHISPER_MODEL,(p:number)=>send('Downloading speech recognizer '+Math.round(p)+'%'))
    send('Initializing Whisper base');await service.initModel(model)
    readyASR=service;readyASRLanguage=lang
   }else send('Using already prepared recognizer')
   if(data.task==='prepare-asr'){scope.postMessage({done:true,prepared:true});return}
   const spans=planSpeechChunks(data.samples,data.careful!==false),parts:string[]=[],missing:string[]=[]
   for(let i=0;i<spans.length;i++){
    const {start,end}=spans[i]
    send('Recognizing '+(data.language==='en'?'English':'Hindi')+' speech · part '+(i+1)+' of '+spans.length)
    const samples=normalizeChunk(data.samples.subarray(start,end))
    const result=await service.transcribe(samples,undefined,{language:data.language==='en'?'en':'hi',translate:false,threads:2})
    const text=result.segments.map((s:any)=>s.text).join(' ').trim()
    if(text)parts.push(text)
    else missing.push((start/RATE).toFixed(1)+'–'+(end/RATE).toFixed(1)+' s')
   }
   scope.postMessage({done:true,text:parts.join(' ').trim(),missing,parts:spans.length})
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
