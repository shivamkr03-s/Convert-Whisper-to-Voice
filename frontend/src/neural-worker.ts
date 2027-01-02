import {cacheAttempt,modelResponse} from './recognizer-cache'
import {verifiedBytes} from './verified-weights'
import {recognizeSpeech,conditionHindiWhisper,splitText,joinSpeechParts} from './speech-quality'
// A single resident model worker is reused for repeated same-stage conversions.
const RUNTIME='https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6/dist/transformers.min.js'
const WHISPER_RUNTIME='/vendor/whisper-wasm/index.es.js'
const WHISPER_MODEL='https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base-q5_1.bin'
// Quantized form of the same Collabora Hindi base (CC BY 4.0).
const HINDI_FAST_MODEL='https://huggingface.co/winshades/whisper-base-hindi-ggml/resolve/fa99016baaa7d1f2ad01885d98d693c49dea4b69/ggml-whisper-base-hindi-q8_0.bin'
const HINDI_FAST_BYTES=81768602
const HINDI_FAST_SHA='9b33b6720f0a5ee7e979ecc63765e995ef932d9c24d259639aca32b7f005d955'
// Optional Hindi fine-tune of Whisper Small. Load only after explicit selection.
const HINDI_SMALL_MODEL='https://huggingface.co/Manish881/voicyos-whisper-hindi-small-ggml/resolve/f476c92dde59ab1acf6eaa2d8df2d337c506abb5/ggml-hindi-small-q5_1.bin'
async function loadRecognizer(manager:any,send:(stage:string)=>void,small:boolean,english:boolean){
 const url=english?WHISPER_MODEL:small?HINDI_SMALL_MODEL:HINDI_FAST_MODEL
 const bytes=english?59707625:small?190085487:HINDI_FAST_BYTES
 const expected=english?'422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898':small?'6813fed7ffa6c3fa14490c1f1788d2d8b6e3b7badf59a2f75fb4c5c21cf00f3f':HINDI_FAST_SHA
 const label=english?'English':small?'Hindi Small':'compact Hindi',size=Math.round(bytes/1048576)
 async function valid(model:Uint8Array,digest=expected){
  const hash=await crypto.subtle.digest('SHA-256',model as Uint8Array<ArrayBuffer>)
  return Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('')===digest
 }
 send('Checking recognizer cache')
 const store=small?await cacheAttempt(()=>self.caches.open('swarai-large-asr-v1')):undefined
 const cached=await cacheAttempt<Uint8Array|undefined>(async()=>{
  if(!small)return manager.getCachedModelByUrl(url)
  const hit=await store?.match(url)
  if(hit&&Number(hit.headers.get('Content-Length'))===bytes)return new Uint8Array(await hit.arrayBuffer())
 })
 if(cached?.length===bytes&&await valid(cached)){send('Using cached '+label+' recognizer');return cached}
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
 send('Saving verified '+label+' recognizer')
 const saved=await cacheAttempt(async()=>{
  if(small){
   if(!store)return false
   await store.put(url,modelResponse(model))
  }else await manager.saveModelToCacheByUrl(url,model)
  return true
 })
 send(saved?label+' recognizer ready · '+(small?'cached':'cache write requested'):'Model loaded; browser cache unavailable. This session can still use it.')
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
    const model=await loadRecognizer(manager,send,small,lang==='en')
    send(small?'Initializing Whisper Small':'Initializing Whisper base');await service.initModel(model)
    readyASR=service;readyASRLanguage=asrKey
   }else send('Using already prepared recognizer')
   if(data.task==='prepare-asr'){scope.postMessage({done:true,prepared:true});return}
   const input=lang==='hi'&&!small&&data.careful!==false?conditionHindiWhisper(data.samples):data.samples
   const result=await recognizeSpeech(input,async samples=>{
    const decoded=await service.transcribe(samples,undefined,{language:lang,translate:false,threads:2})
    return decoded.segments
   },data.careful!==false,send,{raw:data.samples,language:lang,compare:data.compare===true,recheck:data.recheck===true})
   scope.postMessage({done:true,...result})
   return
  }
  const lib=await import(/* @vite-ignore */ RUNTIME)
  lib.env.allowLocalModels=false
  lib.env.useBrowserCache=false
  lib.env.backends.onnx.wasm.numThreads=1
  lib.env.backends.onnx.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6/dist/'
  const key:keyof typeof models=data.language==='en'?'en':'hi'
  const [repo,revision]=models[key]
  let pipe=readyVoiceLanguage===key?readyVoice:undefined
  if(!pipe){
   // Use only the verified bytes, even on a cache hit. Do not let the
   // runtime perform a second, unverified download if its cache misses.
   const url='https://huggingface.co/'+repo+'/resolve/'+revision+'/onnx/model_quantized.onnx'
   const spec=key==='hi'
    ?{bytes:38368171,sha:'ac30287f8b50c9eecb3959cea623ebc4b82bff4dcbb9b63eebc100034be065d8'}
    :{bytes:38361643,sha:'13cf610a20d9bec7d8948801ab073a65d85bf65b793927e3243f6fbf367cd0a5'}
   const cache=await self.caches?.open('transformers-cache').catch(()=>undefined)
   let bytes:Uint8Array<ArrayBuffer>|undefined=await verifiedBytes(url,spec,cache,send)
   lib.env.useCustomCache=true
   lib.env.customCache={
    match:async (path:string)=>{
     if(path===url&&bytes)return new Response(bytes,{headers:{'Content-Length':String(bytes.length)}})
     if(!path.startsWith('https://'))return undefined
     if(path.endsWith('.onnx'))return new Response(null,{status:400})
     return cache?.match(path).catch(()=>undefined)
    },
    put:async (path:string,res:Response)=>{if(!path.endsWith('.onnx'))await cache?.put(path,res).catch(()=>{})}
   }
   send('Initializing verified neural voice')
   pipe=await lib.pipeline('text-to-speech',repo,{revision,device:'wasm',dtype:'q8',progress_callback:(p:any)=>{
    if(p.status==='progress')send('Loading neural voice file '+Math.round(p.progress||0)+'%')
    else if(p.status==='initiate')send('Loading voice model')
   }})
   bytes=undefined;lib.env.customCache=null
   readyVoice=pipe;readyVoiceLanguage=key
  }else send('Using already prepared neural voice')
  if(data.task==='prepare-voice'){scope.postMessage({done:true,prepared:true});return}
  const texts:string[]=Array.isArray(data.texts)?data.texts:[data.text],audioParts:Float32Array[]=[]
  let rate=0
  for(let j=0;j<texts.length;j++){
   const chunks=splitText(texts[j]),parts:Float32Array[]=[]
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
