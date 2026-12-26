// Dedicated one-shot workers release model memory between stages.
const RUNTIME='https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6/dist/transformers.min.js'
const WHISPER_RUNTIME='/vendor/whisper-wasm/index.es.js'
const WHISPER_MODEL='https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base-q5_1.bin'
const HINDI_MODEL='https://huggingface.co/khidrew/whisper-base-hindi-ggml/resolve/3f9a634b0f5ff626620c48034f9201084660d440/ggml-base-hi.bin'
const models={
 hi:['Xenova/mms-tts-hin','3fc18cc9d5ce10023fb0d22e8339e318fdcae9d9'],
 en:['Xenova/mms-tts-eng','3f8955a2adbd6487ce57420620d4916de22b9dac']
} as const
const scope=self as any
scope.onmessage=async({data}:MessageEvent)=>{
 let phase='Initializing'
 const send=(stage:string)=>{phase=stage;scope.postMessage({stage})}
 try{
  if(data.task==='asr'){
   send('Loading Whisper recognition runtime')
   const {WhisperWasmService,ModelManager}=await import(/* @vite-ignore */ WHISPER_RUNTIME)
   const service=new WhisperWasmService({logLevel:0})
   if(!await service.checkWasmSupport())throw Error('Browser WebAssembly not supported')
   const manager=new ModelManager({logLevel:0})
   const model=await manager.loadModelByUrl(data.language==='hi'?HINDI_MODEL:WHISPER_MODEL,(p:number)=>send('Downloading speech recognizer '+Math.round(p)+'%'))
   send('Initializing Whisper base')
   await service.initModel(model)
   send('Recognizing '+(data.language==='en'?'English':'Hindi')+' speech')
   const result=await service.transcribe(data.samples,undefined,{language:data.language==='en'?'en':'hi',translate:false,threads:2})
   scope.postMessage({done:true,text:result.segments.map((s:any)=>s.text).join(' ').trim()})
   return
  }
  const lib=await import(/* @vite-ignore */ RUNTIME)
  lib.env.allowLocalModels=false
  lib.env.useBrowserCache=true
  lib.env.backends.onnx.wasm.numThreads=1
  lib.env.backends.onnx.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6/dist/'
  const key:keyof typeof models=data.language==='en'?'en':'hi'
  const [repo,revision]=models[key]
  const pipe=await lib.pipeline('text-to-speech',repo,{revision,device:'wasm',dtype:'q8',progress_callback:(p:any)=>{
   if(p.status==='progress')send('Downloading voice model '+Math.round(p.progress||0)+'%')
   else if(p.status==='initiate')send('Loading voice model')
  }})
  send('Synthesizing clear speech')
  const result=await pipe(data.text)
  const audio=new Float32Array(result.audio)
  scope.postMessage({done:true,audio,rate:result.sampling_rate},[audio.buffer])
 }catch(e){scope.postMessage({error:phase+': '+String(e)})}
}
