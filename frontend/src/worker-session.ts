// A single initialized resident worker; never keep ASR and TTS in memory together.
type Progress=(stage:string)=>void
type WorkerLike={terminate():void}
type Entry<W>={key:string,worker:W,state:'preparing'|'busy'|'idle',ready:Promise<boolean>,listeners:Set<Progress>,timer?:ReturnType<typeof setTimeout>}

export class SingleModelSession<W extends WorkerLike>{
 private resident?:Entry<W>
 private generation=0
 cancel(abort:(worker:W)=>void){
  this.generation++
  const entry=this.resident
  if(entry){abort(entry.worker);this.clear(entry)}
 }
 private make:()=>W
 private run:(worker:W,data:any,progress:Progress,transfer:Transferable[])=>Promise<any>
 private idleMs:number
 constructor(make:()=>W,run:(worker:W,data:any,progress:Progress,transfer:Transferable[])=>Promise<any>,idleMs=150000){
  this.make=make;this.run=run;this.idleMs=idleMs
 }
 private clear(entry:Entry<W>){
  clearTimeout(entry.timer)
  if(this.resident===entry)this.resident=undefined
  entry.listeners.clear()
  entry.worker.terminate()
 }
 private idle(entry:Entry<W>){
  if(this.resident!==entry)return
  clearTimeout(entry.timer)
  entry.state='idle'
  entry.timer=setTimeout(()=>{if(this.resident===entry&&entry.state==='idle')this.clear(entry)},this.idleMs)
 }
 prepare(key:string,data:any,progress:Progress):Promise<boolean>{
  const existing=this.resident
  if(existing?.key===key){
   if(existing.state==='busy')return Promise.resolve(false)
   if(existing.state==='idle'){this.idle(existing);progress('Using already prepared model');return Promise.resolve(true)}
   existing.listeners.add(progress);return existing.ready
  }
  // Background warmup must never interrupt another conversion or allocate a
  // second model while the preceding one is still loading.
  if(existing&&existing.state!=='idle')return Promise.resolve(false)
  if(existing)this.clear(existing)
  const worker=this.make(),listeners=new Set<Progress>([progress])
  const entry:Entry<W>={key,worker,listeners,state:'preparing',ready:Promise.resolve(false)}
  this.resident=entry
  entry.ready=Promise.resolve().then(()=>{
   if(this.resident!==entry)throw Error('Cancelled')
   return this.run(worker,data,stage=>listeners.forEach(fn=>fn(stage)),[])
  }).then(()=>{
   listeners.clear();this.idle(entry);return true
  }).catch(()=>{this.clear(entry);return false})
  return entry.ready
 }
 async execute(key:string,data:any,progress:Progress,transfer:Transferable[]=[]):Promise<any>{
  // Wait for any already-running preparation, even when it is for another
  // language. Release that model before allocating this stage.
  if(this.resident?.state==='preparing'){
   const generation=this.generation
   progress('Finishing automatic model preparation')
   await this.resident.ready
   if(generation!==this.generation)throw Error('Cancelled')
  }
  let entry=this.resident
  if(entry?.state==='busy')throw Error('Another conversion is running. Retry after it finishes.')
  if(entry&&entry.key!==key){this.clear(entry);entry=undefined}
  if(entry)progress('Reusing initialized neural model')
  else {
   entry={key,worker:this.make(),listeners:new Set(),state:'busy',ready:Promise.resolve(true)}
   this.resident=entry
  }
  clearTimeout(entry.timer);entry.state='busy'
  try{
   const out=await this.run(entry.worker,data,progress,transfer)
   this.idle(entry);return out
  }catch(error){this.clear(entry);throw error}
 }
 dispose(){if(this.resident?.state==='idle')this.clear(this.resident)}
}
