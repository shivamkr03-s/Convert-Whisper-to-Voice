// Persistence is optional. A blocked browser store must not stall a verified model.
export async function cacheAttempt<T>(operation:()=>Promise<T>,ms=8000):Promise<T|undefined>{
 let timer:ReturnType<typeof setTimeout>|undefined
 try{
  return await Promise.race([
   new Promise<undefined>(resolve=>{timer=setTimeout(resolve,ms)}),
   operation()
  ])
 }catch{return undefined}
 finally{clearTimeout(timer)}
}

// Avoid a single 181 MiB IndexedDB record and an extra full-sized copy.
// Enqueue bounded chunks so the response can follow cache backpressure.
export function modelResponse(model:Uint8Array){
 let offset=0
 const body=new ReadableStream<Uint8Array>({
  pull(controller){
   if(offset===model.length){controller.close();return}
   const slice=model.slice(offset,offset+1024*1024)
   offset+=slice.length
   controller.enqueue(slice)
  }
 })
 return new Response(body,{headers:{'Content-Length':String(model.length)}})
}
