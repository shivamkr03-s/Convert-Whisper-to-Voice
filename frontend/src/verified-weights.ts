// Download into a fixed-size buffer. Invalid or partial files are never cached.
export async function verifiedBytes(url:string,spec:{bytes:number,sha:string},cache:Cache|undefined,send:(s:string)=>void){
 async function valid(bytes:Uint8Array<ArrayBuffer>){
  if(bytes.length!==spec.bytes)return false
  const digest=await crypto.subtle.digest('SHA-256',bytes)
  return Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('')===spec.sha
 }
 const hit=await cache?.match(url).catch(()=>undefined)
 if(hit){
  const saved=new Uint8Array(await hit.arrayBuffer())
  if(await valid(saved)){send('Using verified cached voice');return saved}
 }
 send('Downloading voice · 37 MiB')
 const response=await fetch(url)
 if(!response.ok||!response.body)throw Error('Voice download unavailable. Check your connection and retry.')
 const reader=response.body.getReader(),data=new Uint8Array(spec.bytes)
 let used=0,last=-1
 try{
  for(;;){
   const {done,value}=await reader.read()
   if(done)break
   if(used+value.length>data.length)throw Error('Unexpected voice file size')
   data.set(value,used);used+=value.length
   const pct=Math.floor(100*used/data.length)
   if(last!==pct){send('Downloading voice '+pct+'%');last=pct}
  }
 }finally{reader.releaseLock()}
 if(used!==data.length||!await valid(data))throw Error('Voice file is incomplete or corrupt. Please retry.')
 if(cache)await cache.put(url,new Response(data,{headers:{'Content-Length':String(used)}})).catch(()=>send('Voice ready without persistent cache'))
 return data
}
