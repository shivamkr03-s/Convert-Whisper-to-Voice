import {createHash} from 'node:crypto'
import type {Plugin} from 'vite'
/** Installable hosted shell. Never handles model downloads, audio, APIs or external URLs. */
export function hostedShell():Plugin{
 return {
  name:'swarai-hosted-shell',
  transformIndexHtml(){
   return [
    {tag:'link',attrs:{rel:'manifest',href:'/swarai.webmanifest'},injectTo:'head'},
    {tag:'link',attrs:{rel:'apple-touch-icon',href:'/swarai-icon-192.png'},injectTo:'head'},
    {tag:'script',attrs:{type:'module'},children:"if('serviceWorker' in navigator && window.isSecureContext) window.addEventListener('load',()=>navigator.serviceWorker.register('/swarai-sw.js').catch(()=>{}));",injectTo:'body'}
   ]
  },
  generateBundle(_options,bundle){
   const assets=Object.keys(bundle).filter(n=> /^assets\/[\w.-]+\.(?:js|css)$/.test(n)).sort()
   const version=createHash('sha256').update(assets.join('|')+'|shell-v1').digest('hex').slice(0,16)
   const files=['/index.html','/swarai.webmanifest','/swarai-icon-192.png','/swarai-icon-512.png',...assets.map(n=>'/'+n)]
   this.emitFile({type:'asset',fileName:'swarai.webmanifest',source:JSON.stringify({
    name:'SwarAI • Voice Studio',short_name:'SwarAI',id:'/',start_url:'/',scope:'/',display:'standalone',
    background_color:'#090c18',theme_color:'#090c18',icons:[192,512].map(n=>({src:'/swarai-icon-'+n+'.png',sizes:n+'x'+n,type:'image/png',purpose:'any'}))
   })})
   this.emitFile({type:'asset',fileName:'swarai-sw.js',source:
    'const CACHE='+JSON.stringify('swarai-shell-'+version)+';const ASSETS='+JSON.stringify(files)+';\n'+
    `self.addEventListener('install',event=>event.waitUntil(caches.open(CACHE).then(cache=>cache.addAll(ASSETS))));
self.addEventListener('activate',event=>event.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith('swarai-shell-')&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',event=>{
 const r=event.request,u=new URL(r.url);
 if(r.method!=='GET'||u.origin!==self.location.origin||u.search)return;
 if(r.mode==='navigate'&&(u.pathname==='/'||u.pathname==='/index.html')){
  event.respondWith(fetch(r).catch(async()=>{const c=await caches.open(CACHE);return (await c.match('/index.html'))||Response.error()}));return;
 }
 if(ASSETS.includes(u.pathname)) event.respondWith(caches.open(CACHE).then(async c=>(await c.match(u.pathname))||fetch(r)));
});`})
  }
 }
}
