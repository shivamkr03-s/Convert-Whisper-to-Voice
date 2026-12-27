const CACHE="swarai-shell-361be8adf5a68922";const ASSETS=["/index.html","/swarai.webmanifest","/swarai-icon-192.png","/swarai-icon-512.png","/assets/index-ChqZiHaq.css","/assets/index-CmfJt0JV.js","/assets/neural-AZs30NME.js","/assets/neural-worker-p_EDqvoW.js"];
self.addEventListener('install',event=>event.waitUntil(caches.open(CACHE).then(cache=>cache.addAll(ASSETS))));
self.addEventListener('activate',event=>event.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith('swarai-shell-')&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',event=>{
 const r=event.request,u=new URL(r.url);
 if(r.method!=='GET'||u.origin!==self.location.origin||u.search)return;
 if(r.mode==='navigate'&&(u.pathname==='/'||u.pathname==='/index.html')){
  event.respondWith(fetch(r).catch(async()=>{const c=await caches.open(CACHE);return (await c.match('/index.html'))||Response.error()}));return;
 }
 if(ASSETS.includes(u.pathname)) event.respondWith(caches.open(CACHE).then(async c=>(await c.match(u.pathname))||fetch(r)));
});