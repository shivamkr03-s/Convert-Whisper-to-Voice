import {useRef,useEffect} from 'react'
export function Wave({audio}:{audio:HTMLAudioElement}){
 const ref=useRef<HTMLCanvasElement>(null)
 useEffect(()=>{
  let dead=false
  const ctx=new AudioContext()
  const c=ref.current!,g=c.getContext('2d')!
  let peaks:number[]=[]
  function draw(){
   g.clearRect(0,0,600,90)
   peaks.forEach((p,i)=>{
    g.fillStyle=i/150<audio.currentTime/audio.duration?'#39cafc':'#9283fc'
    g.fillRect(i*4,45-p,2,2*p)
   })
  }
  fetch(audio.src).then(r=>r.arrayBuffer()).then(a=>ctx.decodeAudioData(a)).then(buf=>{
   if(dead)return
   const x=buf.getChannelData(0),step=Math.ceil(x.length/150)
   peaks=Array.from({length:150},(_,i)=>x.subarray(i*step,i*step+step).reduce((a,b)=>Math.max(a,Math.abs(b)),0))
   const m=Math.max(...peaks,.001)
   peaks=peaks.map(x=>1+x*42/m)
   draw()
  }).catch(()=>{})
  audio.addEventListener('timeupdate',draw)
  return ()=>{dead=true;audio.removeEventListener('timeupdate',draw);void ctx.close()}
 },[audio])
 return <canvas width="600" height="90" ref={ref} className="w-full cursor-pointer" onClick={e=>{if(audio.duration)audio.currentTime=e.nativeEvent.offsetX/e.currentTarget.clientWidth*audio.duration}}/>
}
export function Plot({data,color='#9583ff'}:{data:number[],color?:string}){
 const max=Math.max(...data),min=Math.min(...data)
 return <><svg className="w-full" viewBox="0 0 450 88" preserveAspectRatio="none"><polyline fill="none" strokeWidth="1.8" stroke={color} points={data.map((a,i)=>[450*i/Math.max(1,data.length-1),84-80*(a-min)/(max-min||1)].join(',')).join(' ')}/></svg><small>{min.toFixed(3)} – {max.toFixed(3)}</small></>
}
