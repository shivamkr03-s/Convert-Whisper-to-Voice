import { useRef, useEffect } from 'react'
import WaveSurfer from 'wavesurfer.js'
import {ResponsiveContainer,LineChart,Line,Tooltip,XAxis,YAxis} from 'recharts'
export function Wave({audio}:{audio:HTMLAudioElement}){
 const box=useRef<HTMLDivElement>(null)
 useEffect(()=>{
  const w=WaveSurfer.create({container:box.current!,media:audio,height:72,barWidth:2,barGap:2,barRadius:3,waveColor:'#8781ff',progressColor:'#36c5fd'})
  return ()=>w.destroy()
 },[audio])
 return <div ref={box}/>
}
export function Plot({data,color='#8878ff'}:{data:number[],color?:string}){
 return <ResponsiveContainer height={120} width="100%"><LineChart data={data.map((value,i)=>({i,value}))}><XAxis dataKey="i" hide/><YAxis width={46} fontSize={10}/><Tooltip contentStyle={{background:'#10182a'}}/><Line dataKey="value" dot={false} stroke={color} isAnimationActive={false}/></LineChart></ResponsiveContainer>
}
