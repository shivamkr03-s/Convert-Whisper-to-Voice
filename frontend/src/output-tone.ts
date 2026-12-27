import {matchDuration} from './speech-quality.ts'

export const tones=['Natural','Warm','Clear','Original'] as const
export type Tone=typeof tones[number]

// Process a fresh copy of the mono PCM master. Never stack EQ or tempo changes.
export function finishWav(master:string,tone:Tone,speed:number){
 if(!tones.includes(tone)||!Number.isFinite(speed)||speed<.85||speed>1.15)throw Error('Invalid output settings')
 const bytes=Uint8Array.from(atob(master),c=>c.charCodeAt(0))
 const d=new DataView(bytes.buffer),rate=d.getUint32(24,true)
 if(bytes.length<46||d.getUint32(36)!==0x64617461||d.getUint16(20,true)!==1||d.getUint16(22,true)!==1||
    d.getUint16(34,true)!==16||rate<8000||rate>48000||d.getUint32(40,true)!==bytes.length-44)throw Error('Expected mono PCM WAV output')
 const n=(bytes.length-44)/2
 if(tone==='Original'&&speed===1)return {audio:master,rate,seconds:n/rate}
 const x=new Float32Array(n)
 const coeff=(hz:number)=>1-Math.exp(-2*Math.PI*hz/rate)
 const highPass=coeff(60),lowPass=coeff(400),presence=coeff(1800),air=coeff(4800)
 let dc=0,body=0,mid=0,top=0,peak=0,energy=0,sibilance=0
 const warmth=tone==='Warm'?.36:tone==='Clear'?-.08:.12
 const clarity=tone==='Clear'?.42:tone==='Warm'?-.08:.09
 for(let i=0;i<n;i++){
  const v=d.getInt16(44+2*i,true)/32768
  if(tone==='Original'){x[i]=v;continue}
  dc+=highPass*(v-dc)
  const dry=v-dc
  body+=lowPass*(dry-body)
  mid+=presence*(dry-mid)
  top+=air*(dry-top)
  const hiss=dry-top
  energy+=.006*(dry*dry-energy)
  sibilance+=.006*(hiss*hiss-sibilance)
  const tame=Math.min(.52,Math.max(0,(sibilance/(energy+1e-8)-.035)*2.8))
  const shaped=dry+warmth*body+clarity*(top-mid)-tame*hiss
  // Soft compression keeps strong syllables from dominating the quiet ones.
  x[i]=shaped/Math.sqrt(1+7*energy)
  peak=Math.max(peak,Math.abs(x[i]))
 }
 const gain=tone==='Original'?1:Math.min(2.2,.93/Math.max(peak,1e-6))
 const y=speed===1?x:matchDuration(x,rate,n/rate/speed)
 const out=new Uint8Array(44+2*y.length),view=new DataView(out.buffer)
 out.set(bytes.subarray(0,44))
 view.setUint32(4,out.length-8,true)
 view.setUint32(40,out.length-44,true)
 const fade=Math.max(1,Math.min(Math.floor(y.length/2),Math.round(rate*.005)))
 for(let i=0;i<y.length;i++){
  const scale=tone==='Original'?1:Math.min(1,i/fade,(y.length-1-i)/fade)
  view.setInt16(44+i*2,Math.max(-32768,Math.min(32767,Math.round(y[i]*gain*scale*32768))),true)
 }
 let binary=''
 for(let i=0;i<out.length;i+=16384)binary+=String.fromCharCode(...out.subarray(i,i+16384))
 return {audio:btoa(binary),rate,seconds:y.length/rate}
}
