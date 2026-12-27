// Content-first, offline enhancement. It never decodes or regenerates words.
// Adds a controlled synthetic tonal component only in vowel-like regions;
// original phase/timing and consonant energy remain in the output.
const RATE=16000
const clamp=(x:number,lo:number,hi:number)=>Math.min(hi,Math.max(lo,x))
export function enhanceSpeech(input:Int16Array,denoise:boolean):Int16Array{
 const n=input.length
 if(!n)throw Error('No usable signal')
 const source=new Float32Array(n),env=new Float32Array(n),voicing=new Float32Array(n)
 let dc=0,lo=0,lp=0,hp=0,power=0,peak=0
 const levels:number[]=[]
 for(let i=0;i<n;i++){
  const a=input[i]/32768
  dc+=.008*(a-dc)
  const x=a-dc
  source[i]=x
  lo+=.30*(x-lo)
  const high=x-lo
  lp+=.007*(lo*lo-lp);hp+=.007*(high*high-hp)
  power+=.007*(x*x-power)
  env[i]=Math.sqrt(Math.max(0,power))
  peak=Math.max(peak,env[i])
  voicing[i]=clamp((lp/(lp+hp+1e-12)-.32)/.42,0,1)
  if(i%320===319)levels.push(env[i])
 }
 if(peak<.0004)throw Error('Please record a louder phrase.')
 levels.sort((a,b)=>a-b)
 // Conservative gate only during the quietest passages, not at word edges.
 const floor=Math.min(peak*.12,levels[Math.floor(levels.length*.12)]||0)
 const excitation=new Float32Array(n),harmonic=new Float32Array(n)
 let phase=0,smoothEnergy=0
 for(let i=0;i<n;i++){
  smoothEnergy+=.0014*(Math.min(1,env[i]/peak)-smoothEnergy)
  phase+=(123+22*Math.sqrt(Math.max(0,smoothEnergy)))/RATE
  if(phase>=1)phase-=1
  // Rounded glottal pulse avoids the sharp click of an impulse.
  excitation[i]=phase<.32?Math.sin(Math.PI*phase/.32)**2:0
 }
 // Apply the input's spectral envelopes to excitation. Restrict to lower
  // bands so high-frequency consonant noise stays in the original path.
 for(const f of [180,300,460,680,930,1230,1580,2000,2550,3200]){
  const r=Math.exp(-Math.PI*(130+f*.12)/RATE)
  const a=2*r*Math.cos(2*Math.PI*f/RATE),b=r*r
  let u=0,v=0,p=0,q=0,mag=0,xPrev=0,ePrev=0
  const gain=Math.sqrt(1-r)
  for(let i=0;i<n;i++){
   const x=source[i],e=excitation[i]
   const z=x-xPrev+a*u-b*v,s=e-ePrev+a*p-b*q
   v=u;u=z;q=p;p=s;xPrev=x;ePrev=e
   mag+=.012*(Math.abs(z)-mag)
   harmonic[i]+=s*mag*gain
  }
 }
 // Normalize synthesized energy locally, not with one global gain that
 // amplifies fricatives or introduces long humming tails.
 let hPower=0,voice=0,gate=1,max=0
 for(let i=0;i<n;i++){
  hPower+=.008*(harmonic[i]*harmonic[i]-hPower)
  const energy=env[i]
  const active=clamp((energy-Math.max(floor,peak*.012))/(Math.max(peak*.05,floor*2)+1e-8),0,1)
  const target=voicing[i]*active
  voice+= (target>voice?.012:.024)*(target-voice)
  const desiredGate=denoise?(.38+.62*clamp(energy/(Math.max(floor*2.4,peak*.012)+1e-8),0,1)):1
  gate+=(desiredGate>gate?.035:.008)*(desiredGate-gate)
  const h=harmonic[i]*Math.min(10,energy/(Math.sqrt(Math.max(0,hPower))+1e-7))
  // At least 80% of the source component even in strongly tonal regions.
  // Keep fricatives and stops predominantly unchanged.
  const mix=.26*voice
  source[i]=gate*((1-.10*voice)*source[i]+mix*h)
  max=Math.max(max,Math.abs(source[i]))
 }
 if(max<1e-8)throw Error('No usable signal')
 // Bounded normalization avoids boosting weak background recordings into clipping.
 const gain=Math.min(8,.88/max)
 const out=new Int16Array(n)
 for(let i=0;i<n;i++)out[i]=Math.round(32767*clamp(source[i]*gain,-.98,.98))
 return out
}
