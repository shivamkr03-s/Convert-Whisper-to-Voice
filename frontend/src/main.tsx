import {createRoot} from 'react-dom/client'
import {useState,useEffect,useRef} from 'react'
import {motion} from 'framer-motion'
import {AudioLines,ArrowRight,ChartNoAxesCombined,Database,History,Mic,Sun,Moon,BookOpen,SlidersHorizontal,ShieldCheck,WandSparkles,Headphones,Activity,Languages,ArrowUpRight} from 'lucide-react'
import {api,Input,Player,type Clip,type T} from './audio'
import {names,experimentalNames,Analysis,History as Archive,Recorder,Models,About} from './pages'
import {portable,browserNeural} from './portable'
import {BrowserDataset} from './BrowserDataset'
import './style.css'

const nav=[['Voice converter','आवाज़ बदलें',AudioLines],['Audio analysis','विश्लेषण',Activity],['Dataset studio','डेटासेट',Database],['Performance','प्रदर्शन',ChartNoAxesCombined],['History','इतिहास',History],['Research','शोध',BookOpen]] as const
function Ribbon(){
 return <svg className="ribbon" aria-hidden viewBox="0 0 640 220" preserveAspectRatio="none">
 <defs><linearGradient id="sound"><stop stopColor="#3384ff" stopOpacity="0"/><stop offset=".28" stopColor="#379aff"/><stop offset=".56" stopColor="#7862ff"/><stop offset=".79" stopColor="#c290ff"/><stop offset="1" stopColor="#675cea" stopOpacity=".2"/></linearGradient></defs>
 {Array.from({length:54},(_,i)=>{
 const f=i/53
 const pts=Array.from({length:201},(_,j)=>{
 const x=j/200
 const y=111+Math.sin(x*16+f*3.4)*Math.exp(-((x-.63)**2)*11)*(35+50*f)+Math.cos(23*x-2*f)*18
 return [640*x,y].join(',')}).join(' ')
 return <polyline key={i} points={pts} fill="none" stroke="url(#sound)" strokeWidth=".95" opacity={.27+.5*Math.pow(Math.cos(f*6),8)}/>})}</svg>
}

function App(){
 const [hi,hindi]=useState(false),[light,theme]=useState(false),[page,go]=useState(0),[status,system]=useState<any>()
 const [a,input]=useState<Clip>(),[b,output]=useState<Clip>(),[method,choose]=useState(browserNeural?'regen':'dsp'),[trans,text]=useState(''),[elapsed,seconds]=useState(0)
 const [busy,stage]=useState(''),[error,err]=useState(''),[warning,setWarning]=useState(''),[careful,setCareful]=useState(true),[keepDuration,setKeepDuration]=useState(true),[noise,reduce]=useState(true),[save,keep]=useState(false)
 const [quick,auto]=useState(false),[language,setLanguage]=useState<'hi'|'en'>('hi'),current=useRef(0)
 const t:T=(x,y)=>hi?y:x
 useEffect(()=>{api('system/status').then(system).catch(()=>err('Start the local API to continue.'))},[])
 useEffect(()=>{document.documentElement.lang=hi?'hi':'en';document.body.className=light?'light':''},[hi,light])
 function reset(c?:Clip){current.current++;input(c);output(undefined);text('');seconds(0);err('');setWarning('');stage('')}
 async function convert(clip?:Clip,corrected?:string,reviewOnly=false){
  const token=++current.current
  stage('Queued');err('');setWarning('');output(undefined);if(!corrected)text('')
  try{
   const r=await api('audio/convert',{audio:clip?.audio,method,denoise:noise,save,language,transcript:corrected,careful,reviewOnly,keepDuration})
   while(current.current===token){
    await new Promise(resolve=>setTimeout(resolve,350))
    const j=await api('jobs/'+r.id)
    if(token!==current.current)return
    if(j.transcript)text(j.transcript)
    if(j.stage==='Error')throw Error(j.error)
    if(j.stage==='Done'){
     if(j.output)output({audio:j.output,name:'SwarAI-'+method+'.wav',seconds:(atob(j.output).length-44)/(2*j.rate),rate:j.rate})
     setWarning(j.warning||'')
     text(j.transcript);seconds(j.seconds)
     void api('jobs/'+r.id,undefined,'DELETE').catch(()=>{})
     break
    }
    stage(j.stage)
   }
  }catch(e){if(token===current.current)err(String(e))}finally{if(token===current.current)stage('')}
 }
 function select(m:string){reset(a);choose(m)}
 const studio=<>
 <div className="hero"><Ribbon/><div><h1>{t('Convert Whisper','फुसफुसाहट से')} <span>{t('to Voice','आवाज़ तक')}</span></h1>
 <p>{t('Record or upload a Hindi whisper and compare the sound.','हिंदी में रिकॉर्ड करें या फ़ाइल चुनें और आवाज़ की तुलना करें।')}</p></div></div>
 <div className="columns studio">
 <section><div className="row"><h2><Mic/>{t('Original whisper','मूल फुसफुसाहट')}</h2><small className="tag">हिन्दी</small></div>
 <Input key={a?.name} t={t} clip={a} change={c=>{reset(c);if(c&&quick)void convert(c)}}/></section>
 <section><div className="row"><h2><Headphones/>{t('Generated audio','निर्मित ऑडियो')}</h2><small className="tag">{b?b.seconds.toFixed(2)+' s audio · '+elapsed.toFixed(1)+' s processing':t('Output','आउटपुट')}</small></div>
 {b?<><Player key={b.audio.slice(-70)} t={t} clip={b} remove={()=>reset(a)}/>{browserNeural&&b.rate===16000&&<button className='link' onClick={()=>reset(b)}>Use output as input</button>}</>:<div className={'out '+(busy?'running':'')}>
 <div className="bars">{Array.from({length:61},(_,i)=><i key={i} style={{height:5+Math.pow(Math.sin(i*.26),2)*Math.pow(Math.sin(i*.052),2)*(35+41*Math.abs(Math.sin(12*i))),animationDelay:i*.04+'s'}}/>)}</div>
 <strong>{busy||t('Waiting for conversion','रूपांतरण की प्रतीक्षा')}</strong><small>{t('Play and download your result here','यहाँ सुनें और डाउनलोड करें')}</small></div>}</section></div>
 <section className="controls"><div className="row wrap"><h2><SlidersHorizontal/>{t('Conversion settings','रूपांतरण सेटिंग')}</h2>
 <small>{t('Input','इनपुट')} · WAV, MP3, M4A, FLAC, OGG, WebM</small></div>
 <div className="settings"><div><label htmlFor="method">{t('Method','तरीका')}</label>
 <select id="method" disabled={!!busy} value={method} onChange={e=>select(e.target.value)}>{Object.entries(portable?names:{...names,...experimentalNames}).filter(([k])=>!k.endsWith('_residual_exp')||status?.models[k]).map(([k,n])=><option key={k} value={k} disabled={!status?.models[k]}>{n}{status?.models[k]?'':' · '+t('Unavailable','अनुपलब्ध')}</option>)}</select>{browserNeural&&method==='regen'&&<><label htmlFor="speech-language">Speech language</label><select id="speech-language" value={language} disabled={!!busy} onChange={e=>{setLanguage(e.target.value==='en'?'en':'hi');reset(a)}}><option value="hi">Hindi</option><option value="en">English</option></select><label htmlFor="recognition-quality">Recognition mode</label><select id="recognition-quality" disabled={!!busy} value={careful?'careful':'fast'} onChange={e=>setCareful(e.target.value==='careful')}><option value="careful">Accurate · pause-aware</option><option value="fast">Fast · whole clip</option></select><label><input type="checkbox" checked={keepDuration} disabled={!!busy} onChange={e=>setKeepDuration(e.target.checked)}/> Keep original duration (pitch-preserving)</label></>}</div>
 <div className="grid gap-3"><label><input type="checkbox" checked={noise} onChange={e=>reduce(e.target.checked)}/>{t('Noise reduction','शोर कम करें')}</label>
 {!portable&&<label><input type="checkbox" checked={keepDuration} onChange={e=>setKeepDuration(e.target.checked)}/>Keep original duration (pitch-preserving)</label>}
 {!portable&&<label><input type="checkbox" checked={save} onChange={e=>keep(e.target.checked)}/>{t('Save to history','इतिहास में रखें')}</label>}</div>
 <button className="btn primary" disabled={!a||!!busy||!status?.models[method]} onClick={()=>a&&convert(a)}><WandSparkles/>{busy||t('Convert audio','आवाज़ बदलें')}<ArrowRight/></button></div>
 <div className="row wrap notice"><small>{method==='dsp'?t('DSP experiment · Adds synthetic pitch without AI. Direct models need trained weights.','DSP प्रयोग · कृत्रिम पिच जोड़ता है। AI के लिए प्रशिक्षित मॉडल चाहिए।'):method.endsWith('_exp')?'Synthetic research pilot: evaluated on simulated whispers only. Real-whisper quality and speaker identity are unverified.':method==='regen'?t('AI regeneration · Voice and words may change.','AI पुनर्निर्माण · आवाज़ और शब्द बदल सकते हैं।'):t('Experimental AI · Identity may change.','प्रायोगिक AI · आवाज़ बदल सकती है।')}</small>
 <label><input type="checkbox" checked={quick} onChange={e=>auto(e.target.checked)}/>{t('Auto-convert next clip','अगली क्लिप स्वतः बदलें')}</label></div></section>
  {browserNeural&&<section><div className="row wrap"><h2>Local GPU research methods</h2><small className="tag">Local only · no cloud audio upload</small></div><p>CNN + BiLSTM, Conformer, and WavLM + ECAPA + Conformer run on your laptop through the installed SwarAI backend. The three trained synthetic pilots are experimental; real-whisper quality is not validated. Open the local workspace after starting Start-Research-Pilot.bat in the project folder.</p><a className="btn" href="http://127.0.0.1:8000/" target="_blank" rel="noopener noreferrer">Open local GPU workspace <ArrowUpRight/></a></section>}
{error&&<div role="alert">{error}</div>}
 {warning&&<div role="status" className="notice">{warning}</div>}
 {a&&!portable&&<div className="row wrap"><button className="link" onClick={()=>go(1)}>{t('Analyze audio','विश्लेषण करें')}<ArrowUpRight/></button>
 {status?.models.asr&&!trans&&<button className="link" onClick={()=>api('audio/transcribe',{audio:a.audio}).then(j=>text(j.text)).catch(e=>err(String(e)))}>{t('Transcribe Hindi','हिंदी में लिखें')}</button>}</div>}
 {browserNeural&&method==='regen'&&<section><h2>Review or generate transcript</h2><p>Whisper ASR + MMS neural TTS. A new voice is synthesized; original speaker identity is not preserved. Academic/non-commercial research only. First use downloads model weights; audio stays on your device. Pause-aware recognition processes separate audible phrases without dropping quieter speech. Always review uncertain words. The complete transcript stays editable; synthesis has a separate 4,000-character interactive budget.</p><textarea aria-label="Editable transcript" rows={3} disabled={!!busy} value={trans} onChange={e=>text(e.target.value)} placeholder={language==='hi'?'Enter Hindi text in Devanagari':'Enter English text'} className="w-full border rounded p-3 mt-3"/><div className="row wrap"><button className="btn" disabled={!!busy||!a} onClick={()=>convert(a,undefined,true)}>Transcribe only</button><button className="btn" disabled={!!busy||!trans.trim()} onClick={()=>convert(a,trans)}>Generate from transcript</button></div></section>}
 {trans&&!(browserNeural&&method==='regen')&&<section><h2>{t('Hindi transcript','हिंदी प्रतिलेख')}</h2><p>{trans}</p></section>}
 {portable?<p>{t('Audio stays in this tab. Download the WAV before closing it.','ऑडियो इसी टैब में रहता है। बंद करने से पहले WAV डाउनलोड करें।')}</p>:<details><summary>{t('How it works','यह कैसे काम करता है')}</summary><p>{t('Start with a short phrase. Choose a method, convert and listen to both clips. Use Audio analysis to inspect the result or Dataset studio to record paired examples for training.','एक छोटा वाक्य रिकॉर्ड करें। तरीका चुनें और दोनों आवाज़ें सुनें। विश्लेषण में परिणाम देखें या डेटासेट में जोड़ी बनाएँ।')}</p></details>}</>
 return <div className="shell"><aside><div className="brand"><span><AudioLines size={26}/></span>Swar<b>AI</b></div>
 <nav>{nav.map(([en,h,I],i)=>portable&&!(browserNeural?[0,2,5]:[0,5]).includes(i)?null:<button key={en} className={page===i?'active':''} onClick={()=>go(i)}><I/>{t(en,h)}</button>)}</nav>
 <div className="privacy"><ShieldCheck/><strong>{t('Private by default','निजी रिकॉर्डिंग')}</strong><p>{t('Recordings stay on this device unless you export them.','रिकॉर्डिंग इस डिवाइस पर रहती हैं।')}</p></div></aside>
 <main><header><div className="flex items-center gap-2"><span className={status?'dot':''}/>{portable?t('Browser demo','ब्राउज़र डेमो'):status?t('Local workspace','स्थानीय कार्यक्षेत्र'):t('Connecting…','कनेक्ट कर रहे हैं…')}</div>
 <div className="flex items-center gap-5"><button onClick={()=>hindi(!hi)}><Languages/>{t('हिन्दी','English')}</button><button aria-label="Theme" onClick={()=>theme(!light)}>{light?<Moon/>:<Sun/>}</button></div></header>
 <motion.div className="content" key={page} initial={{opacity:0,y:4}} animate={{opacity:1,y:0}}>
 {page===0?studio:page===1?<Analysis t={t} a={a} b={b}/>:page===2?(browserNeural?<BrowserDataset t={t}/>:<Recorder t={t}/>):page===3?<Models t={t} status={status}/>:page===4?<Archive t={t} open={(x,y,r)=>{reset(x);output(y);text(r.transcript);seconds(r.seconds);choose(r.method);go(0)}}/>:<About t={t}/>}
 <footer>SwarAI &nbsp; / &nbsp; From Whispers to Words</footer>
 </motion.div></main></div>
}
createRoot(document.getElementById('root')!).render(<App/>)

