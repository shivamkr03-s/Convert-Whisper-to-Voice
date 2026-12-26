import {useState,useEffect} from 'react'
import {Input,type Clip,type T} from './audio'
import prompts from './pilot-prompts.json'
type Pair={speaker:string,sentence_id:string,transcript:string,condition:string,consent:true,normal:string,whisper:string}
let tabPairs:Pair[]=[]
export function BrowserDataset({t}:{t:T}){
 const [pairs,save]=useState<Pair[]>(tabPairs),[speaker,setSpeaker]=useState(''),[consent,agree]=useState(false)
 const [i,index]=useState(0),[a,normal]=useState<Clip>(),[b,whisper]=useState<Clip>(),[message,info]=useState('')
 useEffect(()=>{const warn=(e:BeforeUnloadEvent)=>{if(tabPairs.length){e.preventDefault();e.returnValue=''}};window.addEventListener('beforeunload',warn);return()=>window.removeEventListener('beforeunload',warn)},[])
 const s=prompts[i]
 function newSpeaker(){if(!consent)return;setSpeaker(crypto.randomUUID());agree(false);index(0);normal(undefined);whisper(undefined);info('Consenting pseudonymous speaker registered.')}
 function add(){
  if(!speaker||!a||!b||a.audio===b.audio)return
  if(pairs.some(p=>p.speaker===speaker&&p.sentence_id===s.sentence_id)){info('This pair is already saved for this speaker.');return}
  save(tabPairs=[...pairs,{speaker,sentence_id:s.sentence_id,transcript:s.transcript,condition:'quiet',consent:true,normal:a.audio,whisper:b.audio}])
  normal(undefined);whisper(undefined);index((i+1)%prompts.length);info('Pair saved in this tab. Export before leaving.')
 }
 function download(){
  const blob=new Blob([JSON.stringify({format:'swarai-pairs-v1',pairs})],{type:'application/json'})
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='SwarAI-private-paired-recordings.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),10000)
 }
 return <section><h1>Dataset studio</h1><p>Record each sentence twice, in normal speech and in a genuine unvoiced whisper. Use a quiet room and the same microphone. This data remains in the current tab until you explicitly export it; do not put it on GitHub. Keep your export private.</p>
 <div className="row wrap"><label><input type="checkbox" checked={consent} onChange={e=>agree(e.target.checked)}/> I am the speaker or have their informed consent for research training.</label><button className="btn" disabled={!consent} onClick={newSpeaker}>Register / switch consenting speaker</button></div>
 {speaker&&<><h2>Sentence {i+1} of {prompts.length}</h2><p className="text-xl" lang="hi">{s.transcript}</p><div className="columns studio"><section><h2>Normal speech</h2><Input key={'normal'+i+speaker} t={t} clip={a} change={normal}/></section><section><h2>Whispered speech</h2><Input key={'whisper'+i+speaker} t={t} clip={b} change={whisper}/></section></div><div className="row wrap"><button className="btn primary" disabled={!a||!b||a.audio===b.audio} onClick={add}>Save pair</button><button className="btn" onClick={()=>{normal(undefined);whisper(undefined);index((i+1)%prompts.length)}}>Next sentence</button></div></>}
 <p>{pairs.length} pairs / {new Set(pairs.map(p=>p.speaker)).size} speakers. For held-out testing, collect at least three consenting speakers.</p><button className="btn primary" disabled={!pairs.length} onClick={download}>Export private recording pairs (JSON)</button><p role="status">{message}</p>
 </section>
}
