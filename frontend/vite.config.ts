import { defineConfig } from 'vite'
import tailwindcss from '@tailwindcss/vite'
import {hostedShell} from './hosted-shell.ts'
export default defineConfig(({mode})=>({
  plugins:[tailwindcss(),...(mode==='hosted'?[hostedShell()]:[])],worker:{format:"es"},
  resolve:{alias:{'@plots':new URL(['lite','hosted','research-local'].includes(mode)?'./src/Lite.tsx':'./src/Plots.tsx',import.meta.url).pathname.replace(/^\/(\w:)/,'$1').replace(/%20/g,' ')}},
  server:{headers:{'Cross-Origin-Opener-Policy':'same-origin','Cross-Origin-Embedder-Policy':'require-corp'},host:'127.0.0.1',port:5173,strictPort:true,proxy:{'/api':'http://127.0.0.1:8000'}},
  build:{outDir:mode==='hosted'?'../web':mode==='lite'?'preview':'dist'}
}))
