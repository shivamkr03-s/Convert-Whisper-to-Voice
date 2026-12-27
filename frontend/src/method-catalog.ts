export const residualKeys=['baseline_residual_exp','conformer_residual_exp','proposed_residual_exp'] as const
export type ResidualKey=typeof residualKeys[number]
export const realKeys=['baseline','conformer','proposed'] as const
export const legacyKeys=['baseline_exp','conformer_exp','proposed_exp'] as const
export const gpuLabel:Record<ResidualKey,string>={baseline_residual_exp:'CNN + BiLSTM',conformer_residual_exp:'Conformer',proposed_residual_exp:'WavLM + ECAPA + Conformer'}
export const localWorkspace='http://127.0.0.1:8000/'
export function isResidual(value:string):value is ResidualKey{return residualKeys.includes(value as ResidualKey)}
export function localMethodUrl(value?:string){return localWorkspace+(value&&isResidual(value)?'?method='+encodeURIComponent(value):'')}
export function selectInitialMethod(query:string,models:Record<string,boolean>){
 const requested=new URLSearchParams(query).get('method')
 if(requested&&isResidual(requested)&&models[requested])return requested
 return models.conformer_residual_exp?'conformer_residual_exp':models.regen?'regen':'dsp'
}
export function localMethodGroups(models:Record<string,boolean>={}){
 return {standard:['dsp','regen'].filter(k=>models[k]),residual:residualKeys.filter(k=>models[k]),legacy:legacyKeys.filter(k=>models[k]),real:realKeys.filter(k=>models[k])}
}
