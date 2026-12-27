import assert from 'node:assert/strict'
import {residualKeys,localMethodUrl,selectInitialMethod,localMethodGroups} from '../frontend/src/method-catalog.ts'
const models={dsp:true,regen:true,baseline:false,conformer:false,proposed:false,baseline_exp:true,conformer_exp:true,proposed_exp:true,baseline_residual_exp:true,conformer_residual_exp:true,proposed_residual_exp:true}
assert.equal(localMethodGroups(models).residual.length,3)
assert.equal(localMethodGroups(models).real.length,0)
for(const k of residualKeys){assert.equal(selectInitialMethod('?method='+k,models),k);assert.equal(localMethodUrl(k),'http://127.0.0.1:8000/?method='+k)}
assert.equal(selectInitialMethod('?method=bad',models),'conformer_residual_exp')
assert.equal(selectInitialMethod('?method=baseline_residual_exp',{dsp:true,regen:true}), 'regen')
assert.equal(localMethodUrl('https://evil.example'),'http://127.0.0.1:8000/')
console.log('Verified hosted GPU links, safe initial method selection and real-model gates')
