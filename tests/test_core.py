import csv
import io
import json
import tempfile
import time
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from ml.audio import SR, analyze, clean, decode, harmonic, wav, preserve_duration
from backend import service as api, store


def fixture(seed=5):
    # Synthetic speech-shaped noise with three time-varying resonances. No speech.
    rng=np.random.default_rng(seed)
    t=np.arange(SR*2)/SR
    output=np.zeros(len(t))
    for f in [520,1500,2600]:
        carrier=np.sin(2*np.pi*f*t+np.cumsum(rng.normal(0,.19,len(t))))
        output+=carrier*np.exp(-((t-.5-f/3000)**2)*6)
    return wav(.12*(output+rng.normal(0,.15,len(t)))*np.sin(np.pi*t/2)**2)


class TestCore(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.old=store.HOME
        store.HOME=Path(self.tmp.name)
        store.init()
        self.pair={'normal':fixture(),'whisper':fixture(2)}

    def tearDown(self):
        store.HOME=self.old
        self.tmp.cleanup()

    def test_prompts(self):
        self.assertEqual(len(set(r['transcript'] for r in store.PROMPTS.values())),500)
        self.assertEqual(list(store.PROMPTS),[f'HI{i:04}' for i in range(1,501)])

    def test_bad_audio(self):
        for b in (b'',b'broken'*12,wav(np.zeros(SR)),wav(np.ones(SR*31)),fixture()[:-18],bytes(12000001)):
            with self.assertRaises(ValueError):
                decode(b)

    def test_signal(self):
        x=clean(decode(fixture()))
        y=harmonic(x)
        self.assertEqual(len(y),len(x))
        self.assertGreater(np.std(x-y),.01)
        self.assertTrue(np.isfinite(y).all())
        info=analyze(y)
        self.assertEqual(len(info['mel'][0]),80)
        json.dumps(info,allow_nan=False)
        f0=analyze(np.sin(2*np.pi*160*np.arange(SR)/SR))['f0']
        self.assertAlmostEqual(np.median(f0),160,delta=3)

    def test_preserve_duration(self):
        tone=(.2*np.sin(2*np.pi*180*np.arange(2*SR)/SR)).astype(np.float32)
        stretched=preserve_duration(tone,SR,4)
        self.assertGreaterEqual(len(stretched),4*SR)
        crossings=np.count_nonzero((stretched[:-1]<0)&(stretched[1:]>=0))
        self.assertAlmostEqual(crossings/4,180,delta=12)
        self.assertEqual(len(preserve_duration(tone,SR,1)),len(tone))

    def test_bidirectional_duration_match(self):
        from ml.audio import match_duration
        sec=21.82
        t=np.arange(round(SR*sec))/SR
        signal=(.2*np.sin(2*np.pi*np.where(t>sec-.8,310,180)*t)).astype(np.float32)
        matched=match_duration(signal,SR,8.69)
        self.assertEqual(len(matched),round(8.69*SR))
        self.assertTrue(np.isfinite(matched).all())
        body=matched[SR:2*SR]
        crossings=np.count_nonzero((body[:-1]<0)&(body[1:]>=0))
        self.assertAlmostEqual(crossings,180,delta=20)
        tail=matched[-round(.13*SR):]
        crossings=np.count_nonzero((tail[:-1]<0)&(tail[1:]>=0))/.13
        self.assertAlmostEqual(crossings,310,delta=45)
        self.assertEqual(len(match_duration(signal[:SR*4],SR,8.69)),round(8.69*SR))

    def test_collection(self):
        with self.assertRaises(ValueError):
            store.register(False)
        s=store.register(True)['speaker']
        with self.assertRaises(ValueError):
            store.save_pair(s,'HI0001','quiet',dict.fromkeys(self.pair,fixture()))
        self.assertEqual(store.stats()['pairs'],0)
        store.save_pair(s,'HI0001','quiet',self.pair)
        with self.assertRaises(ValueError):
            store.save_pair(s,'HI0002','quiet',self.pair)
        with zipfile.ZipFile(io.BytesIO(store.export('zip'))) as z:
            self.assertIsNone(z.testzip())
            row=next(csv.DictReader(io.StringIO(z.read('metadata.csv').decode('utf-8-sig'))))
            self.assertEqual(row['split'],'train')
            self.assertIn(row['normal'],z.namelist())
            self.assertEqual(row['transcript'],store.PROMPTS['HI0001']['transcript'])
        self.assertEqual(len(json.loads(store.export('json'))),1)
        import base64, uuid
        training=json.loads(store.export('training-json'))
        self.assertEqual(training['format'],'swarai-pairs-v1')
        item=training['pairs'][0]
        self.assertTrue(item['consent'])
        self.assertEqual(item['sentence_id'],'HI0001')
        self.assertEqual(item['speaker'],str(uuid.uuid5(uuid.NAMESPACE_URL,'swarai-local:'+s)))
        for kind in ('normal','whisper'):
            decode(base64.b64decode(item[kind],validate=True))
        self.assertEqual(store.remove(s,True)['deleted'],2)
        self.assertEqual(store.stats()['pairs'],0)
        self.assertFalse(list(store.HOME.rglob('*.wav')))

    def test_clipping(self):
        self.pair['normal']=wav(np.tile([1.,-1.],SR))
        with self.assertRaisesRegex(ValueError,'Clipping'):
            store.save_pair(store.register(True)['speaker'],'HI0001','quiet',self.pair)

    def test_disjoint(self):
        self.assertEqual(list(store.splits(list(range(10))*3).values()).count('train'),8)
        self.assertEqual(len(set(store.splits('abc').values())),3)

    def test_concurrent(self):
        s=store.register(True)['speaker']
        def save(_):
            try:
                store.save_pair(s,'HI0001','indoor',self.pair)
                return 1
            except ValueError:
                return 0
        with ThreadPoolExecutor(3) as pool:
            self.assertEqual(sum(pool.map(save,range(3))),1)

    def test_jobs(self):
        d={'audio':api.b64(fixture()),'method':'invalid'}
        with self.assertRaises(ValueError):
            api.dispatch('POST','audio/convert',{},d)
        for persist in (False,True):
            key=api.dispatch('POST','audio/convert',{},dict(d,method='dsp',save=persist))['id']
            for i in range(100):
                result=api.dispatch('GET','jobs/'+key,{},None)
                if 'expires' in result:
                    break
                time.sleep(.03)
            self.assertEqual(result['stage'],'Done')
            decode(api.unpack(result['output']))
            api.dispatch('DELETE','jobs/'+key,{},None)
            self.assertEqual(len(api.dispatch('GET','history',{},None)),int(persist))
            if persist:
                self.assertEqual(api.dispatch('GET','audio/'+key,{},None)[0],api.unpack(result['output']))
                store.remove(key)
                self.assertFalse(list(store.HOME.rglob('*.wav')))
