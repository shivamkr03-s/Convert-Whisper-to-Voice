# Local service contract

FastAPI exposes OpenAPI under /docs and /openapi.json. The lightweight server implements the JSON routes below. Both accept local requests. Use one server process and one trusted operator. Audio input is base64 without the data URI prefix. The browser decodes to 16 kHz mono PCM16 WAV before transfer when possible. Files are limited to 12 MB each, clips to 0.35–30 seconds and JSON requests to 33 MB. The lightweight server accepts a single local browser origin. Use GET unless the table says otherwise.

| Path under /api | Input and output |
|---|---|
| /health, /models, /system/status | Process response, model readiness or device and model map |
| POST /audio/upload, /audio/record | JSON audio field, returns audio and rate without saving |
| POST /audio/preprocess | Same input with denoising and normalization |
| POST /audio/analyze | Returns duration, waveform-derived features, spectrum, Mel matrix, energy, periodicity, F0 estimates and clipping |
| POST /audio/transcribe | Returns Hindi text after ASR installation |
| POST /audio/convert | audio, method, denoise and save. Returns job id. FastAPI uses 202. Set save only with consent. |
| /jobs/{id} | stage is Queued, Preprocessing, Synthesizing, Done or Error. Done includes output, rate, transcript and seconds. DELETE releases completed jobs. |
| /history | Consented metadata, newest first. DELETE /history/{id} removes both audio files and row. |
| /audio/{id}, /audio/{id}/download | WAV for a saved history ID. Add ?kind=input for the original. |
| POST /dataset/speaker | consent must be true. Returns a random speaker ID. DELETE /dataset/speaker/{id} withdraws that speaker's local recordings. |
| /dataset/sentence?index=0 | Prompt record at a zero-based index |
| POST /dataset/save-pair | speaker, sentence, condition, normal and whisper. Condition is quiet, indoor, outdoor or other. Returns statistics. |
| /dataset/statistics?speaker=ID | Totals, seconds and completed prompt IDs |
| /dataset/export?format=zip | All consented speakers on this installation. csv or json returns metadata only. |
| /model/training-history, /model/metrics | Results keyed by method, empty before experiments |

Use dsp, regen, baseline, conformer or proposed as the method. There is no silent fallback. Validation failures normally return 422, missing IDs return 404, disallowed origins return 403 and large requests return 413. Background failures carry an error string. Processing time excludes the queue, browser decoding and transfer. Temporary results remain in memory up to five minutes plus the cleanup interval. History stays until deleted. Only the local operator should have access to this machine.

~~~python
import base64, json, time, urllib.request
from pathlib import Path
def call(route, body=None):
    payload = json.dumps(body).encode() if body else None
    request = urllib.request.Request("http://127.0.0.1:8000/api/"+route, payload, {"Content-Type":"application/json"})
    with urllib.request.urlopen(request) as response:
        return json.load(response)
audio = base64.b64encode(Path("sample_audio/synthetic-noise.wav").read_bytes()).decode()
job = call("audio/convert", dict(audio=audio, method="dsp", save=False))
while True:
    result = call("jobs/"+job["id"])
    if result["stage"] in ("Done", "Error"):
        break
    time.sleep(.4)
if result["stage"] == "Done":
    with open("test-output.wav","xb") as f:
        f.write(base64.b64decode(result["output"]))
else:
    print(result["error"])
~~~
