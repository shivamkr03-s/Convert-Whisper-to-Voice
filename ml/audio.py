"""Shared waveform validation, visualisation and a non-neural comparison."""
import io
import shutil
import subprocess
import wave
import numpy as np

SR, WIN, HOP, FFT, BINS = 16000, 400, 160, 1024, 80
MAX_SEC = 30


def wav(x, rate=SR):
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid samples")
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as f:
        f.setparams((1, 2, rate, 0, 'NONE', ''))
        f.writeframes((np.clip(x, -1, 1)*32767).astype('<i2').tobytes())
    return buf.getvalue()


def decode(data):
    if not 44 <= len(data) <= 12_000_000:
        raise ValueError("Empty or oversized file (12 MB max)")
    try:
        with wave.open(io.BytesIO(data)) as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (SR, 1, 2):
                raise wave.Error()
            raw = f.readframes(SR*(MAX_SEC+1))
            if len(raw) != f.getnframes()*2:
                raise ValueError("Truncated or over 30 seconds")
    except (EOFError, wave.Error):
        if shutil.which("ffmpeg"):
            args = "ffmpeg -v error -protocol_whitelist pipe -i pipe:0 -vn -ac 1 -ar 16000 -t 31 -f s16le pipe:1"
            try:
                raw = subprocess.run(args.split(), input=data, capture_output=True,
                                     check=True, timeout=15).stdout
            except subprocess.SubprocessError as e:
                raise ValueError("Corrupt or unsupported audio") from e
        else:
            # PyAV comes with faster-whisper. Decode only a bounded, in-memory
            # audio stream; never follow external files/URLs from media containers.
            try:
                import av
                with av.open(io.BytesIO(data), mode="r", options={"protocol_whitelist":"pipe"}) as container:
                    names=set(container.format.name.split(","))
                    if not names.intersection({"mp3","wav","ogg","flac","mov","mp4","m4a","matroska","webm","aac"}):
                        raise ValueError("Unsupported audio container")
                    resampler=av.AudioResampler(format="s16", layout="mono", rate=SR)
                    chunks=[];count=0
                    for frame in container.decode(audio=0):
                        for pcm in resampler.resample(frame):
                            a=pcm.to_ndarray().reshape(-1).astype("<i2",copy=False)
                            count+=len(a)
                            if count>SR*MAX_SEC+1024:raise ValueError("Use a clip up to 30 seconds")
                            chunks.append(a.tobytes())
                    for pcm in resampler.resample(None):
                        a=pcm.to_ndarray().reshape(-1).astype("<i2",copy=False)
                        count+=len(a)
                        if count>SR*MAX_SEC+1024:raise ValueError("Use a clip up to 30 seconds")
                        chunks.append(a.tobytes())
                    raw=b"".join(chunks)
            except (ImportError, OSError, ValueError, IndexError) as e:
                raise ValueError("Corrupt, unsupported or oversized audio") from e
    x = np.frombuffer(raw, '<i2').astype(np.float32)/32768
    if not SR*.35 <= len(x) <= SR*MAX_SEC:
        raise ValueError("Use a clip between 0.35 and 30 seconds")
    if np.std(x) < .00025:
        raise ValueError("No audible signal. Move closer to the microphone.")
    return x


def frames(x):
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, WIN//2), WIN)[::HOP]


def ola(y, size):
    w = np.hanning(WIN)
    out = np.zeros(size+WIN)
    weight = np.zeros_like(out)
    for i, frame in enumerate(y):
        sl = slice(i*HOP, i*HOP+WIN)
        out[sl] += frame[:WIN]*w
        weight[sl] += w*w
    return (out/np.maximum(weight, 1e-6))[WIN//2:WIN//2+size].astype('f')


def clean(x, denoise=True, trim=True):
    x = x-x.mean()
    rms = np.mean(frames(x)**2, axis=1)**.5
    active = np.flatnonzero(rms > max(.00008, rms.max()*.012))
    if not active.size:
        raise ValueError("No active frames")
    if trim: x = x[max(0,active[0]*HOP-2240):active[-1]*HOP+2240]
    if denoise:
        z = np.fft.rfft(frames(x)*np.hanning(WIN))
        noise = np.percentile(abs(z), 10, axis=0)
        z *= np.maximum(.55, 1-.65*noise/(abs(z)+1e-7))
        x = ola(np.fft.irfft(z), len(x))
    return (.86*x/max(1e-7, abs(x).max())).astype('f')


def harmonic(x):
    """Shape a continuous pulse train with a cepstral envelope. No learned parameters."""
    z = np.fft.rfft(frames(x)*np.hanning(WIN))
    mag = abs(z)+1e-6
    cep = np.fft.irfft(np.log(mag))
    cep[:, 19:-18] = 0
    env = np.exp(np.fft.rfft(cep).real)
    energy = np.sqrt(np.mean(mag**2, 1))
    smooth = np.convolve(energy, np.hanning(25)/12, 'same')
    level = np.clip(smooth/(np.percentile(smooth,90)+1e-6),0,1)
    pitch = 115+43*level
    hz = np.interp(np.arange(len(x)), np.arange(len(pitch))*HOP, pitch)
    pulse = np.diff(np.floor(np.cumsum(hz/SR)), prepend=0)
    voiced = np.fft.rfft(frames(pulse)*np.hanning(WIN))*env
    voiced *= (energy/(np.mean(abs(voiced)**2,1)**.5+1e-7))[:,None]
    # Keep high-frequency frication and breath noise in low-energy regions.
    low = mag[:,2:50].sum(1)/mag.sum(1)
    mix = (.82*np.clip((low-.16)*2.8,0,1)*np.clip(level*4,0,1))[:,None]
    y = ola(np.fft.irfft(mix*voiced+(1-mix)*z), len(x))
    if np.max(mix) < .02:
        raise ValueError("No candidate voiced regions. Try a phrase with longer vowels.")
    return y*.90/max(abs(y).max(),1e-7)


def analyze(x):
    f = frames(x)
    f = f[np.linspace(0,len(f)-1,min(220,len(f))).astype(int)]
    mag = abs(np.fft.rfft(f*np.hanning(WIN), FFT))+1e-9
    hz = np.fft.rfftfreq(FFT,1/SR)
    points = 700*(np.geomspace(1,1+8000/700,BINS+2)-1)
    a,b,c = (v[:,None] for v in (points[:-2],points[1:-1],points[2:]))
    bank = np.maximum(0,np.minimum((hz-a)/(b-a),(c-hz)/(c-b)))
    mel = 10*np.log10(mag**2 @ bank.T+1e-12)
    mfcc = mel @ np.cos(np.pi*(np.arange(BINS)[:,None]+.5)*np.arange(13)/BINS)
    centroid = mag @ hz / mag.sum(1)
    bw = np.sqrt((mag*(hz-centroid[:,None])**2).sum(1)/mag.sum(1))
    rms = np.mean(f*f,1)**.5
    corr = np.fft.irfft(abs(np.fft.rfft(f,FFT))**2)
    lag = corr[:,40:230].argmax(1)+40
    strength = corr[np.arange(len(f)),lag]/(corr[:,0]+1e-8)
    valid = (strength>.42)&(rms>.015*rms.max())
    return dict(seconds=round(len(x)/SR,3), rate=SR, clipped=round(float(np.mean(abs(x)>.995)),5),
                rms=rms.astype(float).round(5).tolist(), f0=np.where(valid,SR/lag,0).round(1).tolist(),
                periodicity=strength.round(3).tolist(), voiced=round(float(valid.mean()),3),
                centroid=round(float(centroid.mean())), bandwidth=round(float(bw.mean())),
                zcr=round(float(np.mean(np.diff(np.signbit(f),axis=1))),3),
                mfcc=mfcc.mean(0).round(2).tolist(), spectrum=(20*np.log10(mag.mean(0))).round(1).tolist(),
                mel=np.clip((mel-mel.max()+80)*255/80,0,255).astype(int).tolist())


def preserve_duration(x,rate,original_seconds):
    """Stretch only shorter outputs, preserving pitch and never removing words.
    This user-facing timing operation is deliberately excluded from research metrics.
    """
    y=np.asarray(x,dtype=np.float32)
    if not len(y) or not np.isfinite(y).all():raise ValueError("Invalid generated audio")
    target=max(len(y),int(np.ceil(original_seconds*rate)))
    if target==len(y):return y
    import librosa
    result=librosa.effects.time_stretch(y,rate=len(y)/target)
    if len(result)<target:result=np.pad(result,(0,target-len(result)))
    return result.astype(np.float32)


def match_duration(x,rate,original_seconds):
    """Bidirectional interactive pitch-preserving duration lock (no crop of source)."""
    y=np.asarray(x,dtype=np.float32)
    if not len(y) or not np.isfinite(y).all():raise ValueError("Invalid generated audio")
    if original_seconds<=0:return y
    target=max(1,int(round(original_seconds*rate)))
    if len(y)==target:return y
    import librosa
    result=librosa.effects.time_stretch(y,rate=len(y)/target)
    # Librosa rounds the synthesized target; only correct the rounding sample.
    if abs(len(result)-target)>1:raise ValueError("Duration adjustment produced unexpected length")
    return librosa.util.fix_length(result,size=target).astype(np.float32)
