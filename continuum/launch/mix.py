"""Balance the approved dry English narration takes with the 102 s Sound score."""
from pathlib import Path
import os,wave
import numpy as np
root=Path(os.environ['MIRROR_WORK'])
sr=48000
def read(name):
    with wave.open(str(root/'audio'/f'{name}.wav'),'rb') as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(2,sr,2)
        return np.frombuffer(f.readframes(f.getnframes()),'<i2').reshape(-1,2).astype('f')/32768
score=read('music')
assert len(score)==102*sr
voice=np.zeros_like(score)
for name,start,end in [('vo0',0,20),('vo1',20,38),('vo2b',38,57),('vo3',57,75.5),('vo4',75.5,102)]:
    a=read(name)
    assert len(a)==(end-start)*sr
    rms=np.sqrt(np.mean(a.reshape(-1,2*sr//20)**2,axis=1))
    a*=10**(-16.4/20)/np.percentile(rms,95)
    fade=np.linspace(0,1,720)[:,None]
    a[:720]*=fade
    a[-720:]*=fade[::-1]
    voice[int(start*sr):int(end*sr)]=a
# Keep the string crescendo exposed in the slow orbit between the two lines.
time,gain=zip(*[(0,1),(3,0),(9,-3),(21,-5),(25,-10),(49,-10),(53,-10.5),(61,-11.5),(67,-11.5),(68.6,-4),(70,-4),(71.2,-11),(88,-10),(94.5,-8),(96,-3),(100,-3),(102,-48)])
t=np.arange(len(score),dtype='f')/sr
score*=np.power(10.,np.interp(t,time,gain)/20.)[:,None]
master=voice+score
# Soft knee on brief peaks only, preserving the quiet passages.
u=np.maximum(0,np.abs(master)-.59)
master=np.sign(master)*(np.minimum(np.abs(master),.59)+.29*np.tanh(u/.29))
with wave.open(str(root/'mix.wav'),'wb') as out:
    out.setparams((2,2,sr,0,'NONE',''))
    out.writeframes(np.rint(master*32767).astype('<i2').tobytes())
