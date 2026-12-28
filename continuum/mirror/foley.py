"""Deterministic stereo Foley for Mirror Fold. The existing score stays a separate input."""
from pathlib import Path
import os,wave
import numpy as np
sr=48000
rng=np.random.default_rng(1977)
track=np.zeros((90*sr,2),dtype=np.float32)
def put(when,x,pan=0):
    i=int(sr*when)
    if i<0:x=x[-i:];i=0
    x=x[:len(track)-i]
    p=np.asarray(pan)
    if p.ndim:
        p=p[-len(x):]
    track[i:i+len(x),0]+=x*np.sqrt(.5-.5*p)
    track[i:i+len(x),1]+=x*np.sqrt(.5+.5*p)
def time(sec):return np.arange(int(sr*sec))/sr
def air(t,f):
    n=np.interp(t*f,np.arange(int(t[-1]*f)+2),rng.standard_normal(int(t[-1]*f)+2))
    return n
def sweep(end,dur,amp,side):
    t=time(dur);u=t/dur
    envelope=np.sin(np.pi*u**1.55)**3
    core=air(t,155)*.6+air(t,660)*.24+air(t,3600)*.075
    put(end-dur*.73,core*envelope*amp,np.tanh((u-.61)*6)*side)
def impact(at,amp):
    t=time(1.35)
    pulse=np.sin(2*np.pi*(39*t+1.9*(1-np.exp(-29*t))))
    put(at,amp*(pulse+.38*air(t,118)+.09*air(t,900))*np.exp(-t*4.5)*(1-np.exp(-90*t)))
def snap(at,pan,level=1):
    for dt,p in [(0,1),(.024,.51),(.068,.21)]:
        t=time(.113)
        snap=(air(t,9100)*.52+air(t,2300)*.46+air(t,416)*.54)
        put(at+dt,snap*np.exp(-t*115)*p*.136*level,pan)
    sweep(at-.07,.265,.067*level,pan)
# Timing follows the camera cuts, scanner, two rotations and six delayed faces.
for i,t in enumerate([2.6,5.9,9.7,13,20.5,22.5,24.5,26,30.6,34,39.9,45,48.4,50.3,53,58.9,61.4,64.8,68.5,70.5,75,77.9,84,86.9]):
    sweep(t,1.65 if t<53 else 2.42,.12 if t<53 else .18,(-1)**i)
for t in [3.4,13,19.4,31.12,45,50.6,59,65,71.1,75,77.85,83.25,86.9]:
    impact(t,.19 if t in (59,71.1,83.25) else .105)
for start,length in [(13.4,6),(72,2.94),(78,5.25)]:
    for i in range(10):snap(start+(i+1)*length/10,(-1)**i*.5,1.1)
for start,gap,num in [(7.8,.08,4),(10.7,.16,9),(40.6,.12,6),(69.3,.32,6),(84.45,.24,3)]:
    for j in range(num):snap(start+j*gap,(-.54+1.08*j/num),.62)
for i in range(190):
    t=time(.048)
    at=rng.uniform(45,48.6)
    put(at,air(t,13500)*np.exp(-t*108)*.044,rng.uniform(-1,1))
for start,sec in [(0,6),(51,14),(65,6.35)]:
    t=time(sec);u=t/sec
    for side in [-1,1]:
        put(start,(air(t,110)*.040+air(t,645)*.013)*np.sin(np.pi*u)**.65,side)
for lag in [.077,.181,.341]:
    n=int(lag*sr);track[n:]+=track[:-n,::-1]*.095
track*=np.minimum(1,np.arange(len(track))/3600)[:,None]
print('Foley peak',abs(track).max())
target=Path(os.getenv('MIRROR_WORK','/tmp/cubepass/worlds'))/'foley.wav'
with wave.open(str(target),'wb') as out:
    out.setnchannels(2);out.setsampwidth(2);out.setframerate(sr)
    out.writeframes((track.clip(-1,1)*32767).astype('<i2').tobytes())
