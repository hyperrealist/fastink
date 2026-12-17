"""FastInk Glass — render a FastInk v1 routing capture as ink on backlit glass."""
import argparse, csv, hashlib, json, struct
from cmath import rect
from math import pi, tau, isfinite
from pathlib import Path


import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from PIL import Image


def read(path, token=0):
    if token < 0:
        raise ValueError("negative token index")
    with Path(path).open(encoding="utf-8-sig") as f:
        if str(path).lower().endswith(".json"):
            layers = json.load(f)["tokens"][token]["layers"]
            data = [list(zip(l["experts"], l["weights"], strict=True)) for l in layers]
        else:
            rows = sorted((int(r["layer_index"]), int(r["rank"]), int(r["expert_id"]),
                           float(r["routing_weight"])) for r in csv.DictReader(f)
                          if int(r["token_index"]) == token)
            if [(l, r) for l,r,_,_ in rows] != [(i//8,i%8+1) for i in range(320)]:
                raise ValueError("expected ranks 1–8 for each of 40 layers")
            data = [ [(e,w) for _,_,e,w in rows[i:i+8]] for i in range(0,320,8)]
    if len(data) != 40:
        raise ValueError("expected 40 layers")
    for layer in data:
        if (len(layer)!=8 or len(set(e for e,w in layer))!=8 or
            any(not isinstance(e,int) or not 0<=e<256 or not isfinite(w) or w<0 for e,w in layer)
            or abs(sum(w for e,w in layer)-1)>.02):
            raise ValueError("invalid expert IDs or weights")
    return data


# Work in a 1200-unit square. The seam sits at noon.
def profile(data):
    s = np.arange(8192) / 8192
    a = tau*s
    load = np.zeros_like(s)
    fine = load.copy()
    currents = []
    for i, layer in enumerate(data):
        for e,w in layer:
            t = (i+(e+.5)/256)/40
            d = (s-t+.5)%1-.5
            load += w*w*np.exp(-.5*(d/.017)**2)
            fine += w*np.exp(-.5*(d/.0035)**2)
            currents.append((t,w,e))
    load /= load.mean()
    # Pressure and the slow hand movement give each impression its silhouette.
    r = 413+9*np.cos(3*a+.45)+6*np.sin(5*a)+4*np.sin(8*a+.2)+9*(load-1)+4*(fine-.4)
    width = (5+15*np.sin(pi*s)**2+18*np.exp(-((s-.225)/.085)**2)
             +7*np.exp(-((s-.65)/.054)**2))*load**1.45*(.87+.33*fine)
    width *= 1+.30*np.exp(-((s-.24)/.09)**2)+.18*np.exp(-((s-.48)/.18)**2)
    width *= 1-.55*np.exp(-((s-.849)/.102)**4)
    return r,np.clip(width,2.5,54),currents

def bend(x,y,cx,cy,r,angle,scale):
    # Inverse rotation with a Gaussian falloff. Only visit the local footprint.
    u,v = (cx+600)*scale,(cy+600)*scale
    pad = (3*r+38)*scale
    box = np.s_[max(0,int(v-pad)):int(v+pad+1),max(0,int(u-pad)):int(u+pad+1)]
    dx,dy=x[box]-cx,y[box]-cy
    theta=angle*np.exp(-(dx*dx+dy*dy)/(r*r))
    c,b=np.cos(theta),np.sin(theta)
    x[box]=cx+c*dx-b*dy
    y[box]=cy+c*dy+b*dx

def render(data,size=1500,variant=0):
    r,w,flows=profile(data)
    key=hashlib.sha256(struct.pack('>I',variant)+b''.join(struct.pack('>Hd',e,v)
        for layer in data for e,v in layer)).digest()
    rng=np.random.default_rng(int.from_bytes(key[:8],'big'))
    if not 64 <= size <= 4096:
        raise ValueError("choose a size between 64 and 4096")
    n=max(960,size)
    scale=n/1200
    y,x=np.indices((n,n),dtype='f')
    x=(x+.5)/scale-600
    y=(y+.5)/scale-600
    def noise(k):
        grid=rng.normal(size=(k,k)).astype('f')
        return zoom(grid,n/k,order=3,mode='reflect')
    def lookup(arr,t):
        return np.interp(t*len(arr), np.arange(len(arr)+1),np.r_[arr,arr[0]]).astype('f')
    def polar(x,y):
        t=(np.arctan2(-x,-y)/tau)%1
        return t,np.hypot(x,y)-lookup(r,t),lookup(w,t)
    def taper(t):
        return np.clip(np.minimum(t-.013,.987-t)*25,0,1)**.82
    def deposit(x,y):
        t,d,h=polar(x,y)
        tip=taper(t)
        h=h*tip+.025
        m=d/h
        core=3.4*np.exp(-2.8*m*m)
        # Two split nibs become visible where the arc meets the seam.
        f=np.clip(1-t*11,0,1)
        for j in [-1,1]:
            delta=d-j*(1+13*f+3*np.sin(t*46+j))*np.clip(1-t*6,0,1)
            core+=2.6*np.clip(1-t*6,0,1)*np.exp(-(delta/(h*.30+.05))**2)
        striations=(.5+.5*np.sin(13*m+5*np.cos(t*74)+1.4*np.cos(4*m+t*167)))**5
        core*=.72+.72*striations
        return core*(tip>0),m,t,tip
    t0,d0,w0=polar(x,y)
    wet=taper(t0)
    # Sharp contact with the glass.
    x+=1.05*noise(51)+.31*noise(210)
    y+=1.05*noise(51)+.31*noise(210)
    base,_,_,_=deposit(x,y)
    # Finer eddies enter before the larger rolls in the inverse map.
    envelope=(.01+.99*wet)*np.clip(w0/15,.36,1)
    for k,amp in [(410,.43),(185,.94),(85,2.3),(39,5.1)]:
        x+=amp*noise(k)*envelope
        y+=amp*noise(k)*envelope
    mid=deposit(x,y)[0]
    for t,v,e in sorted(flows,key=lambda a:a[1]):
        i=int(t*len(r))
        if t<.035 or t>.967:
            continue
        side=1 if e%2 else -1
        radius=min(48,(3+93*v)*(w[i]/20)**.67)
        off=side*(w[i]*.82+radius*rng.uniform(.28,1.52))
        z=rect(r[i]+off,-pi/2-tau*t)
        bend(x,y,z.real,z.imag,radius,rng.choice([-1,1])*rng.uniform(1.5,4.5),scale)
    drift=deposit(x,y)[0]
    for t,side,rad,spin in [(.182,1,35,5.7),(.268,1,24,-3.8),(.35,1,24,4.2),
                            (.486,-1,28,-5.5),(.59,1,20,4.4),(.702,-1,27,4.6)]:
        i=int(t*len(r))
        z=rect(r[i]+side*(w[i]*.54+rad*.64),-pi/2-tau*t)
        bend(x,y,z.real,z.imag,rad,spin,scale)
    near=deposit(x,y)[0]
    for k,amp in [(17,11),(35,6)]:
        x+=amp*noise(k)*envelope
        y+=amp*noise(k)*envelope
    plume,m,t,tip=deposit(x,y)
    veil=np.exp(-.24*m*m)*tip*(.12+.88*np.sin(m*7+t*190)**4)
    dist=gaussian_filter(plume*.067+veil*.10+near*.042,1.8*scale)
    fog=gaussian_filter(plume*.07+veil*.19,7*scale)
    alpha=1-np.exp(-base*.85-mid*.48-drift*.16-near*.24-plume*.076-veil*.084-dist*.94-fog*.93)
    # Fade stray low-density wisps before the edge of the pane.
    edge = np.minimum(np.arange(n),np.arange(n)[::-1])/scale
    f = np.clip((edge-20)/55,0,1).astype("f")
    f = f*f*(3-2*f)
    alpha *= f[:,None]*f[None,:]
    return Image.fromarray(np.rint(255*alpha).astype("uint8")).resize((size,size),Image.Resampling.LANCZOS)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fingerprint')
    p.add_argument('--token',type=int,default=0)
    p.add_argument('--size',type=int,default=1200)
    p.add_argument('--variant',type=int,default=0)
    p.add_argument('--paper',choices=['white','transparent','dark'],default='white')
    p.add_argument('-o','--output',required=True)
    args=p.parse_args()
    alpha=render(read(args.fingerprint,args.token),args.size,args.variant)
    if args.paper=='transparent':
        out=Image.new('LA',alpha.size)
        out.putalpha(alpha)
    elif args.paper=='dark':
        out=alpha
    else:
        out=alpha.point(lambda v:255-v)
    out.save(args.output, format="PNG")
