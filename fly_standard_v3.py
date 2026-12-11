"""FlyOSU Standard v3: local RL trainer + neural dashboard + experimental Windows bridge.
Run inside the cloned flyosu repository. No online score submission.
"""
import argparse, json, math, os, threading, time, webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'standard_v3'
DATA.mkdir(parents=True, exist_ok=True)
CACHE = DATA / 'neural_cache.npz'
POLICY = DATA / 'experience.npz'
GRID = 11
GAINS = np.array([0., .35, .7, 1., 1.35], dtype=float)
# Q state: distance bin, decoded direction quality bin, time-to-hit bin; action: gain and tap.
SHAPE = (5, 3, 6, 10)
STATE = {'mode':'startup','status':'Preparing model','rates':[], 'history':[]}
LOCK = threading.Lock()

def publish(**kw):
    with LOCK: STATE.update(kw)

def atomic_npz(path, **kwargs):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f, **kwargs)
    os.replace(tmp, path)

HTML = r'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>FLY / NEURAL LAB</title><style>
*{box-sizing:border-box}body{margin:0;background:#0c0c14;color:#eee9fa;font:14px system-ui}main{max-width:1250px;margin:auto;padding:24px}header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:20px}h1{font-size:25px;margin:0;letter-spacing:.05em}small,.muted{color:#a7a1b7}.badge{border:1px solid #49405d;padding:9px 14px;border-radius:30px;color:#d7baff}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.panel,.stat{background:#171522;border:1px solid #2e2941;border-radius:17px;padding:16px}.stat b{display:block;font-size:25px;margin-top:7px}.layout{display:grid;grid-template-columns:1.05fr 1fr;gap:12px;margin-top:12px}.panel h2{font-size:15px;margin:0 0 10px}.panel canvas{width:100%;display:block;border-radius:10px;background:#100e19}.wide{margin-top:12px}.legend{display:flex;justify-content:space-between;margin:10px 0}.bars{display:grid;gap:7px}.bar{display:grid;grid-template-columns:125px 1fr 50px;align-items:center;gap:7px;font-size:12px}.track{background:#29253a;height:7px;border-radius:6px;overflow:hidden}.fill{height:100%;background:#a985fa}footer{padding:15px 0;color:#9e96b3;line-height:1.6}@media(max-width:720px){.cards{grid-template-columns:1fr 1fr}.layout{grid-template-columns:1fr}main{padding:12px}}
</style><main><header><div><h1>FLY / NEURAL LAB</h1><small>osu!standard · локальная лаборатория</small></div><div class="badge" id="status">Подключение…</div></header><div class="cards"><div class="stat">Эпизоды<b id="ep">—</b></div><div class="stat">Точность тренировки<b id="acc">—</b></div><div class="stat">Награда<b id="reward">—</b></div><div class="stat">Нейроны модели<b id="count">—</b></div></div><div class="layout"><section class="panel"><h2>Игровое поле / телеметрия</h2><canvas id="field" width="640" height="400"></canvas><div class="legend"><small id="game">Ожидание</small><small id="timing">—</small></div></section><section class="panel"><h2>Активность нейронов</h2><canvas id="brain" width="640" height="400"></canvas><div class="legend"><small id="source">Ожидание данных</small><small>0 → 1 · нормированная частота</small></div><div id="groups" class="bars"></div></section></div><section class="panel wide"><h2>История обучения · точность по эпизодам</h2><canvas id="chart" width="1000" height="200"></canvas></section><footer>Точки — выборка нейронов, расположенная по классам, а не анатомическая карта мозга. При ускорении показываются интерполированные результаты реальной предварительной симуляции. В live-режиме оценки попаданий недоступны: счёт относится к локальному тренажёру.</footer></main><script>
const $=id=>document.getElementById(id);let data={};function txt(id,v){$(id).textContent=v}function context(id){let c=$(id);return [c.getContext('2d'),c.width,c.height]}function draw(){let [g,w,h]=context('field');g.clearRect(0,0,w,h);g.strokeStyle='#252034';for(let x=0;x<w;x+=40){g.beginPath();g.moveTo(x,0);g.lineTo(x,h);g.stroke()}for(let y=0;y<h;y+=40){g.beginPath();g.moveTo(0,y);g.lineTo(w,y);g.stroke()}let p=data.target,c=data.cursor;if(p){let x=p[0]*w,y=p[1]*h,r=(data.radius||.035)*w;g.strokeStyle='#c4a5ff';g.lineWidth=3;g.beginPath();g.arc(x,y,r,0,7);g.stroke();g.fillStyle='#7647b746';g.fill();if(data.ring){g.strokeStyle='#9c78ff';g.lineWidth=1.5;g.beginPath();g.arc(x,y,r*data.ring,0,7);g.stroke()}}if(c){g.fillStyle=data.click?'#6ef0b8':'#fff';g.beginPath();g.arc(c[0]*w,c[1]*h,5,0,7);g.fill()}let [b,bw,bh]=context('brain');b.clearRect(0,0,bw,bh);let vals=data.rates||[],cols=24,rows=Math.ceil(vals.length/cols)||1;vals.forEach((v,i)=>{let x=18+(i%cols)*(bw-36)/(cols-1),y=18+Math.floor(i/cols)*(bh-36)/Math.max(1,rows-1);let a=Math.max(0,Math.min(1,v));b.fillStyle=`hsl(${270-110*a} 85% ${18+65*a}%)`;b.beginPath();b.arc(x,y,3+4*a,0,7);b.fill()});let [q,qw,qh]=context('chart');q.clearRect(0,0,qw,qh);for(let i=0;i<=4;i++){let y=15+i*(qh-30)/4;q.strokeStyle='#342d46';q.beginPath();q.moveTo(35,y);q.lineTo(qw-10,y);q.stroke();q.fillStyle='#9b93b0';q.fillText((100-i*25)+'%',3,y+4)}let hist=data.history||[];q.strokeStyle='#b78cff';q.lineWidth=2;q.beginPath();hist.forEach((v,i)=>{let x=35+i*(qw-45)/Math.max(1,hist.length-1),y=15+(1-v)*(qh-30);i?q.lineTo(x,y):q.moveTo(x,y)});q.stroke()}
async function refresh(){try{let r=await fetch('/state',{cache:'no-store'});data=await r.json();txt('status',data.status||'—');txt('ep',data.episodes??'—');txt('acc',data.accuracy==null?'—':(data.accuracy*100).toFixed(1)+'%');txt('reward',data.reward==null?'—':data.reward.toFixed(1));txt('count',data.neurons?.toLocaleString('ru')??'—');txt('game',`${data.mode||''} · ${data.hits??0} попад. / ${data.misses??0} пром.`);txt('timing',data.timing==null?'—':Math.round(data.timing*1000)+' мс');txt('source',data.source||'Ожидание данных');let el=$('groups');el.replaceChildren();for(let [k,v] of Object.entries(data.groups||{})){let row=document.createElement('div');row.className='bar';let name=document.createElement('span');name.textContent=k;let track=document.createElement('div');track.className='track';let fill=document.createElement('div');fill.className='fill';fill.style.width=Math.min(100,Math.max(0,v*100))+'%';track.append(fill);let val=document.createElement('span');val.textContent=v.toFixed(3);row.append(name,track,val);el.append(row)}draw()}catch(e){txt('status','Нет связи с Python')}setTimeout(refresh,150)}refresh();</script>'''

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/state':
            with LOCK: body=json.dumps(STATE,ensure_ascii=False,allow_nan=False).encode('utf-8')
            typ='application/json'
        elif self.path in ('/','/index.html'):
            body=HTML.encode('utf-8');typ='text/html; charset=utf-8'
        else:
            self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',typ);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def log_message(self,*args): pass

def dashboard(port, no_browser):
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    url=f'http://127.0.0.1:{port}/';print('Dashboard:',url,flush=True)
    if not no_browser: webbrowser.open(url)
    return server

class Brain:
    def __init__(self, live=False, rebuild=False):
        self.fly=None;self.live=live
        if CACHE.exists() and not rebuild:
            with np.load(CACHE,allow_pickle=False) as z:
                for k in z.files: setattr(self,k,z[k])
            print('Loaded neural response cache.',flush=True)
        else:
            self.build()
        publish(neurons=int(self.neurons),source='Cached neural responses (interpolated)')
        if live: self.setup()
    def setup(self):
        if self.fly is None:
            from flyosu import model
            self.model=model;self.fly=model.build(regime='play');self.baseline=self.fly.settle()
    def sim(self,dx,dy):
        f=self.fly;ext=f.stimulus([(float(dx*85),float(-dy*50),1.0)])
        r,_=f.net.run(ext,duration_ms=80,dt=self.model.DT_PLAY,r0=self.baseline.copy())
        return r
    def build(self):
        from sklearn.linear_model import Ridge
        self.setup();f=self.fly;print(f.summary(),flush=True)
        classes=f.class_of('super_class').astype(str);self.neurons=np.array(f.net.n)
        self.names=np.array(sorted(set(classes)))
        rng=np.random.default_rng(23);self.sample=np.concatenate([rng.choice(np.flatnonzero(classes==k),size=min(48,np.sum(classes==k)),replace=False) for k in self.names]).astype(int)
        self.sample_classes=classes[self.sample];self.ids=np.asarray(f.node_ids)[self.sample]
        self.group_idx=[np.flatnonzero(classes==k) for k in self.names]
        grid=np.array([(x,y) for x in np.linspace(-1,1,GRID) for y in np.linspace(-1,1,GRID)])
        features=[];rates=[];groups=[]
        for i,(x,y) in enumerate(grid):
            r=self.sim(x,y);features.append(r[f.dn]-self.baseline[f.dn]);rates.append(r[self.sample]);groups.append([r[ii].mean() for ii in self.group_idx]);
            if i%5==0: publish(status=f'Calibration {i+1}/{len(grid)}',rates=np.clip(r[self.sample],0,1).tolist(),groups=dict(zip(self.names.tolist(),map(float,groups[-1]))),neurons=int(self.neurons),source='Actual simulated neural rates');print(f'Calibration {i+1}/{len(grid)}',flush=True)
        X=np.asarray(features,dtype=float);self.mean=X.mean(0);self.scale=np.maximum(X.std(0),1e-6);reg=Ridge(alpha=10.).fit((X-self.mean)/self.scale,grid);self.coef=reg.coef_;self.intercept=reg.intercept_
        self.lookup=reg.predict((X-self.mean)/self.scale).reshape(GRID,GRID,2);self.rates=np.asarray(rates).reshape(GRID,GRID,-1);self.groups=np.asarray(groups).reshape(GRID,GRID,-1)
        test=rng.uniform(-1,1,(12,2));pred=[]
        for x,y in test:
            r=self.sim(x,y);pred.append(reg.predict(((r[f.dn]-self.baseline[f.dn]-self.mean)/self.scale)[None,:])[0])
        self.error=np.array(np.linalg.norm(np.array(pred)-test,axis=1).mean());print('Held-out normalized readout error:',float(self.error),flush=True)
        atomic_npz(CACHE,**{k:getattr(self,k) for k in ('neurons','names','sample','sample_classes','ids','mean','scale','coef','intercept','lookup','rates','groups','error')})
    def motor(self,dx,dy):
        dx,dy=np.clip([dx,dy],-1,1)
        if self.live:
            r=self.sim(dx,dy);f=self.fly
            v=self.coef@((r[f.dn]-self.baseline[f.dn]-self.mean)/self.scale)+self.intercept
            classes=f.class_of('super_class').astype(str) if not hasattr(self,'group_idx') else None
            if classes is not None: self.group_idx=[np.flatnonzero(classes==k) for k in self.names]
            return v,r[self.sample],np.array([r[ii].mean() for ii in self.group_idx])
        a,b=(np.array([dx,dy])+1)*(GRID-1)/2;i,j=min(int(a),GRID-2),min(int(b),GRID-2);f,g=a-i,b-j
        def interp(z):return (1-f)*(1-g)*z[i,j]+f*(1-g)*z[i+1,j]+(1-f)*g*z[i,j+1]+f*g*z[i+1,j+1]
        return interp(self.lookup),interp(self.rates),interp(self.groups)
    def telemetry(self,rates,groups):
        return {'rates':np.clip(np.nan_to_num(rates),0,1).tolist(),'groups':dict(zip(self.names.tolist(),np.clip(np.nan_to_num(groups),0,1).tolist())), 'source':'Actual simulated neural rates' if self.live else 'Cached simulated rates (interpolated)'}

class Agent:
    def __init__(self):
        self.q=np.zeros(SHAPE,dtype=np.float32);self.n=0;self.hist=[];self.best=0.;self.reward=0.
        if POLICY.exists():
            with np.load(POLICY,allow_pickle=False) as z:
                if z['q'].shape!=SHAPE: raise ValueError('Incompatible experience file; rename it to reset.')
                self.q=z['q'];self.n=int(z['n']);self.hist=z['hist'].tolist();self.best=float(z['best']);self.reward=float(z['reward'])
        self.rng=np.random.default_rng()
    def save(self): atomic_npz(POLICY,q=self.q,n=self.n,hist=np.array(self.hist[-150:]),best=self.best,reward=self.reward)
    def state(self,delta,v,t,radius):
        d=float(np.linalg.norm(delta));m=float(np.linalg.norm(v));cos=float(np.dot(delta,v)/max(d*m,1e-8))
        return (int(np.digitize(d/radius,[.75,1.5,3,7])),int(np.digitize(cos,[.15,.75])),int(np.digitize(t,[-.065,-.025,.025,.065,.20])))
    def action(self,s,eps):
        if self.rng.random()<eps:return int(self.rng.integers(10))
        a=self.q[s];choices=np.flatnonzero(np.isclose(a,a.max()));return int(self.rng.choice(choices))
    def update(self,s,a,reward,nxt,done):
        q=self.q[s+(a,)];future=0 if done else .93*self.q[nxt].max();self.q[s+(a,)]=q+.12*(reward+future-q)

def train(brain,agent,episodes,watch):
    rng=agent.rng;radius=.045;dt=.025;last_update=0.;print('Training Q-learning; Ctrl+C saves progress.',flush=True)
    for ep in range(episodes):
        hits=misses=0;total=0.;p=rng.uniform(-.65,.65,2);eps=max(.045,.40*math.exp(-agent.n/120))
        for note in range(24):
            target=rng.uniform(-.75,.75,2);t=.50;done=False
            v,r,g=brain.motor(*(target-p))
            while not done:
                delta=target-p;s=agent.state(delta,v,t,radius);a=agent.action(s,eps);gain=GAINS[a//2];tap=bool(a%2)
                old=np.linalg.norm(delta);p=np.clip(p+np.clip(v,-1,1)*gain*.35,-1,1);dist=np.linalg.norm(target-p)
                reward=float((old-dist)*1.6-.015);hit=bool(tap and dist<radius and abs(t)<=.065)
                if hit: reward+=5.;hits+=1;done=True
                elif tap: reward-=.65
                tnext=t-dt
                if not done and tnext<-.065: reward-=3.;misses+=1;done=True
                v2,r2,g2=brain.motor(*(target-p));nxt=agent.state(target-p,v2,tnext,radius);agent.update(s,a,reward,nxt,done);total+=reward
                now=time.monotonic()
                if now-last_update>.1 or watch:
                    publish(mode='TRAIN',status='Learning',target=((target+1)/2).tolist(),cursor=((p+1)/2).tolist(),radius=radius/2,ring=max(1,1+max(t,0)*4),timing=t,click=tap,hits=hits,misses=misses,episodes=agent.n,reward=float(total),**brain.telemetry(r,g));last_update=now
                if watch:time.sleep(dt)
                t=tnext;v,r,g=v2,r2,g2
        agent.n+=1;acc=hits/24;agent.hist.append(acc);agent.hist=agent.hist[-150:];agent.best=max(agent.best,acc);agent.reward=total
        agent.save();publish(episodes=agent.n,accuracy=acc,history=agent.hist,reward=float(total),hits=hits,misses=misses)
        print(f'Episode {agent.n:4d}: {hits:2d}/24 | {acc:6.1%} | reward {total:+.1f} | exploration {eps:.2f}',flush=True)
    publish(status='Training complete; experience saved')

def live( brain,agent,args):
    import ctypes as C
    from ctypes import wintypes as W
    import cv2,mss
    if os.name!='nt':raise RuntimeError('Live mouse mode requires Windows.')
    if agent.n==0:raise RuntimeError('Train first: python fly_standard_v3.py --train 300')
    if not np.isfinite(brain.error) or float(brain.error)>.45:raise RuntimeError('Neural readout calibration error too high for live control.')
    u=C.windll.user32
    try:u.SetProcessDPIAware()
    except Exception:pass
    u.GetForegroundWindow.restype=W.HWND
    u.GetClientRect.argtypes=[W.HWND,C.POINTER(W.RECT)];u.ClientToScreen.argtypes=[W.HWND,C.POINTER(W.POINT)]
    u.GetWindowTextW.argtypes=[W.HWND,W.LPWSTR,C.c_int]
    def window():
        hwnd=u.GetForegroundWindow();b=C.create_unicode_buffer(512);u.GetWindowTextW(hwnd,b,len(b))
        if 'osu!' not in b.value.lower():return None
        rect,o=W.RECT(),W.POINT(0,0)
        if not u.GetClientRect(hwnd,C.byref(rect)) or not u.ClientToScreen(hwnd,C.byref(o)):return None
        w,h=rect.right,rect.bottom
        return (hwnd,o.x,o.y,w,h) if w>=320 and h>=240 and o.x>=0 and o.y>=0 else None
    def key(k):return bool(u.GetAsyncKeyState(k)&0x8000)
    armed=False;old=False;lastclick=0.;last_hit=None;prev=None;speed=None;lastpub=0.
    publish(mode='LIVE',status='Paused · F8',episodes=agent.n,accuracy=agent.hist[-1] if agent.hist else None,history=agent.hist,reward=agent.reward)
    print('OFFLINE ONLY. Focus osu! window. F8 toggle; F9 quit.',flush=True)
    with mss.mss() as sct:
        while not key(0x78):
            f8=key(0x77)
            if f8 and not old:
                armed=not armed;prev=None;speed=None;last_hit=None;publish(status='Playing' if armed else 'Paused · F8')
                print('ARMED' if armed else 'PAUSED',flush=True)
            old=f8;win=window()
            if not armed or win is None:
                if armed:armed=False;publish(status='Paused · lost focus');print('Window lost; paused.',flush=True)
                time.sleep(.025);continue
            hwnd,left,top,w,h=win;now=time.monotonic();factor=640/w
            frame=np.asarray(sct.grab(dict(left=left,top=top,width=w,height=h)))
            gray=cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame,(640,max(1,round(h*factor)))),cv2.COLOR_BGRA2GRAY),(5,5),1.2)
            margin=int(gray.shape[0]*.10);r0=args.radius
            found=cv2.HoughCircles(gray[margin:-margin,35:605],cv2.HOUGH_GRADIENT,dp=1.2,minDist=max(12,r0*.75),param1=100,param2=24,minRadius=max(5,int(r0*.65)),maxRadius=int(r0*1.45))
            if found is None:prev=None;speed=None;publish(target=None,click=False);time.sleep(.01);continue
            p=W.POINT();u.GetCursorPos(C.byref(p));px,py=p.x,p.y
            angles=np.linspace(0,2*np.pi,72,endpoint=False);cand=[]
            for x,y,r in found[0].astype(float):
                x+=35;y+=margin;sx,sy=left+x/factor,top+y/factor
                if last_hit and now-lastclick<.25 and np.hypot(sx-last_hit[0],sy-last_hit[1])<r0/factor:continue
                radii=np.arange(r+2,r0*3.2,1.5);ring=None
                if len(radii):
                    xx=np.round(x+radii[:,None]*np.cos(angles)).astype(int);yy=np.round(y+radii[:,None]*np.sin(angles)).astype(int)
                    valid=(xx>=0)&(xx<gray.shape[1])&(yy>=0)&(yy<gray.shape[0]);vals=gray[np.clip(yy,0,gray.shape[0]-1),np.clip(xx,0,gray.shape[1]-1)]
                    strength=((vals>65)&valid).sum(1)/72;idx=int(np.argmax(strength))
                    if strength[idx]>.35:ring=float(radii[idx])
                score=abs(r-r0)*2+np.hypot(sx-px,sy-py)*factor*.025+(ring-r)*.6 if ring is not None else abs(r-r0)*2+25
                if prev and np.hypot(sx-prev[0],sy-prev[1])<r0/factor*.6:score-=r0*.55
                cand.append((score,sx,sy,r,ring))
            if not cand:time.sleep(.01);continue
            _,sx,sy,r,ring=min(cand,key=lambda c:c[0]);same=prev and np.hypot(sx-prev[0],sy-prev[1])<r0/factor*.6
            if not same:speed=None
            if same and ring is not None and prev[2] is not None:
                gap=now-prev[3];shrink=(prev[2]-ring)/max(gap,.001)
                if 8<shrink<1000:speed=shrink if speed is None else .65*speed+.35*shrink
            prev=(sx,sy,ring,now)
            t=float(np.clip((ring-r)/speed,-.10,.55)) if ring is not None and speed else .35
            delta=np.clip(np.array([(sx-px)/(w/2),(sy-py)/(h/2)]),-1,1);rad=2*r/factor/w
            v,rates,groups=brain.motor(*delta);a=agent.action(agent.state(delta,v,t,rad),0.)
            change=np.clip(v,-1,1)*GAINS[a//2]*.35;nx=int(np.clip(px+change[0]*w/2,left,left+w-1));ny=int(np.clip(py+change[1]*h/2,top,top+h-1))
            click=bool(a%2 and ring is not None and speed is not None and t<=.065 and np.hypot(sx-nx,sy-ny)<r/factor*.80 and now-lastclick>.09)
            if not key(0x78) and not key(0x77) and window()==win:
                u.SetCursorPos(nx,ny)
                if click:u.mouse_event(2,0,0,0,0);u.mouse_event(4,0,0,0,0);lastclick=now;last_hit=(sx,sy)
            if now-lastpub>.08:
                publish(target=[(sx-left)/w,(sy-top)/h],cursor=[(nx-left)/w,(ny-top)/h],radius=r/factor/w,ring=ring/r if ring is not None else None,timing=t,click=click,**brain.telemetry(rates,groups));lastpub=now
            time.sleep(.005)
    publish(status='Stopped')

def main():
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train',type=int,metavar='EPISODES');mode.add_argument('--live',action='store_true');mode.add_argument('--dashboard-only',action='store_true')
    p.add_argument('--watch',action='store_true',help='Train at real-time speed for viewing');p.add_argument('--live-brain',action='store_true',help='Recompute neural rates rather than interpolate cache');p.add_argument('--port',type=int,default=8765);p.add_argument('--no-browser',action='store_true');p.add_argument('--rebuild',action='store_true');p.add_argument('--radius',type=float,default=23)
    args=p.parse_args();server=dashboard(args.port,args.no_browser);agent=Agent()
    publish(episodes=agent.n,accuracy=agent.hist[-1] if agent.hist else None,history=agent.hist,reward=agent.reward)
    try:
        if args.dashboard_only:publish(status='Saved training history');threading.Event().wait()
        else:
            if args.train is not None and args.train<1:p.error('--train must be positive')
            brain=Brain(args.live_brain,args.rebuild)
            if args.live:live(brain,agent,args)
            else:
                train(brain,agent,args.train,args.watch)
                print('Done. Dashboard stays open; Ctrl+C exits.',flush=True);threading.Event().wait()
    except KeyboardInterrupt:
        print('\nStopped. Completed episodes are saved.',flush=True)
    finally:server.shutdown();server.server_close()
if __name__=='__main__':main()
