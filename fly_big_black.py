"""FlyOSU v12.8 Boost5 ZX HR · headless dashboard option: vision priority, no video capture for dashboard; measurable click pulses and timing diagnostics; asynchronous vision, bounded visual memory and stop diagnostics; adaptive neural motor gain for long jumps; low-latency visible target scheduling; experimental activity-driven neuromodulation and history-dependence tests. Not a model of subjective feelings. Offline gameplay only.
Requires fly_standard_v3.py in the same folder and local tosu /json/v2.
"""
import argparse, json, math, time, os, threading, urllib.request, hashlib, copy
from collections import deque
from bisect import bisect_left, bisect_right
from pathlib import Path
import numpy as np
import fly_standard_v3 as core

DASHBOARD_ENABLED=False

DIR=core.ROOT/'data'/'standard_v11_9'
DIR.mkdir(parents=True,exist_ok=True)
FILE=DIR/'experience.json'
POLICY_FILE=DIR/'policy.json'
LAB_FILE=DIR/'lab_v11.json'
BEST_DIR=DIR/'best_v11'
BEST_DIR.mkdir(exist_ok=True)
# Preserve retry templates on first upgrade; v7 experience stays in its original folder.
import shutil
# Copy memory and compatible calibration caches once; never overwrite the old version.
old_dir=core.ROOT/'data'/'standard_v11_8'
if not old_dir.is_dir():old_dir=core.ROOT/'data'/'standard_v11_3'
if old_dir.is_dir() and not (DIR/'.migration_complete').exists():
    for f in old_dir.iterdir():
        if f.is_file() and (f.name in ('experience.json','policy.json','lab_v11.json') or f.name.startswith(('decoder_','plastic_','fail_retry.','result_retry.'))):
            if not (DIR/f.name).exists():shutil.copy2(f,DIR/f.name)
    (DIR/'.migration_complete').touch()
for name in ('fail_retry.json','fail_retry.png','result_retry.json','result_retry.png'):
    for version in ('standard_v11_1','standard_v11','standard_v10'):
        old=core.ROOT/'data'/version/name
        if old.is_file() and not (DIR/name).exists():shutil.copy2(old,DIR/name)
# Each policy samples continuous actions and learns from unambiguous real judgements.
# This is a contextual bandit (one-step reinforcement learning), not synaptic plasticity.
BOUNDS={
 'circle':np.array([[.55,2.8],[.005,.105],[.55,1.05]]),
 'slider':np.array([[.55,2.8],[0.,95.],[.65,1.35]]),
 'spinner':np.array([[.55,2.8],[2.,9.],[45.,115.]])}
LABELS={'circle':['gain','click_ms','aim_radius'],'slider':['gain','lead_ms','head_radius'],'spinner':['gain','rps','orbit_radius']}
DEFAULTS={'circle':[1.0,.055,.9],'slider':[1.0,20.,1.],'spinner':[1.0,5.,85.]}

def atomic_json(path, value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)

def normal(kind,values):
    lo,hi=BOUNDS[kind].T;return np.clip((np.asarray(values)-lo)/(hi-lo),.05,.95)

def physical(kind,values):
    lo,hi=BOUNDS[kind].T;return lo+(hi-lo)*np.asarray(values)

def parameters(kind,values):
    v=physical(kind,values).copy()
    if kind=='circle':v[1]*=1000
    return dict(zip(LABELS[kind],[round(float(x),3) for x in v]))

# Predicted transmitter identities are anatomical annotations, not receptor maps.
CHANNELS=('dopamine','serotonin','octopamine')
ALIASES={'dopamine':('dopamine','da','dop'),'serotonin':('serotonin','ser','5ht','5-ht'),'octopamine':('octopamine','oct','oa')}
class Modulation:
    def __init__(self,ann,root_ids,pre,post,contacts,strength):
        import scipy.sparse as sp
        import pandas as pd
        if 'top_nt' in ann.columns:
            nt=ann['top_nt'].fillna('').astype(str).str.strip().str.lower().to_numpy(dtype=str)
        else:
            path=core.ROOT/'data'/'neuron_annotations.tsv'
            if not path.exists():raise RuntimeError('FlyWire neurotransmitter annotations missing: data/neuron_annotations.tsv')
            df=pd.read_csv(path,sep='\t',usecols=['root_id','top_nt'],dtype={'root_id':str,'top_nt':str}).drop_duplicates('root_id')
            nt=df.set_index('root_id')['top_nt'].reindex(np.asarray(root_ids).astype(str)).fillna('').str.strip().str.lower().to_numpy(dtype=str)
        self.n=len(root_ids);self.strength=float(strength);self.enabled=True;self.feedback_scale=1.
        self.ids=[];self.projections=[];self.targets=[];self.counts=[]
        for k in CHANNELS:
            ids=np.flatnonzero(np.isin(nt,ALIASES[k]));self.ids.append(ids)
            mask=np.isin(pre,ids);a=pre[mask];b=post[mask];v=contacts[mask].astype(np.float32)
            m=sp.csr_matrix((v,(b,a)),shape=(self.n,self.n),dtype=np.float32)
            totals=np.asarray(m.sum(axis=1)).ravel();target=np.flatnonzero(totals>0)
            m=sp.diags(1./np.maximum(totals,1.),dtype=np.float32)@m
            self.projections.append(m.tocsr());self.targets.append(target);self.counts.append(int(mask.sum()))
        if not any(len(x) for x in self.ids):raise RuntimeError('No annotated dopamine/serotonin/octopamine neurons in selected graph. Try --brain full; no synthetic neurons substituted.')
        self.tau=np.asarray([160.,260.,100.],np.float32)[:,None] # illustrative time constants in simulation ticks
        self.fields=np.zeros((3,self.n),np.float32);self.gain=np.ones(self.n,np.float32);self.ticks=0;self.pulse=0.;self.feedback=0;self.last_activity=np.zeros(3,np.float32)
        print('V11 annotated populations:',json.dumps(self.info()),flush=True)
    def reset(self):
        self.fields.fill(0);self.gain.fill(1);self.ticks=0;self.pulse=0.;self.feedback=0;self.last_activity.fill(0)
    def feedback_input(self,reward):
        # Artificial task feedback input, not a measured biological dopamine response.
        if self.enabled and len(self.ids[0]):self.pulse=float(np.clip(self.pulse+.0015*self.feedback_scale*reward,-.006*self.feedback_scale,.006*self.feedback_scale));self.feedback+=1
    def step(self,r,current):
        self.ticks+=1
        if not self.enabled:return current
        activity=np.maximum(r,0)
        for j,(ids,m,targets) in enumerate(zip(self.ids,self.projections,self.targets)):
            self.last_activity[j]=float(activity[ids].mean()) if len(ids) else 0.
            if len(targets):
                drive=m@activity
                self.fields[j]+=(drive-self.fields[j])/self.tau[j,0]
        # Generic local excitability modulation, identical sign because receptor identities are unknown.
        self.gain[:]=1.+self.strength*np.clip(self.fields.sum(axis=0),0,1)
        current=current*self.gain
        if len(self.ids[0]):current[self.ids[0]]+=self.pulse
        self.pulse*=.985
        return current
    def info(self):
        return {k:dict(neurons=len(ids),contacts=c,targets=len(t),activity=float(self.last_activity[j]),slow_field=float(self.fields[j,t].mean()) if len(t) else 0.) for j,(k,ids,c,t) in enumerate(zip(CHANNELS,self.ids,self.counts,self.targets))}
    def telemetry(self):
        return dict(mod_enabled=self.enabled,mod_populations=self.info(),mod_ticks=self.ticks,mod_feedback=self.feedback,mod_gain_mean=float(self.gain.mean()),mod_gain_max=float(self.gain.max()),mod_pulse=self.pulse)

def jump_motion(v, delta, gain, boost):
    """Scale the neural motor vector, never substitute the target direction.
    Smooth acceleration for distant stimuli; original controller near the target.
    Limit the length of accelerated commands to the remaining normalized distance.
    """
    v=np.clip(np.asarray(v,dtype=float),-1.,1.)
    distance=float(np.linalg.norm(delta))
    q=float(np.clip((distance-.08)/.37,0.,1.))
    factor=1.+(boost-1.)*q*q*(3.-2.*q)
    base=.35*float(gain)
    effective=min(base*factor,max(base, .35*max(3.,boost)))
    step=v*effective
    length=float(np.linalg.norm(step))
    if length>distance and length>0.:step*=distance/length
    return step,effective/base

def frozen_matrix(W, pp, pq, pw, gains):
    """Fold the frozen per-contact correction into the same sparse graph."""
    import scipy.sparse as sp
    if not np.any(gains):return W
    correction=sp.csr_matrix((pw*gains,(pq,pp)),shape=W.shape,dtype=np.float32)
    result=(W+correction).tocsr();result.sum_duplicates();result.sort_indices()
    return result

class FullBrain:
    """Persistent signed rate model, fitted neural readout, experimental per-edge reinforcement."""
    def __init__(self, args, cx=None, ret=None):
        import scipy.sparse as sp
        import hashlib
        self.args=args;self.learn=not args.evaluate;self.lr=args.learning_rate;self.kind_base={k:0. for k in BOUNDS};self.rng=np.random.default_rng(91)
        if cx is None:
            from flyosu import connectome, retina
            cx=connectome.load();ret=retina.build(cx)
        if args.brain=='compact':
            from flyosu import subgraph
            nodes=subgraph.visual_to_descending(cx,ret.idx,n_keep=20000).node_ids
        else:nodes=np.arange(cx.n_neurons,dtype=np.int32)
        self.neurons=len(nodes);self.steps=args.steps;self.mode=args.brain
        classes=cx.ann.iloc[nodes]['super_class'].fillna('unknown').astype(str).to_numpy(dtype=str)
        self.names=np.unique(classes);self.group_idx=[np.flatnonzero(classes==k) for k in self.names]
        self.sample=np.concatenate([self.rng.choice(ii,min(48,len(ii)),replace=False) for ii in self.group_idx]);self.dn=np.flatnonzero(classes=='descending')
        local=np.full(cx.n_neurons,-1,np.int32);local[nodes]=np.arange(self.neurons,dtype=np.int32)
        self.ph=local[ret.idx];assert np.all(self.ph>=0) and len(self.dn)>0
        self.ret=ret;pre=local[cx.pre];post=local[cx.post]
        contact_mask=(pre>=0)&(post>=0)
        self.mod=Modulation(cx.ann.iloc[nodes],np.asarray(cx.root_id)[nodes],pre[contact_mask],post[contact_mask],cx.syn[contact_mask],getattr(args,'mod_strength',.025))
        self.mod.enabled=not getattr(args,'no_modulation',False);self.mod.feedback_scale=getattr(args,'feedback_scale',1.)
        ok=contact_mask&(cx.sign!=0)
        pre=pre[ok];post=post[ok];w=cx.syn[ok].astype(np.float32)*cx.sign[ok]
        self.edges=len(w);den=np.bincount(post,weights=np.abs(w),minlength=self.neurons).astype(np.float32);w*=1.35/np.maximum(den[post],1.)
        self.W=sp.csr_matrix((w,(post,pre)),shape=(self.neurons,self.neurons),dtype=np.float32)
        mask=np.zeros(self.neurons,bool);mask[self.dn]=True
        choose=np.flatnonzero(mask[post]);choose=self.rng.choice(choose,min(32768,len(choose)),replace=False)
        self.pp=pre[choose];self.pq=post[choose];self.pw=w[choose].copy()
        self._frozen_W=None;self._frozen_owner=None;self._fast_enabled=bool(args.evaluate and not getattr(args,"reference_neural",False) and not self.mod.enabled);self.gains=np.zeros(len(choose),np.float32);self.trials={};self.current=None;self.updates=0;self.base=0.;self.dirty=0;self.ms=0.;self.calls=0;self.last_change=0.
        self.r=np.zeros(self.neurons,np.float32);self.motor_history=deque(maxlen=128);self.motor_raw_peak=0.;self.motor_sat=0.
        digest=hashlib.sha256(np.asarray(cx.root_id)[nodes].tobytes()+self.pp.tobytes()+self.pq.tobytes()+self.pw.tobytes()).hexdigest()[:16]
        self.node_ids=np.asarray(cx.root_id)[nodes].copy();self.tag=f'{self.mode}_{self.steps}_{digest}';self.path=DIR/f'plastic_{self.tag}.npz';cal=DIR/f'decoder_{self.tag}_robust2_mod{int(self.mod.enabled)}_{self.mod.strength:.6f}_fb{self.mod.feedback_scale:.6f}.npz'
        print(f'Brain: {self.neurons:,} neurons, {self.edges:,} signed edges, {len(self.pw):,} individually adjustable edges',flush=True)
        del pre,post,w,ok,local,den,choose,mask,cx,contact_mask
        if cal.exists():
            with np.load(cal,allow_pickle=False) as z:
                self.coef=z['coef'];self.mean=z['mean'];self.scale=z['scale'];self.intercept=z['intercept'];self.calibration_choice=str(z['choice'].item())
        else:
            self.fit_decoder()
            core.atomic_npz(cal,coef=self.coef,mean=self.mean,scale=self.scale,intercept=self.intercept,choice=np.asarray(self.calibration_choice))
        print('V11.2 decoder selected:',self.calibration_choice,flush=True)
        if self.path.exists():
            with np.load(self.path,allow_pickle=False) as z:
                g=z['gains'].astype(np.float32)
                if g.shape!=self.gains.shape or not np.isfinite(g).all():raise ValueError('Invalid v10 plasticity file')
                self.gains=np.clip(g,-.08,.08);self.updates=int(z['updates']);self.base=float(z['baseline'])
                self.kind_base=dict(zip(BOUNDS,map(float,z['kind_base']))) if 'kind_base' in z else {k:self.base for k in BOUNDS}
        self.report=self.validate()
        if self._fast_enabled and not self.report['passed']:
            print('Frozen sparse core failed validation; retrying reference core.',flush=True)
            self._fast_enabled=False;self._frozen_W=None;self._frozen_owner=None;self.report=self.validate()
        self.error=self.report['error'];self.ready=self.report['passed']
        self.reset();print('V11.2 neural validation:',json.dumps(self.report),flush=True)
        (core.publish(neurons=self.neurons,**self.extra()) if DASHBOARD_ENABLED else None)
    @staticmethod
    def points(seed,n):
        rng=np.random.default_rng(seed);xy=rng.uniform(-1,1,(n,2));xy[::2]*=.18;rng.shuffle(xy);return xy
    def collect(self,xy,gains,progress=False,feedback=0):
        self.reset();X=[];start=time.perf_counter()
        if feedback:self.condition(feedback,gains)
        for i,(a,b) in enumerate(xy):
            if feedback and i%3==0:self.mod.feedback_input(feedback)
            self.advance(a,b,self.steps,gains);X.append(self.r[self.dn].copy())
            if progress and i%24==0:
                print(f'V11.2 calibration feedback={feedback:+d} {i+1}/{len(xy)}',flush=True);(core.publish(status=f'Neural calibration {i+1}/{len(xy)}',neurons=self.neurons) if DASHBOARD_ENABLED else None)
        return np.asarray(X),(time.perf_counter()-start)*1000/len(xy)
    def features(self,x):
        # Restore the V10/V11 signed-rate normalization; candidate-specific scale floor.
        return (x-self.mean)/self.scale
    def fit_decoder(self):
        from sklearn.linear_model import Ridge
        labels=[];parts=[]
        signs=((0,101),(1,102),(-1,103)) if self.mod.enabled else ((0,101),)
        for sign,seed in signs:
            y=self.points(seed,192);x,_=self.collect(y,np.zeros_like(self.gains),progress=True,feedback=sign)
            labels.append(y);parts.append(x)
        all_x=np.concatenate(parts);all_y=np.concatenate(labels)
        # Candidate zero exactly restores the previously working neutral training recipe.
        specs=[('neutral-v10',1e-6,5.,False,1.,1.)]
        if self.mod.enabled:
            specs += [('joint-balanced',1e-6,5.,True,2.,1.),('joint-near',1e-5,5.,True,4.,.5),('joint-stable',1e-4,2.,True,5.,.5),('neutral-near',1e-6,5.,False,4.,1.)]
        best=None
        for name,floor,alpha,joint,near_weight,feedback_weight in specs:
            x=all_x if joint else parts[0];y=all_y if joint else labels[0]
            self.mean=x.mean(0);self.scale=np.maximum(x.std(0),floor)
            weights=np.where(np.linalg.norm(y,axis=1)<=.30,near_weight,1.)
            if joint:weights[len(labels[0]):]*=feedback_weight
            reg=Ridge(alpha=alpha).fit(self.features(x),y,sample_weight=weights)
            self.coef=reg.coef_;self.intercept=reg.intercept_
            # Separate development stimuli and starts; never select on final gate seeds.
            dev=[self.validate_case(sign,sample_seed=804+sign,goal_seed=905) for sign,_ in signs]
            score=(sum(not d['passed'] for d in dev),sum(8-d['closed_loop_hits'] for d in dev),max(d['near_error'] for d in dev),float(np.mean([d['error'] for d in dev])))
            print('V11.2 development:',json.dumps({'candidate':name,'hits':[d['closed_loop_hits'] for d in dev],'error':[round(d['error'],5) for d in dev],'near_error':[round(d['near_error'],5) for d in dev]}),flush=True)
            if best is None or score<best[0]:
                best=(score,name,self.coef.copy(),self.mean.copy(),self.scale.copy(),self.intercept.copy())
        _,self.calibration_choice,self.coef,self.mean,self.scale,self.intercept=best
        self.reset()
    def condition(self,feedback,gains):
        for _ in range(24):
            self.mod.feedback_input(feedback)
            self.advance(.35,-.2,self.steps,gains)
    def raw_decode(self):
        return self.coef@self.features(self.r[self.dn])+self.intercept
    def decode(self):
        raw=np.nan_to_num(self.raw_decode(),nan=0.,posinf=0.,neginf=0.)
        self.motor_raw_peak=float(np.max(np.abs(raw)))
        self.motor_history.append(float(np.any(np.abs(raw)>=1.)))
        self.motor_sat=float(np.mean(self.motor_history))
        return np.clip(raw,-1,1)
    def validate_case(self,feedback,sample_seed=None,goal_seed=303):
        y=self.points(202+feedback if sample_seed is None else sample_seed,64);x,ms=self.collect(y,self.gains,feedback=feedback)
        raw=self.features(x)@self.coef.T+self.intercept
        pred=np.clip(raw,-1,1);dist=np.linalg.norm(y,axis=1);err=np.linalg.norm(pred-y,axis=1);sel=dist>.08
        cos=(pred*y).sum(1)/np.maximum(dist*np.linalg.norm(pred,axis=1),1e-9)
        hits=0;final=[]
        for start in np.random.default_rng(goal_seed).uniform(-.75,.75,(8,2)):
            self.reset();p=start.copy()
            if feedback:self.condition(feedback,self.gains)
            for i in range(25):
                if np.linalg.norm(p)<=.04:break
                if feedback and i%3==0:self.mod.feedback_input(feedback)
                self.advance(*np.clip(-p,-1,1),self.steps,self.gains);p=np.clip(p+.35*self.decode(),-1,1)
            d=float(np.linalg.norm(p));final.append(d);hits+=d<=.04
        self.reset();error=float(err.mean());direction=float((cos[sel]>0).mean()*100);sat=float(np.mean(np.any(np.abs(raw)>=1.,axis=1)))
        passed=bool(np.isfinite(raw).all() and hits>= (8 if feedback==0 else 7) and error<=.25 and direction>=90. and sat<=.25)
        return dict(passed=passed,error=error,near_error=float(err[dist<=.30].mean()),direction_pct=direction,closed_loop_hits=int(hits),closed_loop_tests=8,closed_loop_final_error=float(np.mean(final)),simulation_ms=round(ms,3),saturation_fraction=sat)
    def validate(self):
        neutral=self.validate_case(0)
        stress={k:self.validate_case(sign) for k,sign in [('positive',1),('negative',-1)]} if self.mod.enabled else {}
        return {**neutral,'passed':bool(neutral['passed'] and all(v['passed'] for v in stress.values())), 'neutral_passed':neutral['passed'],'feedback_validation':stress}
    def jump_test(self,boost):
        reports=[]
        for feedback in ([0,1,-1] if self.mod.enabled else [0]):
            hits=0;steps=[];errors=[]
            for start in np.random.default_rng(519).uniform(-.88,.88,(8,2)):
                self.reset();pos=start.copy();n=0
                if feedback:self.condition(feedback,self.gains)
                for _ in range(25):
                    if np.linalg.norm(pos)<=.04:break
                    if feedback and n%3==0:self.mod.feedback_input(feedback)
                    delta=np.clip(-pos,-1,1)
                    self.advance(*delta,self.steps,self.gains)
                    move,_=jump_motion(self.decode(),delta,1.,boost)
                    pos=np.clip(pos+move,-1,1);n+=1
                err=float(np.linalg.norm(pos));hits+=err<=.04;steps.append(n);errors.append(err)
            reports.append(dict(feedback=feedback,hits=int(hits),tests=8,mean_steps=float(np.mean(steps)),mean_error=float(np.mean(errors))))
        self.reset()
        return dict(boost=boost,passed=all(r['hits']>=(8 if r['feedback']==0 else 7) for r in reports),cases=reports)

    def advance(self,x,y,steps,gains,stimulus=True):
        drive=self.ret.drive([(float(x*85),float(-y*50),1.)]) if stimulus else np.zeros(len(self.ph),np.float32);r=self.r
        # Only reuse a compiled graph for explicit evaluation, never exploration or training.
        cached=self._fast_enabled and not self.learn and gains is self.gains
        if cached:
            if self._frozen_owner is not gains:
                self._frozen_W=frozen_matrix(self.W,self.pp,self.pq,self.pw,gains);self._frozen_owner=gains
            W=self._frozen_W;adjust=None
        else:
            W=self.W;adjust=self.pw*gains if np.any(gains) else None
        # V12.6: identical float32 operation order, but reuse the temporary
        # CSR output for tanh and blending. Keep the reference path intact.
        if cached and not self.mod.enabled and getattr(self.args,'inplace_core',False):
            for _ in range(steps):
                r[self.ph]=drive;current=W@r
                np.tanh(current,out=current)
                np.multiply(current,.70,out=current)
                np.multiply(r,.30,out=r)
                np.add(r,current,out=r)
                r[self.ph]=drive
            self.mod.ticks+=steps
        else:
            for _ in range(steps):
                r[self.ph]=drive;current=W@r
                if adjust is not None:
                    current+=np.bincount(self.pq,weights=adjust*r[self.pp],minlength=self.neurons).astype(np.float32)
                current=self.mod.step(r,current)
                r=.30*r+.70*np.tanh(current);r[self.ph]=drive
        self.r=r.astype(np.float32,copy=False)
    def select(self,i,kind):
        self.current=i
        if self.learn and i is not None and i not in self.trials:
            # Per-edge perturbations; one fixed vector for this object's entire decision.
            eps=self.rng.choice([-1.,1.],len(self.gains)).astype(np.float32)
            self.trials[i]={'eps':eps,'used':False,'kind':kind}
    def motor(self,dx,dy):
        t=time.perf_counter();z=self.trials.get(self.current);g=self.gains
        if z is not None:
            z['used']=True;g=np.clip(g+.006*z['eps'],-.086,.086)
        self.advance(*np.clip([dx,dy],-1,1),self.steps,g);v=self.decode()
        self.ms=(time.perf_counter()-t)*1000;self.calls+=1
        if not DASHBOARD_ENABLED:return v,None,None
        a=np.abs(self.r);return v,a[self.sample],np.array([a[ii].mean() for ii in self.group_idx])
    def reward(self,i,reward):
        z=self.trials.pop(i,None)
        if not self.learn or not z or not z['used']:return
        old=self.gains.copy();k=z['kind'];adv=float(reward-self.kind_base[k])
        self.gains=np.clip(self.gains+self.lr*(.0012*adv*z['eps']-.0005*self.gains),-.08,.08).astype(np.float32)
        self.kind_base[k]=.95*self.kind_base[k]+.05*reward;self.base=.95*self.base+.05*reward;self.updates+=1;self.dirty+=1
        self.last_change=float(np.max(np.abs(self.gains-old))) if len(old) else 0.
        if self.dirty>=8:self.save()
    def reset(self):
        self.r.fill(0);self.current=None;self.trials.clear();self.mod.reset();self.motor_history.clear();self.motor_raw_peak=0.;self.motor_sat=0.
    def save(self):
        if self.learn and self.dirty:
            core.atomic_npz(self.path,gains=self.gains,updates=self.updates,baseline=self.base,kind_base=np.array(list(self.kind_base.values())));self.dirty=0
    def extra(self):
        # Static weight summary can be reused only in frozen evaluation.
        # All gain updates and checkpoint restores in this class replace the array.
        owner=getattr(self,'_summary_owner',None)
        if self._fast_enabled and not self.learn and owner is self.gains:
            changed,rms,ids,edge_details,delta_rms=self._weight_summary
        else:
            delta=self.pw*self.gains;changed=int(np.count_nonzero(np.abs(delta)>1e-9));rms=float(np.sqrt(np.mean(self.gains**2))) if len(self.gains) else 0.
            ids=np.argsort(np.abs(delta))[-min(12,len(self.gains)):][::-1]
            edge_details=[dict(pre=str(self.node_ids[self.pp[i]]),post=str(self.node_ids[self.pq[i]]),base=float(self.pw[i]),weight=float(self.pw[i]+delta[i]),delta=float(delta[i])) for i in ids if abs(delta[i])>1e-9]
            delta_rms=float(np.sqrt(np.mean(delta**2))) if len(delta) else 0.
            if self._fast_enabled and not self.learn:
                self._summary_owner=self.gains
                self._weight_summary=(changed,rms,ids,edge_details,delta_rms)
        return {'neural_core':('frozen CSR / in-place' if getattr(self.args,'inplace_core',False) else 'frozen CSR') if self._fast_enabled else 'reference', 'brain_mode':self.mode,'brain_edges':self.edges,'plastic_edges':len(self.pw),'changed_edges':changed,'edge_details':edge_details,'weight_delta_rms':delta_rms,'synaptic_updates':self.updates,'brain_ms':round(self.ms,2),'brain_hz':round(1000/max(self.ms,.01),1) if self.calls else 0,'brain_steps':self.steps,'synaptic_gains':self.gains[ids].tolist(),'synaptic_rms':rms,'synaptic_change':self.last_change,'decoder_error':self.error,'calibration_choice':self.calibration_choice,'validation':self.report,'motor_saturation':self.motor_sat,'motor_raw_peak':self.motor_raw_peak,**self.mod.telemetry()}
    def telemetry(self,rates,groups):
        return {'rates':np.clip(rates,0,1).tolist(),'groups':dict(zip(self.names.tolist(),np.clip(groups,0,1).tolist())),'source':'Live recurrent signed activity (absolute value); class sample',**self.extra()}


class Policy:
    def __init__(self,path=POLICY_FILE,seed=None,learn=True):
        self.path=path;self.rng=np.random.default_rng(seed);self.learn=learn;self.lr=1.;self.lab=None;self.dirty=0;self.brain=None
        self.state={'version':1,'updates':0,'skipped':0,'types':{},'recent':[]}
        if path.exists():
            data=json.loads(path.read_text(encoding='utf-8'))
            if data.get('version')!=1:raise ValueError('Unsupported policy version')
            self.state=data
        for k in BOUNDS:
            self.state['types'].setdefault(k,{'mean':normal(k,DEFAULTS[k]).tolist(),'n':0,'baseline':.25,'score_sum':0.,'contexts':{}})
        self.pending={};self.consumed=set();self.objects=[];self.ends=[];self.starts=[];self.last=(0,0,0,0);self.last_clock=None
    def reset(self,objects):
        if self.brain:self.brain.reset()
        self.objects=list(objects);self.ends=sorted((o['end'],i) for i,o in enumerate(objects));self.starts=sorted((o['t'],i) for i,o in enumerate(objects));self.pending={};self.consumed=set();self.last=(0,0,0,0);self.last_clock=None
    def context(self,o):
        return 'fast' if o['gap']<300 else 'relaxed'
    def decision(self,i):
        if i is None:return None
        if i in self.pending:return self.pending[i]
        if i in self.consumed:return None
        o=self.objects[i];k=o['kind'];c=self.context(o);g=self.state['types'][k]
        loc=g['contexts'].setdefault(c,{'offset':[0.,0.,0.],'n':0})
        mu=np.clip(np.array(g['mean'])+np.array(loc['offset']),.05,.95)
        sigma=max(.055,.15/math.sqrt(1+g['n']/180))
        raw=self.rng.normal(mu,sigma) if self.learn else mu.copy()
        action=np.clip(raw,.015,.985)
        z={'i':i,'kind':k,'ctx':c,'mu':mu,'noise':(raw-mu)/sigma,'sigma':sigma,'action':action,'used':False}
        self.pending[i]=z;return z
    def action(self,i,kind):
        z=self.decision(i)
        if self.brain:self.brain.select(i if z is not None else None,kind)
        if z is None:return physical(kind,self.state['types'][kind]['mean'])
        if z['kind']!=kind:raise ValueError('Mismatched object type')
        z['used']=True
        return physical(kind,z['action'])
    def circle(self,clock,accept=None):
        # Use map time only for credit assignment / policy selection, not aiming.
        ix=bisect_left(self.starts,(clock-120,-1));c=[]
        for j in range(ix,len(self.starts)):
            t,i=self.starts[j]
            if t>clock+400:break
            if self.objects[i]['kind']=='circle' and i not in self.consumed and (accept is None or accept(self.objects[i])):c.append((abs(t-clock-70),i))
        return min(c)[1] if c else None
    def update(self,z,reward,judgement):
        if self.lab:self.lab.judgement(z,reward,judgement)
        if self.brain:self.brain.mod.feedback_input(reward)
        if not self.learn:return
        if self.brain:self.brain.reward(z['i'],reward)
        k=z['kind'];c=z['ctx'];g=self.state['types'][k];loc=g['contexts'][c]
        advantage=reward-g['baseline'];step=np.clip(self.lr*.018*advantage*z['noise']/max(z['sigma'],.055),-.065,.065)
        before=np.array(g['mean']);g['mean']=np.clip(before+.75*step,.05,.95).tolist()
        loc['offset']=np.clip(np.array(loc['offset'])+.25*step,-.18,.18).tolist()
        g['baseline']=float(.94*g['baseline']+.06*reward);g['n']+=1;g['score_sum']+=reward;loc['n']+=1;self.state['updates']+=1
        self.state['recent'].append({'type':k,'context':c,'judgement':judgement,'reward':reward,'action':parameters(k,z['action']),'before':parameters(k,before),'after':parameters(k,g['mean'])})
        self.state['recent']=self.state['recent'][-120:];self.dirty+=1
        if self.dirty>=8:self.save()
    def observe(self,h,clock):
        # API reports counters, not per-object identities. Do not invent an identity.
        diff=np.asarray(h)-np.asarray(self.last);self.last=tuple(h)
        if self.last_clock is not None and clock<self.last_clock-150:self.pending.clear()
        self.last_clock=clock
        if np.any(diff<0):return
        n=int(diff.sum())
        if n==0:return
        # A judgement may be late (miss window, slider end or API polling delay).
        # If two objects could explain this counter update, skip rather than guess.
        lo=bisect_left(self.ends,(clock-320,-1));hi=bisect_right(self.ends,(clock+170,len(self.objects)))
        candidates=[i for _,i in self.ends[lo:hi] if i not in self.consumed]
        if n==1 and len(candidates)==1:
            i=candidates[0];z=self.pending.get(i);self.consumed.add(i)
            if z and z['used']:
                j=int(np.argmax(diff));self.update(z,[1.,.25,-.15,-1.][j],['300','100','50','MISS'][j]);self.pending.pop(i,None);return
        if self.lab:self.lab.unmatched+=n
        if self.learn:self.state['skipped']+=n;self.dirty+=1
        # Retire only expired decisions. Never label other objects with a guessed reward.
        for i in list(self.pending):
            if self.objects[i]['end']<clock-320:
                self.pending.pop(i,None);self.consumed.add(i)
                if self.brain:self.brain.trials.pop(i,None)
        if self.dirty>=8:self.save()
    def save(self):
        if self.learn and self.dirty:atomic_json(self.path,self.state);self.dirty=0
        if self.brain:self.brain.save()
    def telemetry(self):
        types={k:{'updates':v['n'],'mean_reward':round(v['score_sum']/max(v['n'],1),3),'parameters':parameters(k,v['mean'])} for k,v in self.state['types'].items()}
        return {'learning_updates':self.state['updates'],'learning_skipped':self.state['skipped'],'learning_types':types,'learning_recent':self.state['recent'][-1:],**(self.brain.extra() if self.brain else {}),**(self.lab.telemetry() if self.lab else {})}


class Lab:
    def __init__(self,args,policy,brain,path=LAB_FILE,best_dir=BEST_DIR):
        self.args=args;self.policy=policy;self.brain=brain;self.path=path;self.best_dir=best_dir
        self.data=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'maps':{},'errors':[],'types':{}}
        for k in BOUNDS:self.data['types'].setdefault(k,{'300':0,'100':0,'50':0,'MISS':0,'early':0,'late':0,'on_time':0,'offset_sum':0.,'timed':0})
        self.phase='idle';self.key=None;self.unmatched=0;self.offsets=deque(maxlen=120);self.frame_ms=deque(maxlen=180);self.decision_ms=deque(maxlen=180);self.actions={};self.last_update=0.;self.vision_ms=deque(maxlen=180);self.capture_ms=deque(maxlen=180);self.last_event='';self.current_best=None
    def begin(self,mapkey,mods):
        # Only compare the same map, mods and neural configuration.
        config=[mapkey,mods,self.brain.tag,self.brain.mod.enabled,self.brain.mod.strength,self.args.field_scale,self.args.offset_x,self.args.offset_y,self.args.radius,self.args.vision_width,self.args.legacy_circle_timing,'v12.8-boost5-zx-hr-reaction',self.args.mouse_taps,self.args.reference_neural,self.args.inplace_core,self.args.vision_fps,self.args.vision_max_age_ms,self.args.vision_total_age_ms,self.args.tap_window_ms,self.args.full_vision,self.args.cv_threads,self.args.jump_boost,self.args.memory_ms,self.args.sync_vision,self.args.tap_hold_ms,self.args.tap_lead_ms,self.args.feed_poll_ms,self.args.slider_approach_ms,self.args.slider_follow_gain,self.args.slider_max_lead_ms]
        self.key=hashlib.sha256(json.dumps(config,sort_keys=True,default=str).encode()).hexdigest()[:24]
        rec=self.data['maps'].setdefault(self.key,{'finished':0,'best':None,'bad':0,'rollbacks':0})
        # Every Nth attempt is a frozen test, including the initial reference test.
        frozen=self.args.evaluate or rec['finished']%self.args.eval_every==0
        self.policy.save();self.phase='manual evaluation' if self.args.evaluate else 'frozen validation' if frozen else 'training'
        self.policy.learn=self.brain.learn=not frozen;self.actions={};self.current_best=rec['best'];self.last_event='';self.unmatched=0
        print('V10.3 phase:',self.phase,'| best frozen score:',self.current_best,flush=True)
    def action(self,i,kind,offset,distance=None):
        if i is None or i in self.actions:return
        if not np.isfinite(offset):return
        offset=float(offset);self.actions[i]={'offset_ms':round(offset,2),'distance_px':None if distance is None else round(float(distance),2)}
        stats=self.data['types'][kind];stats['timed']+=1;stats['offset_sum']+=offset
        stats['early' if offset < -15 else 'late' if offset > 15 else 'on_time']+=1
        self.offsets.append(offset)
    def judgement(self,z,reward,judgement):
        k=z['kind'];self.data['types'][k][judgement]+=1
        if reward<1:
            self.data['errors'].append({'map':self.key,'phase':self.phase,'object':int(z['i']),'kind':k,'context':z['ctx'],'judgement':judgement,'reward':float(reward),'action':parameters(k,z['action']),**self.actions.get(z['i'],{})})
            self.data['errors']=self.data['errors'][-500:]
    def latency(self,decision_start,frame_start=None):
        t=time.perf_counter();self.decision_ms.append((t-decision_start)*1000)
        if frame_start is not None:self.frame_ms.append((t-frame_start)*1000)
        if t-self.last_update>.5:
            self.last_update=t;(core.publish(**self.telemetry()) if DASHBOARD_ENABLED else None)
    def checkpoint(self,path):
        # Save the exact policy used during a frozen attempt, plus all edge multipliers.
        policy={k:{'mean':v['mean'],'contexts':{c:x['offset'] for c,x in v['contexts'].items()},'baseline':v['baseline']} for k,v in self.policy.state['types'].items()}
        core.atomic_npz(path,gains=self.brain.gains,baseline=self.brain.base,kind_base=np.array(list(self.brain.kind_base.values())),policy_json=np.array(json.dumps(policy)),tag=np.array(self.brain.tag))
    def restore(self,path):
        with np.load(path,allow_pickle=False) as z:
            gains=z['gains'].astype(np.float32);policy=json.loads(str(z['policy_json']));base=float(z['baseline']);kb=dict(zip(BOUNDS,map(float,z['kind_base'])))
            if str(z['tag'])!=self.brain.tag or gains.shape!=self.brain.gains.shape or not np.isfinite(gains).all():raise ValueError('Incompatible checkpoint')
        previous=self.brain.gains.copy();self.brain.gains=gains;report=self.brain.validate()
        if not report['passed']:
            self.brain.gains=previous;self.brain.reset();return False
        self.brain.report=report;self.brain.error=report['error'];self.brain.base=base;self.brain.kind_base=kb
        for k,v in self.policy.state['types'].items():
            old=policy[k];v['mean']=old['mean'];v['baseline']=old['baseline']
            for c,x in v['contexts'].items():x['offset']=old['contexts'].get(c,[0.,0.,0.])
        # Save rollback even though it followed a frozen trial. Keep lifetime counters/history.
        self.policy.learn=self.brain.learn=True;self.policy.dirty+=1;self.brain.dirty+=1;self.policy.save();self.policy.learn=self.brain.learn=False
        return True
    def finish(self,score):
        if self.args.evaluate:
            self.last_event='Manual evaluation; no checkpoint or rollback';return
        rec=self.data['maps'][self.key];rec['finished']+=1
        if self.phase=='frozen validation':
            path=self.best_dir/(self.key+'.npz');best=rec['best']
            if best is None or score>best+.002 or not path.exists():
                self.checkpoint(path);rec['best']=float(score);rec['bad']=0;self.last_event='Saved best frozen brain';print('BEST CHECKPOINT:',round(score,4),flush=True)
            elif score<best-self.args.rollback_drop:
                rec['bad']+=1;self.last_event=f'Below best: {rec["bad"]}/{self.args.rollback_patience}'
                if rec['bad']>=self.args.rollback_patience:
                    if self.restore(path):rec['rollbacks']+=1;rec['bad']=0;self.last_event='Rolled back to best frozen brain';print('ROLLBACK:',round(score,4),'->',round(best,4),flush=True)
                    else:self.last_event='Checkpoint failed motor validation; rollback refused'
            else:rec['bad']=0;self.last_event='Frozen score within tolerance'
        self.current_best=rec['best'];self.save()
    def save(self):
        if not self.args.evaluate:atomic_json(self.path,self.data)
    def telemetry(self):
        def summary(xs):
            return {'last':round(xs[-1],2),'mean':round(float(np.mean(xs)),2),'p95':round(float(np.percentile(xs,95)),2),'n':len(xs)} if xs else None
        return {'lab_phase':self.phase,'lab_best':self.current_best,'lab_event':self.last_event,'lab_lr':self.args.learning_rate,'lab_unmatched':self.unmatched,'lab_types':self.data['types'],'lab_errors':self.data['errors'][-6:],'lab_frame_ms':summary(self.frame_ms),'lab_decision_ms':summary(self.decision_ms),'lab_offset':summary(self.offsets),'vision_compute_ms':summary(self.vision_ms),'capture_ms':summary(self.capture_ms)}

class Learner:
    def __init__(self,path=FILE):
        self.path=path;self.maps=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    def get(self,key):return self.maps.setdefault(key,{'attempts':0,'history':[]})
    def finish(self,key,counts,total,failed,evaluate=False):
        s=self.get(key);a,b,c,d=counts;judged=sum(counts);acc=(a+b/3+c/6)/max(judged,1);reward=(a+b/3+c/6)/max(total,judged,1)-(.08 if failed else 0)
        s['attempts']+=1;s['history'].append({'accuracy':acc,'reward':reward,'hits':a+b+c,'misses':d,'failed':failed,'evaluate':evaluate});s['history']=s['history'][-150:];atomic_json(self.path,self.maps);return acc,reward

def counts(play):
    h=play.get('hits',{});return tuple(max(0,int(h.get(k,0) or 0)) for k in ('300','100','50','0'))

def classify(d):
    s=d.get('state',{});n=s.get('number');name=str(s.get('name','')).lower()
    if 'fail' in name:return 'fail'
    if 'result' in name or 'ranking' in name or n==7:return 'result'
    if n==2 or name in ('playing','play','gameplay'):return 'play'
    return 'other'

def normalize_mods(mods):
    if isinstance(mods, dict):
        result = set()
        for key in ('array', 'list', 'acronym', 'shortName', 'name', 'number'):
            result.update(normalize_mods(mods.get(key)))
        return sorted(result)
    if isinstance(mods, (list, tuple, set)):
        return sorted({name for item in mods for name in normalize_mods(item)})
    if isinstance(mods, int) or isinstance(mods, str) and mods.isdecimal():
        return [name for bit, name in ((8,'HD'), (16,'HR'), (64,'DT'), (512,'NC')) if int(mods) & bit]
    if not isinstance(mods, str):
        return []
    value = mods.upper().replace('HARD ROCK','HR').replace('HARDROCK','HR').replace('HIDDEN','HD').replace('NIGHTCORE','NC')
    for separator in ',+|/':
        value = value.replace(separator, ' ')
    return [token[i:i+2] for token in value.split() for i in range(0,len(token),2)]


def hidden_circle(policy, done, clock):
    for j in range(bisect_left(policy.starts, (clock-100, -1)), len(policy.starts)):
        start, index = policy.starts[j]
        if start > clock + 320:
            break
        if index in done or index in policy.consumed:
            continue
        obj = policy.objects[index]
        if obj['kind'] == 'circle':
            return index
        if obj['end'] > clock:
            break
    return None


class TimingCalibration:
    """Correct sustained timing bias in beatmap milliseconds within one attempt."""
    def __init__(self, play):
        errors = play.get('hitErrorArray')
        self.seen = len(errors) if isinstance(errors, list) else 0
        self.batch = []
        self.offset = 0.

    def observe(self, play):
        errors = play.get('hitErrorArray')
        if not isinstance(errors, list):
            return
        if len(errors) < self.seen:
            self.batch.clear()
            self.seen = 0
        if self.seen == len(errors):
            return
        for error in errors[self.seen:]:
            if isinstance(error, (float, int)) and math.isfinite(error) and abs(error) <= 150:
                self.batch.append(error)
            if len(self.batch) == 12:
                bias = float(np.median(self.batch))
                if abs(bias) > 1.5:
                    step = max(-5., min(5., bias * .6))
                    self.offset = max(-35., min(35., self.offset - step))
                self.batch.clear()
        self.seen = len(errors)


def earlier_object_pending(candidate, clock, policy, done):
    if candidate is None or clock >= candidate['t']:
        return False
    start = bisect_left(policy.starts, (clock-100, -1))
    for j in range(start, len(policy.starts)):
        _, index = policy.starts[j]
        if index >= candidate['policy_id']:
            break
        obj = policy.objects[index]
        if obj['kind'] == 'circle':
            if index not in done and index not in policy.consumed:
                return True
        elif obj['end'] > clock:
            return True
    return False


class Feed:
    def __init__(self,poll_ms=8):
        self.poll_seconds=poll_ms/1000.;self.latest=None;self.stop=False
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def run(self):
        while not self.stop:
            try:
                started = time.monotonic()
                with urllib.request.urlopen('http://127.0.0.1:24050/json/v2',timeout=.4) as r:d=json.load(r)
                received = time.monotonic()
                if isinstance(d.get('state'),dict) and isinstance(d.get('play'),dict):
                    beatmap = d.get('beatmap') or {}
                    identity = (classify(d), beatmap.get('checksum'), (beatmap.get('time') or {}).get('live'))
                    previous = self.latest
                    stamp = (started + received) / 2
                    if previous and previous[2] == identity:
                        stamp = previous[1]['_clock_stamp']
                    d['_clock_stamp'] = stamp
                    self.latest = (received, d, identity)
                else:self.latest=None
            except Exception:self.latest=None
            time.sleep(self.poll_seconds)
    def get(self):
        x=self.latest;return x[1] if x and time.monotonic()-x[0]<.65 else None

def estimate_clock(sample, fallback, speed, now=None):
    live = float(sample.get('beatmap', {}).get('time', {}).get('live', fallback))
    if now is None:
        now = time.monotonic()
    elapsed = max(0., min(.025, now - sample.get('_clock_stamp', now)))
    return live + elapsed * 1000 * speed


class Vision:
    def __init__(self,cv2,width=640,full_vision=False):self.cv=cv2;self.width=width;self.full_vision=full_vision;self.reset()
    def reset(self):
        self.prev=None;self.speed=None;self.last_hit=None;self.lastclick=0.
        self.tracks=[];self.candidates=[];self.selected=None;self.frame=None;self.actual_cursor=None;self.frame_time=0.
    def find(self,frame,px,py,win,r0,now,allow_repeat=False):
        cv=self.cv;_,left,top,w,h=win;f=min(self.width/w,1.0);scale=f*w/640;expected=r0*scale
        self.frame_time=now;self.frame=frame;self.actual_cursor=(px-left,py-top);self.selected=None;self.speed=None
        gray=cv.cvtColor(cv.resize(frame,(max(1,round(w*f)),max(1,round(h*f))),interpolation=cv.INTER_LINEAR) if f<1 else frame,cv.COLOR_BGRA2GRAY)
        gray=cv.GaussianBlur(gray,(5,5),.9);H,W=gray.shape
        # Radius is the hit circle, not the shrinking approach circle. Keep HUD margins small.
        m=max(1,int(H*.045));n=max(1,int(W*.035))
        found=cv.HoughCircles(gray[m:H-m,n:W-n],cv.HOUGH_GRADIENT,dp=1.15,minDist=max(8,expected*.85),param1=100,param2=20,minRadius=max(5,int(expected*.75)),maxRadius=max(6,int(expected*1.24)))
        angles=np.linspace(0,2*np.pi,80,endpoint=False);co=np.cos(angles);si=np.sin(angles)
        def samples(x,y,rr):
            xx=np.round(x+rr[:,None]*co).astype(int);yy=np.round(y+rr[:,None]*si).astype(int)
            valid=(xx>=0)&(xx<W)&(yy>=0)&(yy<H)
            return gray[np.clip(yy,0,H-1),np.clip(xx,0,W-1)].astype(float),valid
        candidates=[];old=[t for t in self.tracks if now-t['seen']<.30];used=set()
        for x,y,r in ([] if found is None else found[0].astype(float)):
            x+=n;y+=m;sx,sy=left+x/f,top+y/f
            if not allow_repeat and self.last_hit and now-self.lastclick<.15 and np.hypot(sx-self.last_hit[0],sy-self.last_hit[1])<expected/f*.75:continue
            # Require an actual circular edge, reject partial sliders and HUD where possible.
            ar=np.arange(max(3,r-3),r+4,1.);v,valid=samples(x,y,ar)
            edge=(np.max(v,axis=0)-np.min(v,axis=0)>22)&valid.all(axis=0)
            coverage=float(edge.mean())
            if coverage<.44:continue
            rr=np.arange(max(r+3,expected*1.06),expected*3.8,1.5) if self.full_vision else ();ring=None
            if self.full_vision and len(rr)>2:
                vv,ok=samples(x,y,rr);strength=((np.abs(vv[2:]-vv[:-2])>20)&ok[2:]&ok[:-2]).mean(axis=1)
                # Prefer coherent outer ring near the previously tracked shrinking ring.
                peaks=np.flatnonzero(strength>.42)
            else:peaks=[];strength=[]
            nearest=None;distance=expected*.45/f
            for j,t in enumerate(old):
                dd=np.hypot(sx-t['x'],sy-t['y'])
                if j not in used and dd<distance:nearest=j;distance=dd
            prev=old[nearest] if nearest is not None else None
            if nearest is not None:used.add(nearest)
            if len(peaks):
                if prev and prev['ring'] is not None:
                    predicted=prev['ring']*f-max(0,prev['speed'] or 0)*f*(now-prev['seen'])
                    idx=max(peaks,key=lambda j:float(strength[j])-.5*abs(rr[j+1]-predicted)/max(expected,1))
                else:idx=max(peaks,key=lambda j:float(strength[j]))
                ring=float(rr[idx+1]/f)
            speed=prev['speed'] if prev else None
            if prev and ring is not None and prev['ring'] is not None:
                shrink=(prev['ring']-ring)/max(now-prev['seen'],.001)
                if 10/f<shrink<1800/f:speed=shrink if speed is None else .65*speed+.35*shrink
            rad=float(r/f);tleft=float(np.clip((ring-rad)/speed,0,.8)) if ring is not None and speed else None
            track={'x':float(sx),'y':float(sy),'r':rad,'ring':ring,'speed':speed,'time':tleft,'seen':now,'confidence':coverage,'age':(prev['age']+1 if prev else 1)}
            candidates.append(track)
        self.tracks=candidates+[t for j,t in enumerate(old) if j not in used];self.candidates=candidates
        if not candidates:return None
        def priority(t):
            if t['time'] is not None:base=t['time']
            elif t['ring'] is not None:base=.45+(t['ring']/t['r']-1)*.12
            else:base=1.1
            if self.prev and np.hypot(t['x']-self.prev[0],t['y']-self.prev[1])<expected/f*.5:base-=.035
            return base+(1-t['confidence'])*.05
        t=min(candidates,key=priority);self.selected=t;self.speed=t['speed'];self.prev=(t['x'],t['y'])
        return t['x'],t['y'],t['r'],t['ring']/t['r'] if t['ring'] is not None else None,t['time'] if t['time'] is not None else .8
    def preview(self,win):
        return {'detected':len(self.candidates)}


def remembered_tracks(tracks,candidates,now,seconds):
    """Short sensory persistence; never fabricate a centre from the map."""
    if seconds<=0:return []
    out=[]
    for z in tracks:
        age=now-z['seen']
        if not 0<=age<=seconds:continue
        if any(math.hypot(z['x']-q['x'],z['y']-q['y'])<max(3.,z['r']*.28) for q in candidates):continue
        out.append(dict(z,remembered=True))
    return out

def fresh_snapshot(z,now,ready_ms,total_ms):
    acquisition=now-z['stamp'];ready=now-z['completed']
    return 0<=ready<=ready_ms/1000. and 0<=acquisition<=total_ms/1000.

class AsyncVision:
    """Paced, newest-only sensory worker. FPS counts completed captures, not display presents."""
    def __init__(self,cv,mss,width,full_vision=False,fps=90,window=None):
        self.cv=cv;self.mss=mss;self.width=width;self.full_vision=full_vision;self.period=1./fps;self.window=window
        self.cv_ready=threading.Condition();self.stop=False;self.generation=0;self.req=None;self.latest=None;self.error=''
        self.frames=0;self.completed=deque(maxlen=500);self.work=deque(maxlen=120)
        self.thread=threading.Thread(target=self.run,daemon=True,name='fly-vision')
    def start(self):self.thread.start()
    def reset(self):
        with self.cv_ready:
            self.generation+=1;self.req=None;self.latest=None;self.error='';self.completed.clear();self.work.clear();self.cv_ready.notify_all()
    def close(self):
        with self.cv_ready:self.stop=True;self.cv_ready.notify_all()
        self.thread.join(timeout=2)
    def request(self,win,px,py,r,allow_repeat):
        with self.cv_ready:
            key=(self.generation,win,r,allow_repeat)
            if self.req is not None and (self.req[0],self.req[1],self.req[4],self.req[5])!=key:self.latest=None
            self.req=(self.generation,win,px,py,r,allow_repeat,time.monotonic());self.cv_ready.notify()
            return self.latest,self.error
    def metrics(self):
        now=time.monotonic()
        with self.cv_ready:
            while self.completed and now-self.completed[0]>1.:self.completed.popleft()
            a=list(self.completed);work=list(self.work);n=self.frames
        # Count actual processing completions, over a complete one-second window when possible.
        fps=round((len(a)-1)/(a[-1]-a[0]),1) if len(a)>1 and a[-1]-a[0]>=.25 and now-a[-1]<.2 else 0.
        return dict(vision_frames=n,vision_fps=fps,vision_capacity_fps=round(1000/(sum(work)/len(work)),1) if work and sum(work)>0 else None)
    def run(self):
        v=Vision(self.cv,self.width,self.full_vision);key=None;next_frame=0.
        try:
            with (self.mss.MSS() if hasattr(self.mss,'MSS') else self.mss.mss()) as grabber:
                while True:
                    with self.cv_ready:
                        while not self.stop:
                            now=time.monotonic();req=self.req
                            if req is None or now-req[-1]>=.18:
                                next_frame=0.;self.cv_ready.wait(.05);continue
                            if now<next_frame:
                                self.cv_ready.wait(next_frame-now);continue
                            break
                        if self.stop:return
                    gen,win,px,py,r,repeat,_=req
                    if self.window is not None and self.window()!=win:
                        with self.cv_ready:
                            if self.req is req:self.req=None;self.latest=None
                        continue
                    if key!=(gen,win,r,repeat):v.reset();key=(gen,win,r,repeat)
                    _,x,y,w,h=win;start=time.perf_counter();stamp=time.monotonic()
                    next_frame=stamp+self.period
                    try:
                        frame=np.asarray(grabber.grab(dict(left=x,top=y,width=w,height=h)));capt=(time.perf_counter()-start)*1000;t=time.perf_counter()
                        target=v.find(frame,px,py,win,r,stamp,allow_repeat=repeat)
                        done=time.monotonic();result=dict(gen=gen,win=win,r=r,repeat=repeat,stamp=stamp,completed=done,frame_start=start,target=target,candidates=list(v.candidates),tracks=list(v.tracks),selected=v.selected,speed=v.speed,capture_ms=capt,vision_ms=(time.perf_counter()-t)*1000)
                        with self.cv_ready:
                            live=self.req
                            if gen==self.generation and live is not None and (live[0],live[1],live[4],live[5])==key and done-live[-1]<.18:
                                self.latest=result;self.error='';self.frames+=1;self.completed.append(done);self.work.append((done-stamp)*1000)
                    except Exception as exc:
                        with self.cv_ready:
                            if gen==self.generation:self.latest=None;self.error=str(exc)
                        next_frame=time.monotonic()+.05
        except Exception as exc:
            with self.cv_ready:self.error=str(exc)

class StopMonitor:
    def __init__(self):self.reason='idle';self.since=time.monotonic();self.last_pub=0.;self.totals={};self.events=deque(maxlen=12);self.last_frame=None
    def report(self,reason,**extra):
        now=time.monotonic()
        if reason!=self.reason:
            duration=now-self.since;self.totals[self.reason]=self.totals.get(self.reason,0.)+duration
            if duration>=.10:self.events.append({'reason':self.reason,'ms':round(duration*1000)})
            self.reason=reason;self.since=now
        if DASHBOARD_ENABLED and now-self.last_pub>=.15:
            self.last_pub=now;totals=dict(self.totals);totals[reason]=totals.get(reason,0.)+now-self.since
            (core.publish(stop_reason=reason,stop_duration_ms=round((now-self.since)*1000),stop_totals={k:round(v,2) for k,v in totals.items()},stop_events=list(self.events),**extra) if DASHBOARD_ENABLED else None)

class DashboardHandler(core.Handler):
    def do_GET(self):
        self.path=self.path.split('?',1)[0]
        return super().do_GET()

def radius_from_map(d,w,h,fallback):
    # Approximate initial pixel scale; allow explicit override for unusual skins/playfield settings.
    cs=d.get('beatmap',{}).get('stats',{}).get('cs',{})
    try:
        if isinstance(cs,dict):cs=cs.get('current',cs.get('converted',cs.get('original')))
        cs=float(cs)
        if not 0<=cs<=10:return fallback
        return (54.4-4.48*cs)*min(w/640,h/480)*640/w
    except (ValueError,TypeError):return fallback

# Slider geometry is read from the local map, not inferred from the screenshot.
def slider_curve(kind, pts, length):
    pts=np.asarray(pts,dtype=float)
    def bez(p):
        t=np.linspace(0,1,max(32,min(1024,int(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()*2)+1)))
        a=np.broadcast_to(p,(len(t),*p.shape)).copy()
        for k in range(len(p)-1,0,-1):a[:,:k]=(1-t[:,None,None])*a[:,:k]+t[:,None,None]*a[:,1:k+1]
        return a[:,0]
    if kind=='L':path=pts
    elif kind=='P' and len(pts)==3:
        a,b,c=pts;mat=2*np.array([b-a,c-a]);rhs=np.array([b@b-a@a,c@c-a@a])
        try:
            o=np.linalg.solve(mat,rhs);r=np.linalg.norm(a-o);ang=np.arctan2((pts-o)[:,1],(pts-o)[:,0]);ccw=(ang[2]-ang[0])%(2*np.pi);mid=(ang[1]-ang[0])%(2*np.pi);sweep=ccw if mid<=ccw else ccw-2*np.pi
            t=np.linspace(ang[0],ang[0]+sweep,max(32,min(4096,int(abs(sweep)*r*2)+1)));path=o+r*np.column_stack([np.cos(t),np.sin(t)])
        except np.linalg.LinAlgError:path=bez(pts)
    elif kind=='C':
        chunks=[]
        for i in range(len(pts)-1):
            a=pts[max(i-1,0)];b=pts[i];c=pts[i+1];d=pts[min(i+2,len(pts)-1)] if i+2<len(pts) else 2*c-b
            t=np.linspace(0,1,64)[:,None];chunks.append(.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t))
        path=np.concatenate(chunks)
    else:
        chunks=[];start=0
        for i in range(1,len(pts)):
            if np.array_equal(pts[i],pts[i-1]):
                if i-start>=2:chunks.append(bez(pts[start:i]))
                start=i
        if len(pts)-start>=2:chunks.append(bez(pts[start:]))
        path=np.concatenate(chunks) if chunks else pts
    dist=np.linalg.norm(np.diff(path,axis=0),axis=1);keep=np.r_[True,dist>1e-8];path=path[keep]
    if len(path)<2:return np.repeat(path[:1],2,axis=0),np.array([0.,length])
    cum=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    if length>cum[-1]:
        v=path[-1]-path[-2];path=np.vstack([path,path[-1]+v/np.linalg.norm(v)*(length-cum[-1])]);cum=np.r_[cum,length]
    elif length<cum[-1]:
        end=np.array([np.interp(length,cum,path[:,i]) for i in range(2)]);k=np.searchsorted(cum,length,side='left');path=np.vstack([path[:k],end]);cum=np.r_[cum[:k],length]
    return path,cum

def parse_sliders(text):
    section='';mult=1.4;timing=[];objects=[]
    for line in text.splitlines():
        line=line.strip()
        if not line or line.startswith('//'):continue
        if line.startswith('['):section=line;continue
        if section=='[Difficulty]' and line.startswith('SliderMultiplier:'):mult=float(line.split(':',1)[1])
        elif section=='[TimingPoints]':
            p=line.split(',');timing.append((float(p[0]),float(p[1]),len(p)<7 or p[6]=='1'))
        elif section=='[HitObjects]':
            p=line.split(',')
            if len(p)>=8 and int(p[3])&2:objects.append(p)
    timing.sort(key=lambda p:p[0]);beat=500.;sv=1.;i=0;out=[]
    for p in sorted(objects,key=lambda p:float(p[2])):
        t=float(p[2]);length=float(p[7]);slides=int(p[6]);parts=p[5].split('|');kind=parts[0]
        while i<len(timing) and timing[i][0]<=t:
            _,v,red=timing[i];i+=1
            if red and v>0:beat=v;sv=1.
            elif not red and v<0:sv=float(np.clip(-100/v,.1,10))
        if length<=0 or slides<1 or mult<=0:continue
        pts=[(float(p[0]),float(p[1]))]+[tuple(map(float,q.split(':'))) for q in parts[1:] if ':' in q]
        if len(pts)<2:continue
        path,cum=slider_curve(kind,pts,length);span=length/(100*mult*sv)*beat
        if not np.isfinite(span) or span<=0:continue
        out.append(dict(t=t,end=t+span*slides,span=span,slides=slides,length=length,path=path,cum=cum))
    return out

def slider_pos(s,clock):
    progress=float(np.clip((clock-s['t'])/s['span'],0,s['slides']));i=min(int(progress),s['slides']-1);f=progress-i
    dist=s['length']*(1-f if i%2 else f)
    return np.array([np.interp(dist,s['cum'],s['path'][:,j]) for j in range(2)])

def slider_aim_clock(s, clock, held, lead):
    # Do not aim beyond the head before the first successful key-down.
    if not held:return s['t']
    # Never anticipate across a reversal: reach the end of the current span first.
    progress=max(0.,(clock-s['t'])/s['span'])
    boundary=s['t']+(min(int(progress),s['slides']-1)+1)*s['span']
    return min(s['end'],boundary,max(s['t'],clock)+max(0.,lead))

def approach_step(step, delta, remaining_ms):
    """Keep the neural movement until it is too slow to reach the target."""
    delta = np.asarray(delta, dtype=float)
    distance = float(delta @ delta)
    if remaining_ms > 45.:
        return step
    if distance < 1e-12:
        return delta
    # Near the deadline progressively close the remaining distance.
    fraction = min(1., 4. / max(4., remaining_ms))
    progress = float(np.asarray(step) @ delta) / distance
    if progress >= fraction:
        return step
    return delta * fraction


def follow_target(slider, clock, lead, radius):
    """Limit prediction by distance along the path as well as by time."""
    path_speed = slider['length'] / slider['span']
    lookahead = min(lead, .4 * radius / path_speed)
    return slider_pos(slider, slider_aim_clock(slider, clock, True, lookahead))


def slider_motor(v,delta,gain,boost,held,follow_gain):
    if not held:return jump_motion(v,delta,gain,boost)
    # Stronger neural correction for a moving target, including small distances.
    # Keep the decoded direction; cap the step to the remaining normalized distance.
    step=np.clip(np.asarray(v,dtype=float),-1.,1.)*.35*gain*follow_gain
    remaining=float(np.linalg.norm(delta));length=float(np.linalg.norm(step))
    if length>remaining and length>0.:step*=remaining/length
    return step,follow_gain

def parse_spinners(text):
    section='';out=[]
    for line in text.splitlines():
        line=line.strip()
        if line.startswith('['):section=line;continue
        if section!='[HitObjects]' or not line or line.startswith('//'):continue
        p=line.split(',')
        try:
            if len(p)>=6 and int(p[3])&8:
                t,end=float(p[2]),float(p[5])
                if np.isfinite(t) and np.isfinite(end) and end>t:out.append({'t':t,'end':end,'center':(256.,192.)})
        except ValueError:continue
    return sorted(out,key=lambda z:z['t'])

def spinner_target(center, cursor, radius, seconds, rps, started):
    """Feedback orbit: angular target relative to actual cursor, not a fixed time path."""
    center=np.asarray(center,dtype=float);d=np.asarray(cursor,dtype=float)-center
    if not started or np.linalg.norm(d)<radius*.20:angle=0.
    else:angle=math.atan2(d[1],d[0])+float(np.clip(2*math.pi*rps*seconds,.13,.90))
    return center+radius*np.array([math.cos(angle),math.sin(angle)])

def map_objects(text,sliders,spinners):
    section='';objects=[];previous=None
    for line in text.splitlines():
        line=line.strip()
        if line.startswith('['):section=line;continue
        if section!='[HitObjects]' or not line or line.startswith('//'):continue
        p=line.split(',')
        if len(p)<5:continue
        t=float(p[2]);typ=int(p[3])
        if typ&1:objects.append({'kind':'circle','t':t,'end':t,'point':(float(p[0]),float(p[1]))})
    for k,seq in [('slider',sliders),('spinner',spinners)]:
        for obj in seq:objects.append({'kind':k,'t':obj['t'],'end':obj['end'],'ref':obj})
    objects.sort(key=lambda o:o['t'])
    for i,o in enumerate(objects):
        o['gap']=1000 if previous is None else max(0,o['t']-previous);previous=o['t']
        if 'ref' in o:o.pop('ref')['policy_id']=i
    return objects

def apply_stack_geometry(text, objects, sliders, hr):
    """Calculate modern-format stack positions once, on fresh map geometry."""
    section = ''
    settings = {}
    version = 0
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('osu file format v'):
            version = int(line.rsplit('v', 1)[1])
        elif line.startswith('['):
            section = line
        elif section in ('[Difficulty]', '[General]'):
            key, _, value = line.partition(':')
            if key in ('ApproachRate', 'OverallDifficulty', 'CircleSize', 'StackLeniency'):
                settings[key] = float(value.strip())
    if version < 6:
        return 0
    ar = settings.get('ApproachRate', settings.get('OverallDifficulty', 5.))
    cs = settings.get('CircleSize', 5.)
    if hr:
        ar, cs = min(10., 1.4*ar), min(10., 1.3*cs)
    preempt = 1200 - (ar-5)*(120 if ar < 5 else 150)
    threshold = preempt * settings.get('StackLeniency', .7)
    paths = {slider['policy_id']: slider for slider in sliders}
    starts, ends = {}, {}
    for i, obj in enumerate(objects):
        if obj['kind'] == 'circle':
            starts[i] = ends[i] = obj['point']
        elif i in paths:
            slider = paths[i]
            starts[i] = slider['path'][0]
            ends[i] = slider['path'][-1 if slider['slides'] % 2 else 0]
    heights = [0] * len(objects)
    for i in reversed(range(1, len(objects))):
        if i not in starts or heights[i]:
            continue
        circle = objects[i]['kind'] == 'circle'
        current = i
        for prev in range(i-1, -1, -1):
            if prev not in starts:
                continue
            past = objects[prev]['end' if circle else 't']
            if objects[current]['t'] - past > threshold:
                break
            if circle and prev in paths and math.dist(ends[prev], starts[current]) < 3:
                offset = heights[current] - heights[prev] + 1
                for j in range(prev+1, i+1):
                    if j in starts and math.dist(ends[prev], starts[j]) < 3:
                        heights[j] -= offset
                break
            point = starts[prev] if circle else ends[prev]
            if math.dist(point, starts[current]) < 3:
                heights[prev] = heights[current] + 1
                current = prev
    # screen() applies HR reflection later. Keep the final stack diagonal unchanged.
    unit = -(54.4 - 4.48*cs) / 10
    direction = unit * np.array([1., -1. if hr else 1.])
    for i, height in enumerate(heights):
        if height:
            shift = direction * height
            if i in paths:
                paths[i]['path'] = paths[i]['path'] + shift
            else:
                objects[i]['point'] = tuple(np.asarray(starts[i]) + shift)
    return sum(height != 0 for height in heights)


def tap_pulse(down,up,hold_ms,sleep=time.sleep,clock=time.perf_counter):
    start=clock();down()
    try:
        if hold_ms>0:sleep(hold_ms/1000.)
    finally:up()
    return (clock()-start)*1000.

class GameplayKeys:
    """Single-owner gameplay inputs. No delayed commands or cursor changes."""
    def __init__(self, send, mouse=False):
        self.send=send;self.mouse=mouse;self.next_key=0;self.held=None;self.last=None
        self.pulse_start=None;self.pulse_due=None;self.completed_pulses=deque(maxlen=120)
    def start(self):
        # A long hold replaces any preceding short pulse.
        if self.pulse_due is not None:self.release()
        if self.held is not None:raise RuntimeError('Gameplay input already held')
        k='LMB' if self.mouse else ('Z','X')[self.next_key]
        self.held=k
        self.send(k,True)
        self.last=k
        if not self.mouse:self.next_key^=1
        return k
    def release(self,clock=time.perf_counter):
        if self.held is not None:
            k=self.held;self.send(k,False);self.held=None
        if self.pulse_start is not None:self.completed_pulses.append(max(0.,(clock()-self.pulse_start)*1000.))
        self.pulse_start=None;self.pulse_due=None
    def release_hold(self):
        if self.pulse_due is None:self.release()
    def service(self,clock=time.perf_counter):
        if self.pulse_due is not None and clock()>=self.pulse_due:self.release(clock)
    def begin_pulse(self,hold_ms,clock=time.perf_counter):
        # No queued down event and no worker thread. Down happens now, after the caller's safety and aim checks.
        self.service(clock)
        if self.held is not None:return False
        self.start();self.pulse_start=clock();self.pulse_due=self.pulse_start+hold_ms/1000.
        self.service(clock);return True
    def pulse(self,hold_ms,sleep=time.sleep,clock=time.perf_counter):
        start=clock()
        try:
            self.start()
            if hold_ms>0:sleep(hold_ms/1000.)
        finally:self.release()
        return (clock()-start)*1000.

def early_tap_window(tap_at,lead,cap):
    original=float(np.clip(tap_at*250.,3.,25.))
    return (min(original,cap) if cap>=0 else original)+lead

def tap_reason(stack,i,clock,early,now,distance,radius,fresh):
    if i is None:return 'no note identity'
    if not fresh:return 'visual confirmation expired'
    if i in stack.done:return 'already tapped'
    t=stack.objects[i]['t']
    if clock<t-early:return 'too early'
    if clock>t+100:return 'too late'
    if now-stack.last_tap<.020:return 'tap interval'
    if distance>radius:return 'outside aim radius'
    return 'ready'

class StackSequence:
    """Separate overlapping circle identities by beatmap time, not image blobs.

    Only adjacent circle objects close in both space and time are eligible.
    All cursor motion is still produced by the neural decoder.
    """
    def __init__(self):self.reset([])
    def reset(self,objects):
        self.objects=objects;self.ids=set();self.done=set();self.anchor=None
        self.last_tap=-1e9;self.taps=0;self.expired=0
        for i,(a,b) in enumerate(zip(objects,objects[1:])):
            if a['kind']==b['kind']=='circle' and 0<=b['t']-a['t']<=250 and np.linalg.norm(np.asarray(a['point'])-b['point'])<=50:
                self.ids.update((i,i+1))
        self.timeline=sorted((objects[i]['t'],i) for i in self.ids)
        self.times=[t for t,_ in self.timeline]
    def select(self,clock,consumed):
        start=bisect_left(self.times,clock-115)
        for j in range(start,len(self.timeline)):
            t,i=self.timeline[j]
            if t>clock+270:break
            if i not in self.done and i not in consumed:
                # Don't steal a normal circle that immediately precedes the stack.
                if i>0:
                    prev=self.objects[i-1]
                    if prev['kind']=='circle' and i-1 not in self.ids and i-1 not in consumed and i-1 not in self.done and clock<prev['t']+35:return None
                return i
        return None
    def aim(self,i,predicted,candidates,r,now):
        o=self.objects[i];point=np.asarray(o['point'],float);predicted=np.asarray(predicted,float)
        if self.anchor is not None:
            ai,ap,xy,at=self.anchor
            if i==ai+1 and now-at<.65 and np.linalg.norm(point-ap)<=50:
                # Use the previous visually confirmed centre to resolve merged circles.
                # predicted offset cancels; nearby distinct centres retain their delta.
                predicted=xy+predicted-self.anchor_prediction
        close=[z for z in candidates if np.linalg.norm(np.array([z['x'],z['y']])-predicted)<=max(15.,r*1.15)]
        if close:
            z=min(close,key=lambda z:np.linalg.norm(np.array([z['x'],z['y']])-predicted))
            xy=np.array([z['x'],z['y']],float)
            # Keep a distinct projected centre if a merged blob is closer to the old centre.
            if self.anchor is not None and i==self.anchor[0]+1 and np.linalg.norm(point-self.anchor[1])>8 and np.linalg.norm(xy-self.anchor[2])<r*.25:
                xy=predicted
            return xy,True
        if self.anchor is not None:
            ai,ap,xy,at=self.anchor
            if (i==ai or i==ai+1) and now-at<.65 and np.linalg.norm(point-ap)<=50:
                return predicted if i!=ai else xy.copy(),False
        return None,False
    def remember(self,i,xy,projected,now):
        self.anchor=(i,np.asarray(self.objects[i]['point'],float),np.asarray(xy,float),now);self.anchor_prediction=np.asarray(projected,float)
    def can_tap(self,i,clock,early,now,distance,radius):
        t=self.objects[i]['t']
        return i not in self.done and t-early<=clock<=t+100 and now-self.last_tap>=.020 and distance<=radius
    def tapped(self,i,now):self.done.add(i);self.last_tap=now;self.taps+=1

def visible_circle(policy, done, clock, candidates, project, remembered=()):
    """Match earliest eligible circle to an observed centre. No synthetic target."""
    start=bisect_left(policy.starts,(clock-100,-1))
    for j in range(start,len(policy.starts)):
        t,i=policy.starts[j]
        if t>clock+320:break
        o=policy.objects[i]
        if i in done or i in policy.consumed:continue
        if o['kind']!='circle':
            if o['end']<=clock:continue
            return None,None
        xy=project(o['point'])
        matches=[(float(np.linalg.norm(np.asarray([z['x'],z['y']])-xy)),z) for z in candidates]
        matches=[(d,z) for d,z in matches if d<=max(12.,z['r']*1.15)]
        if matches:return i,min(matches,key=lambda m:m[0])[1]
        old=[(float(np.linalg.norm(np.asarray([z['x'],z['y']])-xy)),z) for z in remembered]
        old=[(d,z) for d,z in old if d<=max(8.,z['r']*.65)]
        if old:return i,min(old,key=lambda m:m[0])[1]
        # Do not skip a currently due note to target a future note too early.
        if t>clock-35:return None,None
    return None,None

class SliderState:
    def __init__(self):self.sliders=[];self.spinners=[];self.objects=[];self.mapkey=None;self.held=False;self.current=None;self.index=0;self.offset=np.zeros(2);self.attempted=False;self.spin_index=0;self.spin_current=None;self.spin_tick=None;self.hr=False
    def reset(self):self.index=0;self.current=None;self.attempted=False;self.offset=np.zeros(2);self.spin_index=0;self.spin_current=None;self.spin_tick=None
    def load(self,key):
        self.sliders=[];self.spinners=[];self.mapkey=None;self.reset()
        with urllib.request.urlopen('http://127.0.0.1:24050/files/beatmap/file',timeout=2) as r:raw=r.read(16*1024*1024+1)
        if len(raw)>16*1024*1024 or b'[HitObjects]' not in raw:raise ValueError('Invalid beatmap file')
        text=raw.decode('utf-8-sig');self.sliders=parse_sliders(text);self.spinners=parse_spinners(text);self.objects=map_objects(text,self.sliders,self.spinners)
        self.shifted = apply_stack_geometry(text,self.objects,self.sliders,self.hr)
        self.map_hr = self.hr
        self.mapkey=key
    def select_spinner(self,clock,lead=100):
        while self.spin_index<len(self.spinners) and clock>=self.spinners[self.spin_index]['end']:self.spin_index+=1
        if self.spin_index==len(self.spinners):return None
        s=self.spinners[self.spin_index];return s if s['t']-lead<=clock<s['end'] else None
    def select(self,clock,lead):
        while self.index<len(self.sliders) and clock>=self.sliders[self.index]['end']:self.index+=1
        if self.index==len(self.sliders):return None
        s=self.sliders[self.index];return s if s['t']-lead<=clock<s['end'] else None
    def screen(self,point,win,args):
        _,left,top,w,h=win;scale=min(w/640,h/480)*args.field_scale
        point=np.asarray(point,dtype=float)
        if self.hr:point=np.array([point[0],384.-point[1]],dtype=float)
        return np.array([left+w/2,top+h/2+8*scale])+ (point-[256,192])*scale+self.offset+[args.offset_x,args.offset_y]


class ChartPlayback:
    """Keep the cursor and key on one object until its hit or tail is registered."""
    def __init__(self, chart):
        self.objects = chart.objects
        self.sliders = {item['policy_id']: item for item in chart.sliders}
        self.index = 0
        self.tapped_at = None

    def next_target(self, chart_time, raw_time, speed):
        while self.index < len(self.objects):
            obj = self.objects[self.index]
            age = chart_time - obj['t']
            kind = obj['kind']
            if kind == 'circle':
                if self.tapped_at is not None:
                    if chart_time < self.tapped_at + 10 * speed:
                        return 'wait', None
                elif age <= 100:
                    return ('circle' if age >= 0 else 'aim'), obj['point']
            elif raw_time < obj['end']:
                if kind == 'slider':
                    point = slider_pos(self.sliders[self.index], chart_time)
                else:
                    phase = max(0., age) / 1000 * 5 * math.tau
                    point = (256 + 64*math.cos(phase), 192 + 64*math.sin(phase))
                return (kind if age >= 0 else 'aim'), point
            self.index += 1
            self.tapped_at = None
        return 'wait', None


def run(args):
    if os.name!='nt':raise RuntimeError('Windows only.')
    import ctypes as C
    from ctypes import wintypes as W
    import cv2,mss
    cv2.setNumThreads(args.cv_threads)
    u=C.windll.user32
    try:u.SetProcessDPIAware()
    except Exception:pass
    u.GetForegroundWindow.restype=W.HWND
    u.GetClientRect.argtypes=[W.HWND,C.POINTER(W.RECT)];u.ClientToScreen.argtypes=[W.HWND,C.POINTER(W.POINT)]
    u.GetWindowTextW.argtypes=[W.HWND,W.LPWSTR,C.c_int]
    def window():
        hwnd=u.GetForegroundWindow();b=C.create_unicode_buffer(512);u.GetWindowTextW(hwnd,b,len(b))
        if 'osu!' not in b.value.lower():return None
        r,o=W.RECT(),W.POINT(0,0)
        if not u.GetClientRect(hwnd,C.byref(r)) or not u.ClientToScreen(hwnd,C.byref(o)):return None
        return (hwnd,o.x,o.y,r.right,r.bottom) if r.right>=320 and r.bottom>=240 else None
    def key(k):return bool(u.GetAsyncKeyState(k)&0x8000)
    def pointer():p=W.POINT();u.GetCursorPos(C.byref(p));return p.x,p.y
    monitor=StopMonitor();worker=None
    def move(x,y,frame_start=None):
        latest=feed.get()
        if window()!=win or key(0x78) or key(0x77) or not latest or classify(latest)!='play' or str(latest.get('beatmap',{}).get('checksum') or '')!=mapkey or str(latest.get('profile',{}).get('userStatus',{}).get('name','')).lower() in ('connected','online'):
            release();monitor.report('focus / telemetry / hotkey safety');return False
        gameplay.service()
        before=pointer()
        if u.SetCursorPos(int(x),int(y)):
            motor_times.append(time.monotonic());lab.latency(decision_start,frame_start);after=pointer()
            monitor.report('moving' if after!=before else 'zero movement / at target',actual_step_px=round(math.hypot(after[0]-before[0],after[1]-before[1]),1))
            return True
        monitor.report('Windows rejected cursor movement');return False
    def click(x,y,win):
        if window()!=win or key(0x78) or key(0x77):return False
        u.SetCursorPos(int(x),int(y));u.mouse_event(2,0,0,0,0);u.mouse_event(4,0,0,0,0);return True
    slider=SliderState();stack=StackSequence()
    def send_gameplay(k,down):
        if k=='LMB':u.mouse_event(2 if down else 4,0,0,0,0)
        else:
            vk=ord(k);u.keybd_event(vk,u.MapVirtualKeyW(vk,0),0 if down else 2,0)
    gameplay=GameplayKeys(send_gameplay,args.mouse_taps)
    tap_counts={};tap_pulses=gameplay.completed_pulses;tap_pub=0.;tap_total=0
    def note_gate(reason):
        nonlocal tap_pub
        tap_counts[reason]=tap_counts.get(reason,0)+1
        now=time.monotonic()
        if DASHBOARD_ENABLED and now-tap_pub>=.2:
            tap_pub=now;(core.publish(tap_gate=reason,tap_gate_counts=dict(tap_counts),tap_sent=tap_total,tap_key=gameplay.last,input_mode="LMB" if args.mouse_taps else "Z/X",tap_pulse_ms=round(float(np.mean(tap_pulses)),2) if tap_pulses else None,tap_engine='blocking' if args.blocking_taps else 'cooperative',tap_pending=gameplay.pulse_due is not None) if DASHBOARD_ENABLED else None)
    def stack_click(x,y,win):
        nonlocal tap_total
        latest=feed.get()
        if window()!=win or key(0x78) or key(0x77) or not latest or classify(latest)!='play' or str(latest.get('beatmap',{}).get('checksum') or '')!=mapkey or str(latest.get('profile',{}).get('userStatus',{}).get('name','')).lower() in ('connected','online'):return False
        # The pointer already moved through the neural motor. Never snap to a target here.
        if args.blocking_taps:
            elapsed=gameplay.pulse(args.tap_hold_ms);tap_pulses.append(elapsed)
        elif not gameplay.begin_pulse(args.tap_hold_ms):
            note_gate('previous pulse still held');return False
        tap_total+=1;note_gate('pulse sent');return True
    def release():
        gameplay.release();slider.held=False
    def release_hold():
        gameplay.release_hold();slider.held=False
    def retry_key(win):
        if window()!=win:return
        u.keybd_event(0x11,0,0,0);u.keybd_event(0x52,0,0,0)
        try:
            until=time.monotonic()+1.2
            while time.monotonic()<until and window()==win and not key(0x78) and not key(0x77):time.sleep(.025)
        finally:u.keybd_event(0x52,0,2,0);u.keybd_event(0x11,0,2,0)
    if DASHBOARD_ENABLED:
        core.HTML=core.HTML.replace('Точность тренировки','Точность osu!').replace('В live-режиме оценки попаданий недоступны: счёт относится к локальному тренажёру.','Показатели получены из локального API tosu. Обучаются отдельные синаптические коэффициенты и параметры контроллера. История относится к выбранной карте.').replace('История обучения · точность по эпизодам','История настоящих попыток · точность')
        core.HTML=core.HTML.replace('<canvas id="field" width="640" height="400"></canvas>','<pre id="visionInfo" style="white-space:pre-wrap;line-height:1.6">Ожидание зрения</pre>')
        core.HTML=core.HTML.replace('Игровое поле / телеметрия','V12.8 Boost5 ZX HR · headless dashboard option · Зрение мухи (без видеотрансляции)')
        a=core.HTML.index('function draw(){');b=core.HTML.index("let [b,bw,bh]=context('brain');",a)
        core.HTML=core.HTML[:a]+'function draw(){'+core.HTML[b:]
        core.HTML=core.HTML.replace('setTimeout(refresh,150)','setTimeout(refresh,600)')
        core.HTML=core.HTML.replace('data=await r.json();',r"""data=await r.json();txt('visionInfo',`Обработано кадров: ${data.vision_frames??0} | FPS зрения: ${data.vision_fps??'—'} / цель ${data.vision_target_fps??90}
Кадров получено игровым циклом/с: ${data.vision_consumed_fps??'—'} | Команд движения/с: ${data.motor_command_hz??'—'}
Захват + обработка (теоретический FPS): ${data.vision_capacity_fps??'—'}
Возраст последнего кадра на момент решения: ${data.vision_age_ms??'—'} мс
Ширина: ${data.vision_width??'—'} px | Режим: ${data.vision_mode??'—'}
Слайдер (последний замер): головка ${data.slider_head_error_px??'—'} px | шар ${data.slider_track_error_px??'—'} px | упреждение ${data.slider_lead_ms??'—'} мс | клавиша ${data.slider_key??'—'}
Клики: ${data.tap_engine??'—'} | Пустые пересчёты мозга/с (лимит): ${data.idle_brain_hz??'—'}
Видеопоток отключён; нейронная телеметрия сохранена.`);""")
        core.HTML=core.HTML.replace('<footer>', '<section class="panel wide"><h2>Мозг · V10</h2><pre id="brainStats" style="white-space:pre-wrap;line-height:1.6"></pre><h2>Обучение в игре · V10</h2><div class="legend"><b id="updates">Обновления: 0</b><small id="skipped">Пропущено: 0</small></div><pre id="policyView" style="white-space:pre-wrap;line-height:1.6">Ожидание оценок</pre><small id="lastUpdate"></small></section><footer>')
        core.HTML=core.HTML.replace("txt('status',data.status||'—');", "txt('status',data.status||'—');txt('brainStats',`Режим: ${data.brain_mode??'—'} | Связи: ${data.brain_edges??0}\\nПластичные связи: ${data.plastic_edges??0} | Изменены: ${data.changed_edges??0}\\nОбновления синапсов: ${data.synaptic_updates??0} | Расчёт: ${data.brain_ms??0} ms | Шаги: ${data.brain_steps??0}\\n12 наибольших по модулю изменений весов: ${(data.synaptic_gains||[]).map(v=>v.toFixed(4)).join('  ')}\nRMS: ${(data.synaptic_rms??0).toFixed(5)} | Последний шаг: ${(data.synaptic_change??0).toFixed(6)}\nДопуск: ${data.validation?.passed?'PASS':'FAIL'} | Цели: ${data.validation?.closed_loop_hits??0}/8 | Ошибка: ${(data.decoder_error??0).toFixed(4)}`);txt('updates','Обновления политики: '+(data.learning_updates??0));txt('skipped','Неоднозначные оценки: '+(data.learning_skipped??0));txt('policyView',Object.entries(data.learning_types||{}).map(([k,v])=>k+' | '+v.updates+' обновлений | reward '+v.mean_reward+' | '+JSON.stringify(v.parameters)).join('\\n'));let last=(data.learning_recent||[])[0];txt('lastUpdate',last?last.type+' · '+last.judgement+' · reward '+last.reward+' · '+JSON.stringify(last.before)+' → '+JSON.stringify(last.after):'Ещё нет подтверждённых обновлений');")
        core.HTML=core.HTML.replace('<footer>','<section class="panel wide"><h2>V10.3 · контроль обучения</h2><pre id="labStats" style="white-space:pre-wrap;line-height:1.6"></pre><h2>Оценка тайминга нажатий · относительно карты</h2><pre id="labTiming" style="white-space:pre-wrap;line-height:1.6"></pre><h2>Память ошибок · последние события</h2><pre id="labErrors" style="white-space:pre-wrap;line-height:1.5"></pre><h2>Реальные изменения весов · pre → post</h2><pre id="labEdges" style="white-space:pre-wrap;line-height:1.5"></pre></section><footer>')
        core.HTML=core.HTML.replace("txt('ep',data.episodes??'—');", r"""txt('ep',data.episodes??'—');let fmt=x=>x?`${x.last} ms (avg ${x.mean}, p95 ${x.p95}, n=${x.n})`:'—';txt('labStats',`Фаза: ${data.lab_phase??'—'} | LR: ${data.lab_lr??'—'} | Лучший контрольный reward: ${data.lab_best??'—'}
${data.lab_event??''}
Кадр → вызов движения: ${fmt(data.lab_frame_ms)}
Цикл решения → движение: ${fmt(data.lab_decision_ms)}
Неразмеченные события текущей попытки: ${data.lab_unmatched??0}`);txt('labTiming',Object.entries(data.lab_types||{}).map(([k,v])=>`${k}: 300=${v['300']} 100=${v['100']} 50=${v['50']} MISS=${v.MISS} | ранние ${v.early} / ±15мс ${v.on_time} / поздние ${v.late} | среднее ${v.timed?(v.offset_sum/v.timed).toFixed(1):'—'} мс`).join('\n'));txt('labErrors',(data.lab_errors||[]).map(e=>`${e.kind} #${e.object} ${e.judgement} | ${e.offset_ms??'—'} ms | reward ${e.reward} | ${JSON.stringify(e.action)}`).join('\n'));txt('labEdges',(data.edge_details||[]).map(e=>`${e.pre} → ${e.post}: ${e.base.toExponential(3)} → ${e.weight.toExponential(3)} (Δ ${e.delta.toExponential(3)})`).join('\n')||'Нет измеримых изменений');""")
        core.HTML=core.HTML.replace('<footer>','<section class="panel wide"><h2>V11.2 · Internal neural state</h2><p>Predicted transmitter groups; experimental slow activity fields, not emotions.</p><pre id="modStats" style="white-space:pre-wrap;line-height:1.6"></pre><canvas id="modChart" width="1000" height="200"></canvas><small>Activity and local field mean (0–1). Time axis: simulation ticks; pauses freeze dynamics.</small><canvas id="satChart" width="1000" height="130"></canvas><small>Motor decoder saturation (fraction of last 128 commands with any raw axis ≥ 1 in magnitude)</small></section><footer>')
        core.HTML=core.HTML.replace('async function refresh()', 'let modHist=[],satHist=[],lastModTick=-1;function drawMod(){let m=data.mod_populations||{};let tick=data.mod_ticks??0;if(tick!==lastModTick){if(tick<lastModTick){modHist=[];satHist=[];}satHist.push(data.motor_saturation??0);if(satHist.length>180)satHist.shift();lastModTick=tick;modHist.push(Object.values(m).map(v=>v.slow_field));if(modHist.length>180)modHist.shift()}let [g,w,h]=context("modChart");g.clearRect(0,0,w,h);["#e6aa55","#af8afc","#54d7b8"].forEach((color,j)=>{g.strokeStyle=color;g.beginPath();modHist.forEach((a,i)=>{let x=10+i*(w-20)/Math.max(1,modHist.length-1),y=h-10-(h-20)*(a[j]||0);i?g.lineTo(x,y):g.moveTo(x,y)});g.stroke();g.fillStyle=color;g.fillText(Object.keys(m)[j]||"",15+j*150,15)});let [sg,sw,sh]=context("satChart");sg.clearRect(0,0,sw,sh);sg.strokeStyle="#ff9570";sg.beginPath();satHist.forEach((v,i)=>{let x=10+i*(sw-20)/Math.max(1,satHist.length-1),y=sh-10-(sh-20)*v;i?sg.lineTo(x,y):sg.moveTo(x,y)});sg.stroke();sg.fillStyle="#ff9570";sg.fillText("Motor saturation: "+((data.motor_saturation??0)*100).toFixed(1)+"% | raw peak: "+(data.motor_raw_peak??0).toFixed(3),15,15);txt("modStats",Object.entries(m).map(([k,v])=>`${k}: neurons ${v.neurons} | targets ${v.targets} | activity ${v.activity.toFixed(5)} | slow field ${v.slow_field.toFixed(5)}`).join("\\n")+`\\nFeedback inputs: ${data.mod_feedback??0} | max local gain: ${(data.mod_gain_max??1).toFixed(4)} | ${data.mod_enabled?"enabled":"ablation"}`)}async function refresh()').replace('draw()}catch(e)','draw();drawMod()}catch(e)')
        core.HTML=core.HTML.replace('<footer>','<section class="panel wide"><h2>V11.5 · Задержка игрового цикла</h2><pre id="reactionStats"></pre><small>p95 за последние 180 измерений, без задержки монитора/игрового движка.</small></section><footer>')
        core.HTML=core.HTML.replace("txt('status',data.status||'—');", "txt('status',data.status||'—');txt('reactionStats',`Захват: ${data.capture_ms?.p95??'—'} мс | Зрение: ${data.vision_compute_ms?.p95??'—'} мс | Мозг (${data.neural_core??'—'}): ${data.brain_ms??'—'} мс | Кадр → движение: ${data.lab_frame_ms?.p95??'—'} мс | Цикл решения: ${data.lab_decision_ms?.p95??'—'} мс | Jump: ×${data.jump_factor??1} / limit ×${data.jump_boost??1} | Step: ${data.jump_step_px??'—'} px`);")
        core.HTML=core.HTML.replace('<footer>','<section class="panel wide"><h2>V11.6 · Anti-Stuck</h2><pre id="stopStats"></pre><small>Причина остановки и время в каждом состоянии. Память только для наведения; клик требует свежего подтверждения (кроме прежнего режима стеков с визуальным якорем).</small></section><footer>')
        core.HTML=core.HTML.replace("txt('status',data.status||'—');", r"""txt('status',data.status||'—');txt('stopStats',`Причина: ${data.stop_reason??'—'} · ${data.stop_duration_ms??0} мс
Возраст кадра: ${data.vision_age_ms??'—'} мс | Цели: ${data.fresh_targets??0} | Память: ${data.memory_targets??0}
Источник: ${data.aim_source??'—'} | Движение: ${data.actual_step_px??'—'} px
Зрение: ${data.vision_worker_error??'—'}
${Object.entries(data.stop_totals||{}).map(([k,v])=>k+': '+v+' s').join(' | ')}
${(data.stop_events||[]).map(e=>e.reason+' '+e.ms+' ms').join(' / ')}`);""")
        core.HTML=core.HTML.replace('<footer>','<section class="panel wide"><h2>V12.6 · Нажатия Z/X</h2><pre id="tapStats"></pre><small>Счётчики проверок (не промахов). Отправка импульса не означает подтверждение попадания игрой.</small></section><footer>')
        core.HTML=core.HTML.replace("txt('status',data.status||'—');", r"""txt('status',data.status||'—');txt('tapStats',`Ввод: ${data.input_mode??'—'} | Клавиша: ${data.tap_key??'—'} | Последняя проверка: ${data.tap_gate??'—'} | Импульсов: ${data.tap_sent??0} | Средняя длительность: ${data.tap_pulse_ms??'—'} мс\n${Object.entries(data.tap_gate_counts||{}).map(([k,v])=>k+': '+v).join(' | ')}`);""")
        core.Handler=DashboardHandler
    server=core.dashboard(args.port,args.no_browser) if DASHBOARD_ENABLED else None
    if server is None:print("Dashboard OFF (headless); local tosu and saved learning remain active.",flush=True)
    feed=Feed(args.feed_poll_ms)
    try:
        brain=FullBrain(args);learner=Learner();policy=Policy(learn=not args.evaluate);policy.brain=brain;policy.lr=args.learning_rate;lab=Lab(args,policy,brain);policy.lab=lab;vision=Vision(cv2,args.vision_width,args.full_vision or args.legacy_circle_timing)
        if not np.isfinite(brain.error):raise RuntimeError('Nonfinite neural calibration error.')
        if not brain.ready:raise RuntimeError('V11.2 movement / feedback validation FAILED. No mouse control. Try lower --feedback-scale or --mod-strength, or --no-modulation and benchmark first.')
        requested_boost=args.jump_boost
        if requested_boost>1.:
            jump_report=brain.jump_test(requested_boost)
            print('V11.5 jump validation:',json.dumps(jump_report),flush=True)
            if not jump_report['passed'] and brain._fast_enabled:
                print('Fast core jump gate failed; testing reference core.',flush=True)
                brain._fast_enabled=False;brain._frozen_W=None;brain._frozen_owner=None
                brain.report=brain.validate();brain.error=brain.report['error'];brain.ready=brain.report['passed']
                if not brain.ready:raise RuntimeError('Reference core failed movement validation.')
                jump_report=brain.jump_test(requested_boost)
            if not jump_report['passed']:
                args.jump_boost=1.
                print('Jump validation failed; using original motor speed.',flush=True)
            (core.publish(jump_validation=jump_report,jump_boost=args.jump_boost) if DASHBOARD_ENABLED else None)
        else:(core.publish(jump_boost=1.) if DASHBOARD_ENABLED else None)
        if not args.chart_playback and not args.sync_vision and not args.legacy_circle_timing:
            worker=AsyncVision(cv2,mss,args.vision_width,args.full_vision,args.vision_fps,window);worker.start()
        last_idle_step=-1e9;last_head_scan=-1e9;last_snapshot=None;memory=[];vision_capture=None;frame_times=deque(maxlen=240);frame_count=0;vision_pub=0.;motor_times=deque(maxlen=500);worker_pub=0.
        def reset_vision():
            nonlocal last_snapshot,memory,vision_capture
            vision.reset();last_snapshot=None;memory=[];vision_capture=None;frame_times.clear();motor_times.clear()
            (core.publish(vision_fps=0,vision_consumed_fps=0,motor_command_hz=0,vision_age_ms=None,fresh_targets=0,memory_targets=0) if DASHBOARD_ENABLED else None)
            if worker:worker.reset()
        armed=False;old8=old6=False;active=None;locked=None;attempt=None;waiting=None;lastpub=0.;lastclock=None;clock_changed=time.monotonic();result_seen=None
        (core.publish(input_mode='LMB' if args.mouse_taps else 'Z/X',mode='V12.8 EVALUATE' if args.evaluate else 'V12.8 OFFLINE RL',status='F8 to start · F9 stop',history=[],episodes=0,vision_target_fps=args.vision_fps,tap_engine='blocking' if args.blocking_taps else 'cooperative',idle_brain_hz=args.idle_brain_hz,**policy.telemetry()) if DASHBOARD_ENABLED else None)
        print(f'V12.8 Boost5 ZX HR · headless dashboard option · {"frozen CSR" if brain._fast_enabled else "reference"} · No video · vision target {args.vision_fps} FPS (not guaranteed) · '+('synchronous comparison' if worker is None else 'paced asynchronous, newest only')+' · OFFLINE ONLY. F8 start/pause, F9 stop. F6: teach retry button when failed/results.',flush=True)
        with (mss.MSS() if hasattr(mss,"MSS") else mss.mss()) as sct:
            def snap(win):
                _,x,y,w,h=win;t0=time.perf_counter();frame=np.asarray(sct.grab(dict(left=x,top=y,width=w,height=h)));lab.capture_ms.append((time.perf_counter()-t0)*1000);return frame
            def detect(win,px,py,r,now,allow_repeat=False):
                nonlocal last_snapshot,memory,vision_capture,frame_count,vision_pub
                new_frame=False
                if worker is None:
                    vision_capture=time.perf_counter();stamp=time.monotonic();frame=snap(win);t0=time.perf_counter()
                    target=vision.find(frame,px,py,win,r,stamp,allow_repeat=allow_repeat)
                    lab.vision_ms.append((time.perf_counter()-t0)*1000);error='';new_frame=True
                else:
                    z,error=worker.request(win,px,py,r,allow_repeat);target=None
                    vision.candidates=[];vision.tracks=[];vision.selected=None;vision.speed=None;vision_capture=None;vision.frame_time=0.
                    if z and z['win']==win and z['r']==r and z['repeat']==allow_repeat:
                        age=time.monotonic()-z['stamp']
                        if z is not last_snapshot:
                            lab.capture_ms.append(z['capture_ms']);lab.vision_ms.append(z['vision_ms']);last_snapshot=z;new_frame=True
                        fresh=fresh_snapshot(z,time.monotonic(),args.vision_max_age_ms,args.vision_total_age_ms)
                        if fresh or age<=args.memory_ms/1000.:vision.tracks=list(z['tracks']);vision.frame_time=z['stamp']
                        if fresh:
                            vision.candidates=list(z['candidates']);vision.selected=z['selected'];vision.speed=z['speed'];target=z['target'];vision_capture=z['frame_start']
                now=time.monotonic();memory=remembered_tracks(vision.tracks,vision.candidates,now,args.memory_ms/1000)
                if new_frame:
                    frame_count+=1;frame_times.append(now)
                while frame_times and now-frame_times[0]>1.:frame_times.popleft()
                if DASHBOARD_ENABLED and now-vision_pub>=.5:
                    vision_pub=now
                    fps=round((len(frame_times)-1)/max(.001,frame_times[-1]-frame_times[0]),1) if len(frame_times)>1 else None
                    work=(float(np.mean(lab.capture_ms))+float(np.mean(lab.vision_ms))) if lab.capture_ms and lab.vision_ms else 0.
                    stats=worker.metrics() if worker else dict(vision_frames=frame_count,vision_fps=fps,vision_capacity_fps=round(1000/work,1) if work>0 else None)
                    (core.publish(**stats,vision_consumed_fps=fps,vision_width=args.vision_width,vision_mode=('sync' if worker is None else 'async')+(' / full ring' if args.full_vision or args.legacy_circle_timing else ' / fast circles'),vision_age_ms=round((now-vision.frame_time)*1000,1) if vision.frame_time else None,fresh_targets=len(vision.candidates),memory_targets=len(memory),vision_worker_error=error or None) if DASHBOARD_ENABLED else None)
                    if time.perf_counter()-lab.last_update>=.5:
                        lab.last_update=time.perf_counter();(core.publish(**lab.telemetry()) if DASHBOARD_ENABLED else None)
                return target
            def retry_button(kind,win,teach=False):
                _,x,y,w,h=win;frame=snap(win);meta=DIR/(kind+'_retry.json');img=DIR/(kind+'_retry.png')
                if teach:
                    px,py=pointer();rx,ry=px-x,py-y
                    if not(25<=rx<w-25 and 25<=ry<h-25):return False
                    patch=frame[ry-20:ry+20,rx-20:rx+20,:3].copy();cv2.imwrite(str(img),patch);atomic_json(meta,{'x':rx,'y':ry,'w':w,'h':h});return click(px,py,win)
                if not meta.exists() or not img.exists():return False
                m=json.loads(meta.read_text());patch=cv2.imread(str(img));rx,ry=m['x'],m['y']
                if (w,h)!=(m['w'],m['h']) or patch is None:return False
                area=frame[max(0,ry-35):min(h,ry+35),max(0,rx-35):min(w,rx+35),:3].copy()
                if area.shape[0]<40 or area.shape[1]<40:return False
                _,v,_,loc=cv2.minMaxLoc(cv2.matchTemplate(area,patch,cv2.TM_CCOEFF_NORMED))
                if v<.70:return False
                return click(x+max(0,rx-35)+loc[0]+20,y+max(0,ry-35)+loc[1]+20,win)
            while not key(0x78):
                gameplay.service()
                now=time.monotonic();f8=key(0x77);f6=key(0x75);toggle=f8 and not old8;teach=f6 and not old6;old8=f8;old6=f6
                win=window();d=feed.get()
                if toggle:
                    release();slider.reset();policy.save()
                    armed=not armed;attempt=None;waiting=None;active=None;locked=None;reset_vision();lastclock=None;clock_changed=now;result_seen=None
                    (core.publish(status='Waiting for gameplay' if armed else 'Paused · F8',screen=None) if DASHBOARD_ENABLED else None);print('ARMED' if armed else 'PAUSED',flush=True)
                    time.sleep(.1);continue
                if not armed:monitor.report('paused / F8');(core.publish(vision_fps=0,vision_consumed_fps=0,motor_command_hz=0) if DASHBOARD_ENABLED else None);time.sleep(.025);continue
                if win is None or d is None:
                    monitor.report('no osu! focus' if win is None else 'tosu unavailable');release();reset_vision()
                    policy.save();armed=False;attempt=None;waiting=None;(core.publish(status='Paused · focus osu! / start tosu · F8') if DASHBOARD_ENABLED else None);print('Paused: no osu! focus or tosu data. F8 to resume.',flush=True);continue
                # Refuse if telemetry explicitly reports online connection or non-standard mode.
                profile=d.get('profile',{});online=str(profile.get('userStatus',{}).get('name','')).lower()
                if online in ('connected','online'):
                    release()
                    armed=False;attempt=None;(core.publish(status='Log out of osu! · F8') if DASHBOARD_ENABLED else None);print('Log out of osu! first.',flush=True);continue
                kind=classify(d);bm=d.get('beatmap',{});tim=bm.get('time',{});clock=float(tim.get('live',0) or 0);total=int(bm.get('stats',{}).get('objects',{}).get('total',0) or 0)
                play=d.get('play',{});h=counts(play);mapkey=str(bm.get('checksum') or '')
                raw_mods = play.get('mods') or bm.get('mods') or {}
                mods = set(normalize_mods(raw_mods))
                mods.update(name for name, enabled in [('HR', args.force_hr), ('HD', args.force_hd), ('NC', args.force_nc)] if enabled)
                hidden = 'HD' in mods
                hr_mode = slider.hr = 'HR' in mods
                speed = 1.5 if mods.intersection({'NC', 'DT'}) else 1.
                if isinstance(raw_mods, dict) and not args.force_nc:
                    rate = raw_mods.get('rate')
                    if isinstance(rate, (float, int)) and 0.1 <= rate <= 4:
                        speed = rate
                if clock!=lastclock:lastclock=clock;clock_changed=now
                health=play.get('healthBar',{}).get('normal');hp_zero=isinstance(health,(int,float)) and health<=.001
                if kind=='play' and hp_zero and sum(h)>0 and now-clock_changed>1.4:kind='fail'
                if kind=='result':
                    if result_seen is None:result_seen=now
                else:result_seen=None
                if kind in ('result','fail'):
                    monitor.report('results / retry');release();(core.publish(vision_fps=0,vision_consumed_fps=0,motor_command_hz=0) if DASHBOARD_ENABLED else None)
                    if attempt and (kind=='fail' or now-result_seen>.65):
                        final=counts(d.get('resultsScreen',{})) if kind=='result' else h
                        if sum(final)<sum(attempt['h']):final=attempt['h']
                        if sum(final):
                            if kind=='fail':policy.observe(final,clock)
                            elif sum(final)>sum(policy.last) and policy.learn:
                                policy.state['skipped']+=sum(final)-sum(policy.last);policy.dirty+=1
                            policy.save();acc,reward=learner.finish(locked,final,attempt['total'],kind=='fail',not policy.learn);lab.finish(reward);hist=learner.get(locked)['history'];n=learner.get(locked)['attempts']
                            official = d.get('resultsScreen', {}).get('accuracy') if kind == 'result' else None
                            score = official if isinstance(official,(int,float)) and 0 < official <= 100 else acc*100
                            if kind == 'result':
                                slider_stats = {k:v for k,v in d.get('resultsScreen',{}).get('hits',{}).items() if 'slider' in k.lower() or 'tick' in k.lower()}
                            else:
                                slider_stats = {}
                            heads = len(attempt['heads'])
                            recovered = len(attempt['recoveries'])
                            circles = [i for i,o in enumerate(slider.objects) if o['kind']=='circle' and (kind=='result' or o['t']<=attempt['clock'])]
                            unsent = sum(i not in stack.done for i in circles) if hidden or not args.legacy_circle_timing else 'n/a'
                            stats = dict(attempt.get('slider_stats', {}))
                            stats.update(slider_stats)
                            print(f"Attempt {n} | {kind} | ACC {score:.3f}% | counts-only {acc:.3%} {final} | head keydowns {heads}/{len(slider.sliders)} | circles without tap {unsent}/{len(circles)} | late holds {recovered} | slider stats {stats} | correction {calibration.offset:+.1f} map ms",flush=True)
                            (core.publish(episodes=n,accuracy=acc,reward=reward,history=[z['accuracy'] for z in hist],hits=sum(final[:3]),misses=final[3],target=None,click=False,**policy.telemetry()) if DASHBOARD_ENABLED else None)
                        attempt=None;waiting=None
                    if attempt:time.sleep(.05);continue
                    if teach:
                        if retry_button(kind,win,True):waiting=now;(core.publish(status='Retry button learned · restarting') if DASHBOARD_ENABLED else None);print('Retry button learned:',kind,flush=True)
                    elif waiting is None:
                        (core.publish(status='Retrying map…') if DASHBOARD_ENABLED else None);ok=retry_button(kind,win)
                        if not ok:retry_key(win)
                        waiting=time.monotonic()
                    elif now-waiting>6:
                        (core.publish(status='Hover Retry button and press F6') if DASHBOARD_ENABLED else None);
                    time.sleep(.045);continue
                if kind!='play':
                    monitor.report('waiting for gameplay');release();(core.publish(vision_fps=0,vision_consumed_fps=0,motor_command_hz=0) if DASHBOARD_ENABLED else None)
                    (core.publish(status='Waiting for osu!standard gameplay') if DASHBOARD_ENABLED else None);time.sleep(.05);continue
                if waiting is not None:
                    # Confirm a genuine reset before starting a new attempt.
                    if sum(h)>0 or (tim.get('firstObject') is not None and clock>float(tim['firstObject'])+2000):
                        if now-waiting<8:time.sleep(.05);continue
                        armed=False;(core.publish(status='Retry not confirmed · F8') if DASHBOARD_ENABLED else None);continue
                    waiting=None;reset_vision();lastclock=clock;clock_changed=now
                if int(play.get('mode',{}).get('number',-1))!=0 or not mapkey or total<1:
                    release();(core.publish(status='Waiting for standard map metadata') if DASHBOARD_ENABLED else None);time.sleep(.05);continue
                if locked is not None and mapkey!=locked:
                    release()
                    armed=False;attempt=None;(core.publish(status='Map changed · F8') if DASHBOARD_ENABLED else None);continue
                if attempt is None:
                    if sum(h)>0:(core.publish(status='Restart map to begin a fresh attempt') if DASHBOARD_ENABLED else None);time.sleep(.05);continue
                    release();slider.reset()
                    if slider.mapkey!=mapkey or slider.map_hr!=slider.hr:
                        try:
                            slider.load(mapkey);print(f'Loaded {len(slider.sliders)} sliders and {len(slider.spinners)} spinners from local map',flush=True)
                        except Exception as e:
                            armed=False;(core.publish(status='Cannot read beatmap · check tosu · F8') if DASHBOARD_ENABLED else None);print('Slider map load failed:',e,flush=True);continue
                    playback = ChartPlayback(slider) if args.chart_playback else None
                    calibration = TimingCalibration(play)
                    locked=mapkey;attempt={'total':total,'h':h,'clock':clock,'heads':set(),'recoveries':set()};reset_vision();policy.reset(slider.objects);lab.begin(mapkey,sorted(mods));stack.reset(slider.objects);print(f"Nearby circles: {len(stack.ids)} | Stack offsets: {slider.shifted} | Mods: {'+'.join(sorted(mods)) or 'NM'} | {speed:g}x",flush=True);s=learner.get(locked);hist=s['history'];(core.publish(episodes=s['attempts'],history=[z['accuracy'] for z in hist],accuracy=None,reward=None,hits=0,misses=0,hardrock=hr_mode,**policy.telemetry()) if DASHBOARD_ENABLED else None)
                    print('V10 policy: shared memory; updates:',policy.state['updates'],flush=True)
                if clock < attempt['clock'] - 150 and (sum(h) == 0 or sum(h) < sum(attempt['h'])):
                    # Confirm a restart using both the timeline and the hit counters.
                    release();slider.reset();attempt=None;reset_vision();continue
                calibration.observe(play)
                tap_offset = speed * args.timing_offset_ms + calibration.offset
                attempt['slider_stats'] = {k:v for k,v in play.get('hits',{}).items() if 'slider' in k.lower() or 'tick' in k.lower()}
                attempt['clock']=clock
                if sum(h) < sum(attempt['h']):
                    h = attempt['h']
                attempt['h']=h
                old_updates=policy.state['updates'];old_skipped=policy.state['skipped'];policy.observe(h,clock)
                if old_updates!=policy.state['updates'] or old_skipped!=policy.state['skipped']:
                    (core.publish(**policy.telemetry()) if DASHBOARD_ENABLED else None)
                    if old_updates!=policy.state['updates'] and policy.state['updates']%10==0:print('Policy updates:',policy.state['updates'],'skipped:',policy.state['skipped'],flush=True)
                # Do not move while clock frozen, e.g. paused menu.
                if now-clock_changed>.35:monitor.report('game clock frozen (>350 ms)');release();(core.publish(vision_fps=0,vision_consumed_fps=0,motor_command_hz=0) if DASHBOARD_ENABLED else None);time.sleep(.025);continue
                px,py=pointer();_,left,top,w,height=win;decision_start=time.perf_counter();frame_start=None
                if playback is not None:
                    previous = playback.index
                    chart_time = estimate_clock(d, clock, speed) - tap_offset
                    action, point = playback.next_target(chart_time, clock, speed)
                    if previous != playback.index:
                        release_hold()
                    if point is not None:
                        x, y = slider.screen(point, win, args)
                        if move(round(x), round(y)):
                            index = playback.index
                            if action == 'circle' and stack_click(round(x), round(y), win):
                                playback.tapped_at = chart_time
                                stack.tapped(index, time.monotonic())
                            elif action in ('spinner', 'slider') and not slider.held:
                                gameplay.start()
                                slider.held = True
                                if action == 'slider':
                                    if chart_time - playback.objects[index]['t'] > 100:
                                        attempt['recoveries'].add(index)
                                    else:
                                        attempt['heads'].add(index)
                    gameplay.service()
                    time.sleep(.001)
                    continue
                if worker:
                    worker.request(win,px,py,args.radius or radius_from_map(d,w,height,23),True)
                if DASHBOARD_ENABLED and now-worker_pub>=.5:
                    worker_pub=now
                    while motor_times and now-motor_times[0]>1.:motor_times.popleft()
                    hz=round((len(motor_times)-1)/(motor_times[-1]-motor_times[0]),1) if len(motor_times)>1 and motor_times[-1]>motor_times[0] and now-motor_times[-1]<.2 else 0.
                    (core.publish(motor_command_hz=hz,**(worker.metrics() if worker else {})) if DASHBOARD_ENABLED else None)
                # Spinners own the mouse during their map interval. Always release at the end.
                spin=slider.select_spinner(clock)
                if spin is not None and clock < spin['t'] and (slider.held or earlier_object_pending(spin, clock, policy, stack.done)):
                    spin = None
                if spin is not slider.spin_current:
                    release();slider.spin_current=spin;slider.spin_tick=None;slider.current=None
                if spin is not None:
                    gain,rps,orbit=policy.action(spin['policy_id'],'spinner')
                    center=slider.screen(spin['center'],win,args)
                    radius=orbit*min(w/640,height/480)*args.field_scale
                    radius=max(8.,min(radius,center[0]-left-3,left+w-3-center[0],center[1]-top-3,top+height-3-center[1]))
                    dt=.018 if slider.spin_tick is None else float(np.clip(now-slider.spin_tick,.006,.05));slider.spin_tick=now
                    started=clock>=spin['t'];target_xy=spinner_target(center,(px,py),radius,dt,rps,started)
                    sx,sy=target_xy;delta=np.clip([(sx-px)/(w/2),(sy-py)/(height/2)],-1,1)
                    v,rates,groups=brain.motor(*delta);change=np.clip(v,-1,1)*gain*.35
                    nx=round(float(np.clip(px+change[0]*w/2,left,left+w-1)));ny=round(float(np.clip(py+change[1]*height/2,top,top+height-1)))
                    latest=feed.get();safe=window()==win and not key(0x78) and not key(0x77) and latest and classify(latest)=='play'
                    (core.publish(aim_source='spinner geometry') if DASHBOARD_ENABLED else None)
                    if safe:
                        latest_clock=float(latest.get('beatmap',{}).get('time',{}).get('live',clock))
                        if latest_clock>=spin['end']:release()
                        else:
                            if not move(nx,ny):release();continue
                            if latest_clock>=spin['t'] and not slider.held:
                                gameplay.start();slider.held=True;lab.action(spin['policy_id'],'spinner',estimate_clock(latest,clock,speed)-spin['t'])
                    else:release()
                    if now-lastpub>.30:
                        vision.candidates=[];vision.selected=None
                        (core.publish(jump_factor=1.,status='SPINNER · '+('HOLD / ROTATE' if slider.held else 'AIM'),hits=sum(h[:3]),misses=h[3],target=[(sx-left)/w,(sy-top)/height],cursor=[(nx-left)/w,(ny-top)/height],click=slider.held,slider_hold=False,spinner_hold=slider.held,spinner_progress=float(np.clip((clock-spin['t'])/(spin['end']-spin['t']),0,1)),**brain.telemetry(rates,groups),**vision.preview(win)) if DASHBOARD_ENABLED else None);lastpub=now
                    time.sleep(.006);continue
                # Stacked circles share a visual blob, but have separate map timestamps.
                ci_stack=None if hidden else stack.select(clock,policy.consumed)
                next_slider=slider.select(clock,args.slider_approach_ms)
                if ci_stack is not None and not slider.held and (next_slider is None or stack.objects[ci_stack]['t']<next_slider['t'] and clock<next_slider['t']):
                    release_hold();o=stack.objects[ci_stack]
                    r0=args.radius or radius_from_map(d,w,height,23);r=r0*w/640
                    projected=slider.screen(o['point'],win,args)
                    frame_start=time.perf_counter();detect(win,px,py,r0,now,allow_repeat=True)
                    frame_start=vision_capture
                    target_xy,visible=stack.aim(ci_stack,projected,vision.candidates,r,time.monotonic());memory_only=False
                    if target_xy is None:
                        near=[z for z in memory if np.linalg.norm(np.asarray([z['x'],z['y']])-projected)<=max(8.,z['r']*.65)]
                        if near:
                            z=min(near,key=lambda z:np.linalg.norm(np.asarray([z['x'],z['y']])-projected));target_xy=np.asarray([z['x'],z['y']]);memory_only=True
                    if target_xy is None:
                        monitor.report('stack: no visual anchor',aim_source='none')
                        if now-lastpub>.30:
                            (core.publish(video_path=None,status=f'STACK · waiting for visual anchor · {stack.taps} taps',target=None,click=False,slider_hold=False,spinner_hold=False,**vision.preview(win)) if DASHBOARD_ENABLED else None);lastpub=now
                        time.sleep(.001);continue
                    if visible:stack.remember(ci_stack,target_xy,projected,vision.frame_time or now)
                    (core.publish(aim_source='memory' if memory_only else 'vision' if visible else 'stack anchor') if DASHBOARD_ENABLED else None)
                    gain,tap_at,tolerance=policy.action(ci_stack,'circle')
                    sx,sy=target_xy;delta=np.clip([(sx-px)/(w/2),(sy-py)/(height/2)],-1,1)
                    v,rates,groups=brain.motor(*delta);change,jump_factor=jump_motion(v,delta,gain,args.jump_boost)
                    nx=round(float(np.clip(px+change[0]*w/2,left,left+w-1)));ny=round(float(np.clip(py+change[1]*height/2,top,top+height-1)))
                    latest=feed.get();tap=False
                    if window()==win and not key(0x78) and not key(0x77) and latest and classify(latest)=='play' and str(latest.get('beatmap',{}).get('checksum') or '')==mapkey:
                        if not move(nx,ny,frame_start):continue
                        estimate=estimate_clock(feed.get() or latest,clock,speed);current=time.monotonic()
                        early=early_tap_window(tap_at,args.tap_lead_ms,args.tap_window_ms) - tap_offset
                        ax,ay=pointer();fresh=not memory_only and ((visible and current-vision.frame_time<=args.vision_total_age_ms/1000.) or (not visible and stack.anchor is not None and current-stack.anchor[3]<=.25))
                        reason=tap_reason(stack,ci_stack,estimate,early,current,math.hypot(sx-ax,sy-ay),r*tolerance,fresh);note_gate(reason)
                        if reason=='ready':
                            tap=stack_click(nx,ny,win)
                            if tap:
                                lab.action(ci_stack,'circle',estimate-o['t'],np.hypot(sx-nx,sy-ny))
                                stack.tapped(ci_stack,time.monotonic());vision.lastclick=time.monotonic();vision.last_hit=(sx,sy)
                    if now-lastpub>.25:
                        (core.publish(video_path=None,jump_factor=round(jump_factor,2),jump_step_px=round(math.hypot(nx-px,ny-py),1),status=f'STACK · object {ci_stack} · {stack.taps} taps · '+('vision' if visible else 'anchor'),hits=sum(h[:3]),misses=h[3],target=[(sx-left)/w,(sy-top)/height],cursor=[(nx-left)/w,(ny-top)/height],radius=r/w,ring=None,timing=(o['t']-clock)/1000.,click=tap,slider_hold=False,spinner_hold=False,**brain.telemetry(rates,groups),**vision.preview(win)) if DASHBOARD_ENABLED else None);lastpub=now
                    time.sleep(.001);continue
                # Reserve the mouse for the slider only shortly before its start.
                # The map specifies the stimulus target; the fly decoder still moves the pointer.
                active_slider=slider.select(clock,args.slider_approach_ms)
                if not slider.held and earlier_object_pending(active_slider, clock, policy, stack.done):
                    active_slider = None
                if active_slider is not slider.current:
                    release_hold();slider.current=active_slider;slider.attempted=False
                if active_slider is not None:
                    ss=active_slider
                    gain,lead,tolerance=policy.action(ss['policy_id'],'slider')
                    # Before the start, align the map offset with a visually detected head when available.
                    if clock<ss['t'] and not slider.attempted and now-last_head_scan>.10:
                        last_head_scan=now
                        detect(win,px,py,args.radius or radius_from_map(d,w,height,23),now,allow_repeat=not args.legacy_circle_timing);frame_start=vision_capture
                        predicted=slider.screen(ss['path'][0],win,args)
                        close=[z for z in vision.candidates if np.linalg.norm(np.array([z['x'],z['y']])-predicted)<max(10,z['r']*.8)]
                        if close:
                            z=min(close,key=lambda z:np.linalg.norm(np.array([z['x'],z['y']])-predicted));slider.offset+=.4*(np.array([z['x'],z['y']])-predicted)
                    track_clock=estimate_clock(feed.get() or d,clock,speed)
                    # Learned lead is bounded; add a small allowance for measured neural work.
                    follow_lead=min(args.slider_max_lead_ms,max(0.,lead)+min(12.,max(0.,brain.ms)))
                    ball_clock = track_clock - tap_offset
                    radius_px = (args.radius or radius_from_map(d,w,height,23))*w/640
                    map_scale = min(w/640,height/480)*args.field_scale
                    recovery = not slider.held and track_clock > ss['t'] + 100
                    tracking = slider.held or recovery
                    aim_clock = slider_aim_clock(ss,ball_clock,tracking,follow_lead)
                    point = follow_target(ss,ball_clock,follow_lead,radius_px/max(.001,map_scale)) if tracking else ss['path'][0]
                    target_xy=slider.screen(point,win,args)
                    sx,sy=target_xy;px,py=pointer();delta=np.clip([(sx-px)/(w/2),(sy-py)/(height/2)],-1,1)
                    v,rates,groups=brain.motor(*delta);change,jump_factor=slider_motor(v,delta,gain,args.jump_boost,slider.held,args.slider_follow_gain)
                    if tracking:
                        change = approach_step(change, delta, 6.)
                    else:
                        change = approach_step(change, delta, (ss['t'] + tap_offset - track_clock) / speed)
                    nx=round(float(np.clip(px+change[0]*w/2,left,left+w-1)));ny=round(float(np.clip(py+change[1]*height/2,top,top+height-1)))
                    latest=feed.get();safe=window()==win and not key(0x78) and not key(0x77) and latest and classify(latest)=='play'
                    (core.publish(aim_source='slider geometry') if DASHBOARD_ENABLED else None)
                    head_error=None;track_error=None
                    if safe:
                        if not move(nx,ny,frame_start):release();continue
                        latest=feed.get();ax,ay=pointer()
                        safe=window()==win and not key(0x78) and not key(0x77) and latest and classify(latest)=='play' and str(latest.get('beatmap',{}).get('checksum') or '')==mapkey and str(latest.get('profile',{}).get('userStatus',{}).get('name','')).lower() not in ('connected','online')
                        if not safe:release();continue
                        hit_clock=estimate_clock(latest,clock,speed)
                        raw_clock=float(latest.get('beatmap',{}).get('time',{}).get('live',clock))
                        r=(args.radius or radius_from_map(d,w,height,23))*w/640
                        head=slider.screen(ss['path'][0],win,args)
                        head_error=math.hypot(head[0]-ax,head[1]-ay)
                        ball=slider.screen(slider_pos(ss,hit_clock-tap_offset),win,args)
                        track_error=math.hypot(ball[0]-ax,ball[1]-ay)
                        if raw_clock>=ss['end']:release();slider.attempted=True
                        elif not slider.attempted and ss['t']+tap_offset<=hit_clock<=min(ss['t']+100,ss['end']) and head_error<r*tolerance:
                            gameplay.start();slider.held=True;slider.attempted=True
                            attempt['heads'].add(ss['policy_id'])
                            lab.action(ss['policy_id'],'slider',hit_clock-ss['t'],head_error)
                        elif recovery and not slider.held and track_error <= r:
                            gameplay.start();slider.held=True;slider.attempted=True
                            attempt['recoveries'].add(ss['policy_id'])
                    else:release()
                    if now-lastpub>.30:
                        vision.candidates=[];vision.selected=None
                        (core.publish(jump_factor=round(jump_factor,2),jump_step_px=round(math.hypot(nx-px,ny-py),1),status='SLIDER · '+('HOLD / TRACK' if slider.held else 'AIM HEAD'),slider_head_error_px=round(head_error,1) if head_error is not None else None,slider_track_error_px=round(track_error,1) if track_error is not None else None,slider_lead_ms=round(aim_clock-track_clock,1) if slider.held else 0,slider_key=gameplay.held,hits=sum(h[:3]),misses=h[3],target=[(sx-left)/w,(sy-top)/height],cursor=[(nx-left)/w,(ny-top)/height],click=slider.held,slider_hold=slider.held,slider_progress=float(np.clip((clock-ss['t'])/(ss['end']-ss['t']),0,1)),**brain.telemetry(rates,groups),**vision.preview(win)) if DASHBOARD_ENABLED else None);lastpub=now
                    time.sleep(.001);continue
                release_hold()
                px,py=pointer()
                ci=None;memory_only=False;target=None
                if hidden:
                    ci = hidden_circle(policy, stack.done, estimate_clock(d,clock,speed))
                    if ci is not None:
                        sx, sy = slider.screen(policy.objects[ci]['point'], win, args)
                        radius = (args.radius or radius_from_map(d,w,height,23))*w/640
                        target = (sx, sy, radius, None, 0.)
                else:
                    target=detect(win,px,py,args.radius or radius_from_map(d,w,height,23),now,allow_repeat=not args.legacy_circle_timing)
                    frame_start=vision_capture
                if not hidden and not args.legacy_circle_timing:
                    ci,z=visible_circle(policy,stack.done,estimate_clock(feed.get() or d,clock,speed),vision.candidates,lambda p:slider.screen(p,win,args),memory)
                    target=None
                    if z is not None:
                        memory_only=bool(z.get('remembered'));vision.selected=z;vision.speed=z['speed'];vision.prev=(z['x'],z['y'])
                        target=(z['x'],z['y'],z['r'],z['ring']/z['r'] if z['ring'] is not None else None,z['time'] if z['time'] is not None else .8)
                elif not hidden and target is not None:
                    ci=policy.circle(clock,lambda o:np.linalg.norm(slider.screen(o['point'],win,args)-np.asarray(target[:2]))<=max(18.,target[2]*1.5))
                if target is None:
                    monitor.report('no visible target' if not vision.candidates else 'waiting for ordered target',aim_source='none')
                    idle_now=time.monotonic()
                    if args.idle_brain_hz==0 or idle_now-last_idle_step>=1./args.idle_brain_hz:
                        brain.advance(0,0,brain.steps,brain.gains,stimulus=False);last_idle_step=idle_now
                    if now-lastpub>.25:(core.publish(video_path=None,jump_factor=1.,jump_step_px=0.,status='Playing · searching / ordered target',target=None,click=False,slider_hold=False,hits=sum(h[:3]),misses=h[3],**brain.mod.telemetry(),**vision.preview(win)) if DASHBOARD_ENABLED else None);lastpub=now
                    gameplay.service()
                    time.sleep(.002 if worker is None else .001)
                    continue
                (core.publish(aim_source='memory' if memory_only else 'vision') if DASHBOARD_ENABLED else None)
                gain,tap_at,tolerance=policy.action(ci,'circle')
                sx,sy,r,ring,t=target;_,left,top,w,height=win;delta=np.clip(np.array([(sx-px)/(w/2),(sy-py)/(height/2)]),-1,1)
                v,rates,groups=brain.motor(*delta);change,jump_factor=jump_motion(v,delta,gain,args.jump_boost)
                if ci is not None and (hidden or not args.legacy_circle_timing):
                    remaining_ms = (policy.objects[ci]['t'] + tap_offset - estimate_clock(d,clock,speed)) / speed
                    change = approach_step(change, delta, remaining_ms)
                nx=round(float(np.clip(px+change[0]*w/2,left,left+w-1)));ny=round(float(np.clip(py+change[1]*height/2,top,top+height-1)))
                tap=bool(ring is not None and vision.speed is not None and t<=tap_at and np.hypot(sx-nx,sy-ny)<r*tolerance and now-vision.lastclick>.09)
                # A slider head should be held by the slider branch, not tapped early.
                upcoming=slider.select(clock,800)
                if upcoming is not None and np.linalg.norm(np.array([sx,sy])-slider.screen(upcoming['path'][0],win,args))<r*1.5:tap=False
                latest=feed.get()
                if window()==win and not key(0x78) and not key(0x77) and latest and classify(latest)=='play' and str(latest.get('beatmap',{}).get('checksum') or '')==mapkey:
                    if not move(nx,ny,frame_start):continue
                    estimated=estimate_clock(feed.get() or latest,clock,speed)
                    if hidden or not args.legacy_circle_timing:
                        # Local map supplies timing/identity only; centre must come from vision.
                        early=early_tap_window(tap_at,args.tap_lead_ms,args.tap_window_ms) - tap_offset
                        current=time.monotonic();ax,ay=pointer()
                        reason=tap_reason(stack,ci,estimated,early,current,math.hypot(sx-ax,sy-ay),r*tolerance,(hidden or (not memory_only and current-vision.frame_time<=args.vision_total_age_ms/1000.)));note_gate(reason);tap=reason=='ready'
                    if tap and (hidden or (not memory_only and time.monotonic()-vision.frame_time<=args.vision_total_age_ms/1000.)) and stack_click(nx,ny,win):
                        vision.lastclick=time.monotonic();vision.last_hit=(sx,sy)
                        if ci is not None:
                            if hidden or not args.legacy_circle_timing:stack.done.add(ci);stack.last_tap=time.monotonic()
                            lab.action(ci,'circle',estimated-policy.objects[ci]['t'],np.hypot(sx-nx,sy-ny))
                if now-lastpub>.25:
                    acc=(h[0]+h[1]/3+h[2]/6)/max(sum(h),1)
                    (core.publish(video_path=None,jump_factor=round(jump_factor,2),jump_step_px=round(math.hypot(nx-px,ny-py),1),status=f'Playing · gain {gain} / {tap_at*1000:.0f} ms',accuracy=acc if sum(h) else None,hits=sum(h[:3]),misses=h[3],target=[(sx-left)/w,(sy-top)/height],cursor=[(nx-left)/w,(ny-top)/height],radius=r/w,ring=ring,timing=t,click=tap,slider_hold=False,**brain.telemetry(rates,groups),**vision.preview(win)) if DASHBOARD_ENABLED else None);lastpub=now
                time.sleep(.001)
    finally:
        release();feed.stop=True;
        if worker:worker.close()
        if 'policy' in locals():policy.save()
        if 'lab' in locals():lab.save()
        (core.publish(status='Stopped',click=False,slider_hold=False) if DASHBOARD_ENABLED else None)
        if server is not None:server.shutdown();server.server_close()

def state_test(b):
    # Same visual history and probe; only artificial feedback sign differs. Fixed weights.
    original=b.mod.enabled;results={}
    try:
        for enabled in (True,False):
            b.mod.enabled=enabled;traces=[]
            for reward in (1.,-1.):
                b.reset()
                for _ in range(6):
                    b.mod.feedback_input(reward);b.advance(.35,-.2,b.steps,b.gains)
                checkpoints=[]
                for silence in (0,8,32,96):
                    for _ in range(silence-(checkpoints[-1]['silence'] if checkpoints else 0)):
                        b.advance(0,0,b.steps,b.gains,stimulus=False)
                    # Probe on a copy, so probing does not alter the history of subsequent checkpoints.
                    r=b.r.copy();fields=b.mod.fields.copy();gain=b.mod.gain.copy();pulse=b.mod.pulse;ticks=b.mod.ticks;activity=b.mod.last_activity.copy()
                    b.advance(.2,.1,b.steps,b.gains);v=b.decode().copy();probe=b.r.copy()
                    b.r=r;b.mod.fields[:]=fields;b.mod.gain[:]=gain;b.mod.pulse=pulse;b.mod.ticks=ticks;b.mod.last_activity[:]=activity
                    checkpoints.append(dict(silence=silence,output=v,probe=probe,field=fields))
                traces.append(checkpoints)
            comparison=[]
            for a,c in zip(*traces):
                comparison.append(dict(neutral_ticks=a['silence']*b.steps,motor_delta=float(np.linalg.norm(a['output']-c['output'])),neural_rms_delta=float(np.sqrt(np.mean((a['probe']-c['probe'])**2))),slow_field_rms_delta=float(np.sqrt(np.mean((a['field']-c['field'])**2)))))
            results['modulation' if enabled else 'ablation']=comparison
        print(json.dumps({'experiment':'same stimulus, opposite artificial feedback; no learning','populations':b.mod.info(),'results':results,'note':'History-dependent simulated dynamics, not evidence of feelings. Neutral ticks are not real seconds.'},indent=2),flush=True)
    finally:b.mod.enabled=original;b.reset()

def main():
    global DASHBOARD_ENABLED
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--brain',choices=['full','compact'],default='compact');p.add_argument('--steps',type=int,choices=range(1,33),default=8);p.add_argument('--benchmark',action='store_true');p.add_argument('--evaluate',action='store_true',help='Use learned policy without exploration or updates');p.add_argument('--port',type=int,default=8765);p.add_argument('--no-browser',action='store_true');p.add_argument('--dashboard',action='store_true',help='Opt in to the original local dashboard; default is headless');p.add_argument('--force-hd',action='store_true');p.add_argument('--force-nc',action='store_true');p.add_argument('--force-hr',action='store_true',help='Force HardRock vertical flip even if tosu mod detection misses it');p.add_argument('--radius',type=float,default=None,help='Override hit circle radius at 640px window width');p.add_argument('--field-scale',type=float,default=1.0);p.add_argument('--offset-x',type=float,default=0.);p.add_argument('--offset-y',type=float,default=0.);p.add_argument('--video-fps',type=int,choices=range(5,61),default=15);p.add_argument('--video-width',type=int,choices=range(320,1921),default=640);p.add_argument('--video-quality',type=int,choices=range(30,96),default=65);p.add_argument('--learning-rate',type=float,default=.35,help='Multiplier for policy and synaptic learning, default 0.35');p.add_argument('--eval-every',type=int,default=4,help='Freeze every Nth completed attempt for checkpoint comparison');p.add_argument('--rollback-drop',type=float,default=.05);p.add_argument('--rollback-patience',type=int,default=2);p.add_argument('--state-test',action='store_true');p.add_argument('--import-v10-policy',action='store_true',help='Copy v10 policy once into new memory; no old synaptic weights');p.add_argument('--no-modulation',action='store_true');p.add_argument('--mod-strength',type=float,default=.025);p.add_argument('--feedback-scale',type=float,default=1.,help='Multiplier for artificial dopamine feedback pulse (0..1)');p.add_argument('--vision-width',type=int,choices=range(480,1281),default=640);p.add_argument('--full-vision',action='store_true',help='Restore outer-ring analysis for comparison');p.add_argument('--cv-threads',type=int,choices=range(1,9),default=1);p.add_argument('--legacy-circle-timing',action='store_true');p.add_argument('--jump-boost',type=float,default=2.5,help='Far-target neural motor multiplier, 1..5');p.add_argument('--jump-test',action='store_true');p.add_argument('--memory-ms',type=int,default=160);p.add_argument('--sync-vision',action='store_true',help='Use synchronous vision for comparison');p.add_argument('--tap-hold-ms',type=float,default=8.,help='Requested gameplay key pulse duration, 0..20 ms');p.add_argument('--tap-lead-ms',type=float,default=0.,help='Additional early-click allowance, 0..20 ms');p.add_argument('--vision-fps',type=int,default=90,choices=range(15,241),metavar='15..240',help='Target capture/recognition FPS in asynchronous mode');p.add_argument('--vision-max-age-ms',type=int,default=35,choices=range(15,121),metavar='15..120',help='Maximum time since recognition completed, ms');p.add_argument('--vision-total-age-ms',type=int,default=65,choices=range(35,121),help='Absolute age cap since capture began, ms');p.add_argument('--timing-offset-ms',type=float,default=0.,help='Real-time input offset for circles and slider heads: positive later, negative earlier');p.add_argument('--tap-window-ms',type=float,default=0.,help='Cap on early circle tap allowance, -1 for original behavior');p.add_argument('--mouse-taps',action='store_true',help='Use original LMB gameplay instead of alternating Z/X');p.add_argument('--inplace-core',action='store_true',help='Experimental in-place arithmetic for benchmarking; default retains v12.4 arithmetic');p.add_argument('--reference-neural',action='store_true',help='Use reference neural arithmetic instead of compiled frozen weights');p.add_argument('--blocking-taps',action='store_true',help='Restore v12.2 blocking key pulses');p.add_argument('--idle-brain-hz',type=int,choices=range(0,241),default=60,help='Limit no-target neural updates; 0 restores unlimited updates');p.add_argument('--feed-poll-ms',type=int,choices=range(5,31),default=8,help='Local telemetry polling sleep');p.add_argument('--slider-approach-ms',type=int,choices=range(120,351),default=220);p.add_argument('--slider-follow-gain',type=float,default=1.5);p.add_argument('--slider-max-lead-ms',type=float,default=45.);p.add_argument('--chart-playback',action='store_true',help='Follow local chart positions and timestamps directly for offline evaluation');args=p.parse_args()
    if args.chart_playback:
        args.evaluate = True
    DASHBOARD_ENABLED=args.dashboard
    if not 1<=args.slider_follow_gain<=2.5 or not 0<=args.slider_max_lead_ms<=95:p.error('slider follow gain must be 1..2.5 and max lead 0..95 ms')
    if not 0<=args.tap_hold_ms<=20 or not 0<=args.tap_lead_ms<=20:p.error('tap settings must be 0..20 ms')
    if not -50 <= args.timing_offset_ms <= 50:p.error('timing offset must be between -50 and 50 ms')
    if args.tap_window_ms!=-1 and not 0<=args.tap_window_ms<=25:p.error('tap window must be -1 or 0..25 ms')
    if not 0<=args.memory_ms<=250:p.error('memory must be 0..250 ms')
    if not 1<=args.jump_boost<=5:p.error('jump boost must be 1..5')
    if not 0<=args.feedback_scale<=1 or not 0<=args.mod_strength<=.08 or not 0<args.learning_rate<=2 or args.eval_every<2 or not 0<args.rollback_drop<1 or args.rollback_patience<1:p.error('Invalid learning or rollback settings')
    try:
        if args.jump_test:
            args.evaluate=True;b=FullBrain(args)
            print(json.dumps({'baseline':b.jump_test(1.),'accelerated':b.jump_test(args.jump_boost)},indent=2));return
        if args.state_test:
            args.evaluate=True;b=FullBrain(args);state_test(b);return
        if args.benchmark:
            args.evaluate=True;b=FullBrain(args)
            for x,y in np.random.default_rng(12).uniform(-1,1,(20,2)):b.motor(x,y)
            print(json.dumps(b.extra(),indent=2));return
        if args.import_v10_policy and not args.evaluate and not POLICY_FILE.exists():
            old=core.ROOT/'data'/'standard_v10'/'policy.json'
            if old.exists():shutil.copy2(old,POLICY_FILE);print('Imported V10 policy; synaptic weights start fresh.',flush=True)
        if not args.evaluate:
            backup=DIR/'before_v11';backup.mkdir(exist_ok=True)
            for f in [POLICY_FILE,FILE,*DIR.glob('plastic_*.npz')]:
                if f.is_file() and not (backup/f.name).exists():shutil.copy2(f,backup/f.name)
        run(args)
    except KeyboardInterrupt:print('Stopped. Finished attempts are saved.')
if __name__=='__main__':main()
