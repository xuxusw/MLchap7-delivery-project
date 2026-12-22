"""Reproducible delivery ETA experiment. Python 3.11+, standard library only."""
import argparse, csv, hashlib, json, math, random, statistics, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT=Path(__file__).resolve().parents[1]
CONFIG=json.loads((ROOT/'configs/config.json').read_text())

def generate(n):
    r=random.Random(CONFIG['seed']); rows=[]
    for i in range(n):
        d=r.uniform(0,1000); w=r.random(); rain=int(r.random()<CONFIG['rain_probability']); t=i*CONFIG['days']*86400/n
        y=min(168,max(1,12+.04*d+18*w+6*rain+r.gauss(0,3)))
        rows.append(dict(id=i,event_time=t,arrival_time=t,label_ready=t+y*3600+3600,distance=d,warehouse=w,rain=rain,y=y))
    return rows

def features(row, decision):
    if row['event_time']>decision or row['arrival_time']>decision: raise ValueError('features not available at decision')
    x=[float(row[k]) for k in ('distance','warehouse','rain')]
    if not all(math.isfinite(v) for v in x) or not 0<=x[0]<=1000 or not 0<=x[1]<=1 or x[2] not in (0,1): raise ValueError('invalid features')
    return x

def solve(a,b):
    a=[list(row)+[v] for row,v in zip(a,b)]; n=len(b)
    for i in range(n):
        j=max(range(i,n),key=lambda j:abs(a[j][i])); a[i],a[j]=a[j],a[i]
        if abs(a[i][i])<1e-12: raise ValueError('singular')
        q=a[i][i]; a[i]=[v/q for v in a[i]]
        for j in range(n):
            if j!=i:
                q=a[j][i]; a[j]=[v-q*w for v,w in zip(a[j],a[i])]
    return [row[-1] for row in a]

def design(x,kind):
    d,w,r=x; z=[1,d/1000,w,r]
    if kind=='quadratic': z += [(d/1000)**2,w*w,r*w,d/1000*w]
    return z

def fit(rows,kind):
    if kind=='median': return {'kind':kind,'coef':[statistics.median(r['y'] for r in rows)]}
    xs=[design(features(r,r['event_time']),kind) for r in rows]; p=len(xs[0]); a=[[sum(x[i]*x[j] for x in xs)+(1e-6 if i==j else 0) for j in range(p)] for i in range(p)]
    b=[sum(x[i]*r['y'] for x,r in zip(xs,rows)) for i in range(p)]
    return {'kind':kind,'coef':solve(a,b)}

def predict(model,x):
    if model['kind']=='median': return model['coef'][0]
    return min(168,max(1,sum(a*b for a,b in zip(model['coef'],design(x,model['kind'])))))

def quantile(a,p):
    a=sorted(a); return a[min(len(a)-1,math.ceil(p*len(a))-1)]
def errors(model,rows): return [abs(predict(model,features(r,r['event_time']))-r['y']) for r in rows]
def dump(path,obj): path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def sha(data): return hashlib.sha256(data).hexdigest()
def run(n):
    out=ROOT/'reports'; out.mkdir(exist_ok=True); rows=generate(n)
    raw='\n'.join(json.dumps(r,sort_keys=True) for r in rows)+'\n'; (out/'data.jsonl').write_text(raw)
    # Time cutoffs; labels must have arrived before the next stage begins.
    cuts=[0, .55,.65,.75,.9,1]; parts=[]; counts=[]
    for lo,hi in zip(cuts,cuts[1:]):
        start=lo*CONFIG['days']*86400; end=hi*CONFIG['days']*86400
        cohort=[r for r in rows if start<=r['event_time']<end]; mature=[r for r in cohort if r['label_ready']<=end]
        parts.append(mature); counts.append({'start_s':start,'end_s':end,'total':len(cohort),'mature':len(mature),'excluded':len(cohort)-len(mature)})
    train,val,cal,test,replay=parts
    models={k:fit(train,k) for k in ('median','linear','quadratic')}
    scores={k:statistics.mean(errors(m,val)) for k,m in models.items()}; chosen=min(scores,key=scores.get); model=models[chosen]
    residual=quantile(errors(model,cal),.9); model['interval_radius']=residual; model['version']='eta-v1'; dump(ROOT/'reports/model.json',model)
    metrics={}
    for k,m in models.items():
        e=errors(m,test); metrics[k]={'mae':statistics.mean(e),'under_mae':statistics.mean(max(0,r['y']-predict(m,features(r,r['event_time']))) for r in test)}
    e=errors(model,test); base=errors(models['median'],test); diff=[a-b for a,b in zip(e,base)]; rng=random.Random(2026)
    # Daily block bootstrap, paired errors.
    blocks={}
    for r,d in zip(test,diff): blocks.setdefault(int(r['event_time']//86400),[]).append(d)
    blocks=list(blocks.values()); boot=[]
    for _ in range(500):
        sample=[v for _ in blocks for v in rng.choice(blocks)]; boot.append(statistics.mean(sample))
    coverage=statistics.mean(v<=residual for v in e)
    far=[r for r in test if r['distance']>=800]
    report={'seed':2026,'data_sha256':sha(raw.encode()),'code_sha256':sha(Path(__file__).read_bytes()),'split':counts,'validation_mae':scores,'selected':chosen,'test_n':len(test),'test':metrics,'delta_mae_vs_median':statistics.mean(diff),'paired_day_bootstrap_95ci':[quantile(boot,.025),quantile(boot,.975)],'interval_90':{'radius':residual,'coverage':coverage,'width_unclipped':2*residual},'far_slice':{'n':len(far),'mae':statistics.mean(errors(model,far)) if far else None}}
    dump(out/'metrics.json',report)
    benchmark(model); incident(); print(json.dumps(report,indent=2))

def benchmark(model):
    # In-process feature validation + prediction + JSON serialization, not network.
    row={'event_time':0,'arrival_time':0,'distance':100,'warehouse':.5,'rain':0}; times=[]
    for i in range(2200):
        t=time.perf_counter_ns(); json.dumps({'hours':predict(model,features(row,0))}); elapsed=(time.perf_counter_ns()-t)/1e6
        if i>=200: times.append(elapsed)
    dump(ROOT/'reports/benchmark.json',{'scope':'in-process only; no HTTP, concurrency or feature store','warmup':200,'samples_ms':times,'median_ms':statistics.median(times),'p95_ms':quantile(times,.95)})

def incident():
    # Simulated technical errors in two windows; atomic bundle rollback.
    active='v2'; log=[]; bad=0
    for window,errors_count in enumerate([20,25],1):
        rate=errors_count/1000; bad=bad+1 if rate>.01 else 0
        log.append({'window':window,'requests':1000,'errors':errors_count,'rate':rate,'active':active})
        if bad>=2: active='v1'; log.append({'action':'rollback','active_bundle':active})
    dump(ROOT/'reports/incident.json',log)

def serve():
    model=json.loads((ROOT/'reports/model.json').read_text())
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                if self.path!='/predict': raise ValueError('unknown endpoint')
                size=int(self.headers.get('Content-Length',0));
                if not 0<size<=4096: raise ValueError('invalid body size')
                body=json.loads(self.rfile.read(size)); row={**body,'event_time':0,'arrival_time':0}; x=features(row,0); result={'hours':predict(model,x),'version':model['version']}; status=200
            except (ValueError,KeyError,TypeError): result={'error':'invalid_input'}; status=400
            data=json.dumps(result).encode(); self.send_response(status); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(data)
    ThreadingHTTPServer(('127.0.0.1',8000),Handler).serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['run','serve']); p.add_argument('--n',type=int,default=CONFIG['n']); args=p.parse_args()
    if args.command=='run': run(args.n)
    else: serve()
