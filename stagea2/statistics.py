"""Room resampling, restricted wild-cluster inference, within-room matching, LOSO."""
import itertools
import numpy as np
from scipy.stats import rankdata

SEED=20261123

def ci_rooms(rows,key,nboot=5000):
    rooms=sorted({r['room'] for r in rows})
    d=np.array([np.mean([r[key] for r in rows if r['room']==s]) for s in rooms])
    rng=np.random.default_rng(SEED);boot=rng.choice(d,(nboot,len(d))).mean(1)
    return dict(tokens=len(rows),rooms=len(rooms),mean=float(d.mean()),median_room=float(np.median(d)),median_token=float(np.median([r[key] for r in rows])),ci95=np.quantile(boot,[.025,.975]).tolist())

def design(rows,feature,controls):
    keys=[feature]+controls;x=np.array([[r[k] for k in keys] for r in rows],float)
    x=(x-x.mean(0))/np.maximum(x.std(0),1e-8)
    rooms=sorted({r['room'] for r in rows});groups=np.array([rooms.index(r['room']) for r in rows]);dummy=np.eye(len(rooms))[groups]
    return np.column_stack([x,dummy]),groups

def regression(rows,feature,target,controls,nboot=2000):
    x,g=design(rows,feature,controls);y=np.array([r[target] for r in rows]);rooms=np.unique(g)
    weights=np.array([1/np.sum(g==v) for v in g]);weights/=weights.mean()
    def fit(xx,yy,ww):return np.linalg.lstsq(xx*np.sqrt(ww)[:,None],yy*np.sqrt(ww),rcond=None)[0]
    b=fit(x,y,weights);xr=x[:,1:];br=fit(xr,y,weights);null=xr@br;res=y-null
    # 2^8 sign patterns: exact enumeration of the small-cluster wild reference
    # distribution, not an exact causal randomization test.
    wild=[]
    for signs in itertools.product([-1,1],repeat=len(rooms)):
        wild.append(fit(x,null+res*np.array(signs)[g],weights)[0])
    p=float(np.mean(np.abs(wild)>=abs(b[0])-1e-15))
    rng=np.random.default_rng(SEED);boot=[]
    for _ in range(nboot):
        picks=rng.choice(rooms,len(rooms),replace=True);ids=np.concatenate([np.where(g==v)[0] for v in picks])
        boot.append(fit(x[ids],y[ids],weights[ids])[0])
    return dict(feature=feature,target=target,controls=controls,coefficient_per_sd=float(b[0]),ci95=np.quantile(boot,[.025,.975]).tolist(),wild_cluster_p=p,
                tokens=len(rows),rooms=len(rooms),rank=int(np.linalg.matrix_rank(x)),columns=x.shape[1],condition=float(np.linalg.cond(x)),
                interpretation='Exploratory conditional association; unequal intervention freedom and eight clusters prevent causal attribution')

def bh(results,pkey='wild_cluster_p'):
    order=sorted(range(len(results)),key=lambda i:results[i][pkey]);running=1.
    for rank in range(len(order),0,-1):
        i=order[rank-1];running=min(running,results[i][pkey]*len(order)/rank);results[i]['BH_q']=running

def matched(rows,feature,target,controls,caliper=1.5):
    threshold=np.median([r[feature] for r in rows]);a=np.array([[r[k] for k in controls] for r in rows]);z=(a-a.mean(0))/np.maximum(a.std(0),1e-8)
    candidates=[]
    for i,r in enumerate(rows):
        for j,s in enumerate(rows):
            if r['room']==s['room'] and r[feature]>threshold and s[feature]<=threshold:
                d=float(np.sqrt(np.mean((z[i]-z[j])**2)))
                if d<=caliper:candidates.append((d,i,j))
    used=set();pairs=[];balance=[]
    for d,i,j in sorted(candidates):
        if i in used or j in used:continue
        used|={i,j};balance.append(z[i]-z[j]);pairs.append(dict(room=rows[i]['room'],high=rows[i]['id'],low=rows[j]['id'],distance=d,difference=rows[i][target]-rows[j][target],feature_gap=rows[i][feature]-rows[j][feature]))
    return dict(feature=feature,target=target,controls=controls,threshold=float(threshold),caliper=caliper,pairs=pairs,summary=ci_rooms(pairs,'difference') if pairs else None,
                standardized_control_difference=dict(zip(controls,np.mean(balance,axis=0).tolist())) if balance else None,
                balance_scope='Pooled standardized high-minus-low differences; caliper does not guarantee balance')

def probe(rows,features,penalty=10.):
    predictions=[];rooms=sorted({r['room'] for r in rows})
    for room in rooms:
        train=[r for r in rows if r['room']!=room];test=[r for r in rows if r['room']==room]
        a=np.array([[r[k] for k in features] for r in train]);b=np.array([[r[k] for k in features] for r in test]);mu=a.mean(0);sd=np.maximum(a.std(0),1e-8)
        a=np.column_stack([np.ones(len(a)),(a-mu)/sd]);b=np.column_stack([np.ones(len(b)),(b-mu)/sd]);y=np.array([r['relative_gain'] for r in train])
        w=np.array([1/sum(s['room']==r['room'] for s in train) for r in train]);w*=len(train)/w.sum()
        reg=np.eye(a.shape[1])*penalty;reg[0,0]=0;beta=np.linalg.solve(a.T@(w[:,None]*a)+reg,a.T@(w*y))
        for r,p in zip(test,b@beta):predictions.append(dict(room=room,id=r['id'],predicted_relative_gain=float(p),actual_relative_gain=r['relative_gain'],chosen_gain=r['delta_T'] if p>=0 else r['delta_G'],always_split=r['delta_T'],always_gs=r['delta_G'],oracle_gain=max(r['delta_T'],r['delta_G'])))
    for r in predictions:r['over_always_split']=r['chosen_gain']-r['always_split']
    return dict(features=features,penalty=penalty,predictions=predictions,policy_value=ci_rooms(predictions,'chosen_gain'),over_always_split=ci_rooms(predictions,'over_always_split'),
                accuracy_room_mean=float(np.mean([np.mean([(r['predicted_relative_gain']>=0)==(r['actual_relative_gain']>=0) for r in predictions if r['room']==room]) for room in rooms])),
                limitation='Fixed-penalty exploratory leave-one-room-out; no independent final test cohort; selected visible Tokens only')
