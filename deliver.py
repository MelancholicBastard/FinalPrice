import csv
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
from scipy.special import logit, expit
from sklearn.model_selection import StratifiedKFold

from solve import train, val, test, VERTICALS, evaluate

N = len(train)
VALID_SIZE = len(val)
ROWS = val + test
VERTS = np.array([row['vertical'] for row in ROWS])
TARGETS = np.array([row['target'] for row in val])

def load(name, weights=None):
    data = np.load(name, allow_pickle=True)
    groups = data['g']
    mask = groups >= N
    return groups[mask]-N, data['v'][mask], np.average(data['tree'],axis=0,weights=weights)

def group(g, values, scores):
    result = [defaultdict(float) for _ in ROWS]
    for i, value, score in zip(g, values, scores):
        result[i][value] = max(result[i][value], score)
    return result

def rankings(result_a, result_b=None, weight=.5):
    pred = np.full(len(ROWS), 'NONE', object)
    score = np.full(len(ROWS), -99.)
    second = np.full(len(ROWS), -99.)
    options = []
    for i, aa in enumerate(result_a):
        bb = result_b[i] if result_b is not None else aa
        combined = {
            k: expit((1-weight)*logit(np.clip(aa[k],1e-6,1-1e-6)) + weight*logit(np.clip(bb[k],1e-6,1-1e-6)))
            if k in aa and k in bb else .94*(aa.get(k) or bb.get(k))
            for k in aa.keys() | bb.keys()
        }
        ordered = sorted(combined.items(), key=lambda a: (-a[1], a[0]))
        options.append(ordered)
        if ordered:
            pred[i], score[i] = ordered[0]
        if len(ordered)>1:
            second[i] = ordered[1][1]
    return pred,score,second,options

def robust_threshold(pred, score, use=None, reps=700):
    result = {}
    rng = np.random.default_rng(507)
    if use is None:
        use = np.ones(VALID_SIZE,dtype=bool)
    for vert in VERTICALS:
        mask = (VERTS[:VALID_SIZE]==vert) & use
        sv = score[:VALID_SIZE][mask]
        pv = pred[:VALID_SIZE][mask]
        tv = TARGETS[mask]
        match = (pv==tv)&(tv!='NONE')
        real = tv!='NONE'
        ix = np.argsort(-sv)
        sv, match, real = sv[ix],match[ix],real[ix]
        elig = np.flatnonzero(np.r_[sv[:-1]>sv[1:], True] & (sv>=.015) & (sv<=.97))
        boot_scores=[]
        for _ in range(reps):
            w=np.bincount(rng.integers(len(sv),size=len(sv)),minlength=len(sv))
            s=2*np.cumsum(w*match)/(np.cumsum(w)+np.sum(w*real))
            j=elig[np.argmax(s[elig])]
            boot_scores.append((sv[j]+max(0,sv[j+1]))/2 if j+1<len(sv) else sv[j])
        result[vert]=float(np.median(boot_scores))
    return result

def cross_validated_score(pred,score):
    kept=np.zeros(VALID_SIZE,dtype=bool)
    strata=[r['vertical']+str(r['target']!='NONE') for r in val]
    for train_index, eval_index in StratifiedKFold(5,shuffle=True,random_state=298).split(val,strata):
        use=np.zeros(VALID_SIZE,dtype=bool)
        use[train_index]=True
        th=robust_threshold(pred,score,use,reps=170)
        kept[eval_index]=score[eval_index]>=np.array([th[v] for v in VERTS[eval_index]])
    return by_vertical(pred,kept)

def by_vertical(pred,kept):
    match = (pred[:VALID_SIZE]==TARGETS) & (TARGETS!='NONE')
    count=[]
    for vert in VERTICALS:
        sub=VERTS[:VALID_SIZE]==vert
        count.append(2*np.sum(sub & match & kept)/(np.sum(sub & kept)+np.sum(sub & (TARGETS!='NONE'))))
    return count

def main():
    aa = group(*load('predictions.npz',[.1,.4,.5]))
    single = group(*load('predictions.npz',[0,0,1]))
    spec = group(*load('specialized_predictions.npz')) if Path('specialized_predictions.npz').exists() else None
    bb = group(*load('richer_predictions.npz')) if Path('richer_predictions.npz').exists() else None
    configurations=[('base',aa,None,0),('last',single,None,0)]
    if spec is not None:
        configurations.extend([('specialized',spec,None,0),('specialized blend',aa,spec,.65)])
    if bb is not None:
        richer = np.load('richer_predictions.npz',allow_pickle=True)
        mask = richer['g']>=N
        text = group(richer['g'][mask]-N,richer['v'][mask],expit(richer['text'][mask]+0.65))
        wide = list(bb)
        for i, vert in enumerate(VERTS):
            if vert=='Services':
                wide[i] = {k: expit(.63*logit(np.clip(text[i][k],1e-6,1-1e-6)) +
                                      .37*logit(np.clip(bb[i][k],1e-6,1-1e-6))) for k in bb[i]}
        configurations.append(('richer with services text',wide,None,0))
        configurations.extend([('richer',bb,None,0),('blend 40',aa,bb,.4),('blend 65',aa,bb,.65)])
        if spec is not None:
            configurations.append(('specialized plus richer',spec,bb,.5))
    metrics=[]
    for label,a,b,w in configurations:
        pp,ss,_,opts=rankings(a,b,w)
        th=robust_threshold(pp,ss)
        kept=ss[:VALID_SIZE]>=np.array([th[v] for v in VERTS[:VALID_SIZE]])
        mm=by_vertical(pp,kept)
        cv=cross_validated_score(pp,ss)
        print(label,'cv',round(np.mean(cv),5),np.round(cv,5),flush=True)
        evaluate(val,pp[:VALID_SIZE],ss[:VALID_SIZE],thresholds=th,tag=label)
        metrics.append((np.mean(cv),label,th,mm,pp,ss,opts))
    cv,label,thresh,count,pred,score,options=max(metrics,key=lambda item:item[0])
    mean=np.mean(count)
    predictions = np.where(score>=np.array([thresh[v] for v in VERTS]),pred,'NONE')
    with open('answer.csv','w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['chat_id','target_price'])
        writer.writerows((r['chat_id'],p) for r,p in zip(test,predictions[VALID_SIZE:]))
    with open('answer.csv',encoding='utf-8',newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ['chat_id','target_price']
        result = list(reader)
    assert len(result)==len(test)
    assert len({r['chat_id'] for r in result})==len(test)
    assert [r['chat_id'] for r in result]==[r['chat_id'] for r in test]
    assert all(r['target_price'] and r['target_price']==r['target_price'].strip() for r in result)
    assert all(r['target_price']=='NONE' or any(r['target_price'] in m['text'] for m in x['payload'] if not m['side']) for r,x in zip(result,test))
    np.savez('final_diagnostics.npz',pred=predictions,score=score,options=np.array(options,dtype=object),thresh=thresh)
    print('selected',label,mean,'threshold CV',cv,dict(zip(VERTICALS,count)))
    print('predicted prices',Counter(r['vertical'] for r,p in zip(test,predictions[VALID_SIZE:]) if p!='NONE'))

if __name__=='__main__':
    main()
