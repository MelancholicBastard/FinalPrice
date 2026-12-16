import re
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import vstack
from sklearn.feature_extraction import FeatureHasher
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import solve

base_spans = solve.spans
base_sparse = solve.sparse_features
base_number = solve.number
EXT2 = re.compile(
    r"(?:[ \u00a0\u202f]*[.,:'’][ \u00a0\u202f]*\d{1,3}(?!\d)|"
    r"[ \u00a0\u202f]*(?:млн\.?|ми[лль]{1,4}он(?:а|ов)?|миль?|лям(?:а|ов)?)\s*\d{2,3}(?!\d)|"
    r"\s*(?:\+|[-–—])\s*\d+(?:[.,]\d+)?(?=\s*(?:тыс|тр\b|к\b|\+|[?.,]|$)))(?!\d)", re.I
)
FULL_SUFFIX = re.compile(
    r'(?:\s|\u00a0)*(?:'
    r'(?:тыс(?:яч(?:[уаие])?)?|тыщ|т[иы]ш|тиш|мил(?:л?ион(?:а|ов)?)?|млн|мл|мр|лям(?:а|ов)?|тр|т|м|кк|[кk])'
    r'(?![\w])(?:\.?\s*(?:руб(?:л(?:ей|я|ь|е))?|р|₽)\b\.?)?|'
    r'(?:руб(?:л(?:ей|я|ь|е))?|р)\b\.?|[₽€$]|ть\b|\+\s*(?:ку|коммуналка|счетчики)\b)', re.I
)
WORD_PREFIX=re.compile(r'(?<!\w)(?:пол\s+цены|мильон|милион|тыщу|миллион\s+пятьсят|лям\s+чик|'
                       r'тысяч(?:и)?\s+(?:за\s+)?\d+|(?:миллион|лям|мил|тыс)\s+\d+|пару\s+т)(?!\w)',re.I)
NUMWORD = re.compile(r'\b(?:один|два|три|четыре|пять|шесть|семь|восемь|девять|десять|сто|двести|триста|четыреста|пятьсот)\b',re.I)

def new_spans(text):
    base=set(base_spans(text))
    for m in WORD_PREFIX.finditer(text):
        base.add(m.span())
    for a,b in tuple(base):
        if not text[a:b].lstrip().isdigit() and not re.fullmatch(r'\d+(?:[.,]\d+)+',text[a:b]):
            continue
        ends=[b]
        extension=EXT2.match(text,b)
        if extension:
            ends.append(extension.end())
            base.add((a,extension.end()))
        for end in ends:
            match=FULL_SUFFIX.match(text,end)
            if match:
                stop=match.end()
                base.add((a,stop))
                if text[stop-1]=='.':
                    base.add((a,stop-1))
                if text[stop:stop+4].lower()=='/мес':
                    base.add((a,stop+4))
                partial=re.search(r'\.?\s*(?:руб\w*|р\b|₽)',match[0],re.I)
                if partial and match[0][:partial.start()].strip():
                    base.add((a,end+partial.start()))
    return sorted((l,r) for l,r in base if text[l:r].strip()==text[l:r])

def new_sparse(d, prefix, raw,l,r,p,n,vertical,amount,short):
    base_sparse(d,prefix,raw,l,r,p,n,vertical,amount,short)
    cl=re.split(r'[!?;\n]|\.(?!\d)',l)[-1]
    cr=re.split(r'[!?;\n]|(?<!\d)[.]',r)[0]
    shape=re.sub(r'\d+', 'D', raw.lower())
    shape=re.sub(r'\s+', ' ', shape)
    for text, role, width in [(cl,'a',35),(cr,'b',35),(p,'c',60),(n,'d',60)]:
        text=re.sub(r'\s+', ' ',text.strip())
        text=text[-width:] if role=='a' else text[:width]
        for m in re.finditer(r'[а-яa-z]+|[#?]',text):
            token=m[0]
            if len(token)>3:
                for j in range(len(token)-2):
                    d['sub'+role+token[j:j+3]]=0.32
                for j in range(len(token)-3):
                    d['sub'+role+token[j:j+4]]=0.4
            if len(token)>1 and role in ('a','b'):
                d[vertical+'cl'+role+token[:5]]=0.52
                d[shape+'cl'+role+token[:5]]=0.45
    lw=solve.words(cl)[-3:]
    rw=solve.words(cr)[:3]
    s=' '.join(lw[-2:])+' @ '+' '.join(rw[:2])
    d['around'+s]=0.85
    for word in lw+rw:
        if len(word)>2:
            d['near'+word[:5]]=0.5
    for half in [''.join(l[-13:])+'@','@'+r[:13]]:
        for size in (3,4,5):
            for i in range(len(half)-size+1):
                d['position'+half[i:i+size]]=0.6
    d['rawshape'+vertical+shape]=1
    d['rawshape'+shape]=1
    if shape=='D':
        d['number'+vertical+raw]=0.8
        d['number'+raw]=0.5

solve.spans=new_spans
solve.sparse_features=new_sparse

def load_features():
    if Path('richer_features.pkl').exists():
        with open('richer_features.pkl','rb') as file:
            return pickle.load(file)
    rows=solve.train+solve.val+solve.test
    parts=[[],[],[],[],[],[]]
    encoder=FeatureHasher(n_features=2**20,input_type='dict',dtype=np.float32)
    for i in range(0,len(rows),800):
        D,N,y,g,v,l=solve.vector_rows(rows[i:i+800],i)
        parts[0].append(encoder.transform(D))
        for j,x in enumerate((N,y,g,v,l),1):
            parts[j].append(x)
        if i%4000==0:
            print('features',i,len(rows),flush=True)
    X=vstack(parts[0],format='csr')
    keep=np.bincount(X.indices,minlength=X.shape[1])>=4
    X=X[:,keep].tocsr()
    result=(X,*[np.concatenate(arr) for arr in parts[1:]])
    with open('richer_features.pkl','wb') as file:
        pickle.dump(result,file,protocol=5)
    return result

def main():
    X,N,y,g,v,l=load_features()
    n=len(solve.train)
    nv=n+len(solve.val)
    m=(g>=n)&(g<nv)
    fit_rows=g<n
    oof=np.zeros((2,len(g)),np.float32)
    strata=[r['vertical']+str(r['target']!='NONE') for r in solve.train]
    folds=StratifiedKFold(n_splits=5,shuffle=True,random_state=763)
    with threadpool_limits(limits=4):
        occurrences=Counter(zip(g[y],v[y]))
        weights=np.array([1/occurrences[gi,p] if yes else 1 for gi,p,yes in zip(g,v,y)],np.float32)
        for j,(train,hold) in enumerate(folds.split(solve.train,strata)):
            tr=np.isin(g,train)
            h=np.isin(g,hold)
            for z,c in enumerate((0.28,2.4)):
                model=LogisticRegression(C=c,solver='liblinear',max_iter=150,random_state=22)
                model.fit(X[tr],y[tr],sample_weight=weights[tr])
                oof[z,h]=model.decision_function(X[h])
                oof[z,~fit_rows]+=model.decision_function(X[~fit_rows])/5
            print('text fold',j,flush=True)
        pp=oof.mean(axis=0)
        solve.evaluate(solve.val,*solve.best_predictions(g[m]-n,pp[m],v[m],len(solve.val)),tag='richer text')
        del X
        base=solve.competition(pp,g,v,l)
        Z=np.column_stack((N,base,oof[0],oof[1]))
        configs=[(21,400,.055,20,2),(38,380,.05,24,4),(55,360,.043,26,4)]
        output=[]
        for idx,(leaves,steps,rate,minimum,l2) in enumerate(configs):
            model=HistGradientBoostingClassifier(max_iter=steps,learning_rate=rate,max_leaf_nodes=leaves,
                                                min_samples_leaf=minimum,l2_regularization=l2,early_stopping=False,random_state=13)
            model.fit(Z[fit_rows],y[fit_rows])
            proba=model.predict_proba(Z[~fit_rows])[:,1]
            output.append(proba)
            solve.evaluate(solve.val,*solve.best_predictions(g[m]-n,proba[:m.sum()],v[m],len(solve.val)),tag=f'richer tree {idx}')
            np.savez('richer_predictions.npz',tree=np.stack(output),text=pp,g=g,v=v,l=l)

if __name__=='__main__':
    main()
