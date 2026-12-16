import bisect
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

ROOT = Path(os.environ.get('AVITO_CSV_DIR', 'data'))
VERTICALS = ['Goods', 'Transport', 'Realty', 'Services']

def read(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row['payload'] = json.loads(row['payload'])
    return rows

train = read('train.csv')
val = read('val.csv')
test = read('test.csv')

positive_targets = [row['target'].lower().strip() for row in train if row['target'] != 'NONE']
suffixes = Counter(re.split(r'\d+', target)[-1] for target in positive_targets if re.search(r'\d',target))
suffixes.update(['₽', ' руб.', ' рублей', ' тысячи', ' тыс.', 'к', 'k', ' т.р.', 'т.р.', ' т.р', ' млн.', ' руб', ' р.', 'т.','т','тыс',' р','р','р.',' тыс р.', ' тысячами','млн',' млн рублей'])
SUFFIX = re.compile('(?:' + '|'.join(re.escape(s) for s in sorted(suffixes, key=len, reverse=True) if s) + ')', re.I)
WORD = (r'один|одна|одну|две|два|три|четыре|пять|шесть|семь|восемь|девять|десять|'
        r'\w{2,10}надцать|двадцать|тридцать|сорок|\w{3,7}десят|девяносто|сто|'
        r'двести|триста|четыреста|\w{3,7}сот|полтора|полторы|тыс\w{0,4}|'
        r'мил[ьл]?ли?он\w{0,2}|миллион\w{0,2}|полмиллиона|млн|лям\w{0,3}|'
        r'сотк[аиуе]|десятк[аиуе]|полтинник|лимон|двестиписят|пару|единичку|пят[её]рку|рубл\w{1,3}')
WORDS = re.compile(r'(?<!\w)(?:' + WORD + r')(?!\w)(?:[ \t\u00a0]+(?:' + WORD + r')(?!\w)){0,5}', re.I)
DIGIT = re.compile(r'\d+')
GAP = r'[ \u00a0\u202f\t]+'
EXT = re.compile(r'(?:[.,]\d+|' + GAP + r'\d{3}(?!\d)|[ \u00a0.]*[мМ](?:лн|ил|л)?[. \u00a0]*\d{2,3}(?!\d)|' + GAP + r'[оОoO]{3}(?!\w))',re.I)
PLACEHOLDER = re.compile(r'<[^<>\n]{1,100}>|\\u[0-9a-fA-F]{4}|https?://\S+')
WORDTOK = re.compile(r'[a-zа-яё]+|#|[^\w\s]',re.I)

def spans(text):
    blocks = [(m.start(),m.end()) for m in PLACEHOLDER.finditer(text)]
    seen = set()
    for m in DIGIT.finditer(text):
        start, end = m.span()
        if any(left <= start < right for left, right in blocks):
            continue
        ends = [end]
        while len(ends)<5 and (tail := EXT.match(text, ends[-1])):
            ends.append(tail.end())
        for e in ends:
            seen.add((start,e))
            for suf in SUFFIX.finditer(text, e):
                if suf.start()!=e:
                    break
                se=suf.end()
                if (se==len(text) or not text[se].isalpha() or text[se-1] in '₽$€./') and text[e:se].strip():
                    seen.add((start,se))
                    # Common shorter price variants such as '500 тыс' in '500 тыс рублей'
                    cut = re.match(r'\s*[^\s.]+',text[e:se])
                    if cut and cut.end() < se-e:
                        seen.add((start,e+cut.end()))
                    if text[se-1] == '.':
                        seen.add((start,se-1))
                break
            # Alternatives ending in a known suffix whose longer match extends into a word
            for short in re.finditer(r'(?i)^\s*(?:тыс(?:яч[аиу]?)?|млн|мл|мил|тр|т|р|руб(?:л[еяйиь]+)?|[кk]|[₽$€])\b',text[e:e+25]):
                se=e+short.end()
                seen.add((start,se))
    for m in WORDS.finditer(text):
        words=list(re.finditer(r'\S+',m[0]))
        for i, start in enumerate(words):
            for end in words[i:]:
                seen.add((m.start()+start.start(),m.start()+end.end()))
    return sorted((a,b) for a,b in seen if text[a:b].strip()==text[a:b])

RULES = {
    'offer':r'заб(?:ер|ир|ра)|куп(?:лю|им|ить)|возьм|беру|сним(?:у|ем|ать)|приобрет|оформ(?:лю|им)|закаж',
    'accept':r'устро|подойд|подош|соглас|готов|рассмотр|приемлем|приемли|приемл|нормаль',
    'bargain':r'уступ|торг|скин|сниз|договор|отда|продад|сдела(?:ете|йт|ем)|отпуст|возьмет|возьмете',
    'budget':r'бюджет|макс|потолок|рассчитыва|расчитыва|в наличии|на руках|могу предлож|могу дат|могу заплат|предлож|располага|выдел|есть только|не больше|не более',
    'ask':r'сколько|стоимост|\bцен\w*|поч[её]м|дорог|дешев',
    'trade':r'обмен|доплат|поменят|бартер|меняю|ключ в ключ',
    'shipping':r'достав|пересыл|отправ|почт[ауы]|авит\w*',
    'otherprice':r'покупал|взял за|продавал|продают|продается|стоит|брал|купил|взяли|покупа[юе]|наш[её]л|оцен|выстав|рыно[кч]|стоят',
    'no':r'\bнет\b|не интерес|не готов|не устро|не подойдет|не буду|не могу|не получит|не рассматри|не соглас|отка[зж]',
    'cash':r'налич|\bнал\b|деньг|перевод',
    'unit':r'^\s*[- ]*(?:г(?:од|\.|\b)|км|кг|см|мм|метр|штук|шт\b|час|минут|этаж|комнат|соток|литр|человек|мест|процент|%|квадрат|лошад|[xх×*:]\s*\d)',
    'month':r'^\s*(?:январ|феврал|март|апрел|ма[йяе]|июн|июл|август|сентябр|октябр|ноябр|декабр)',
    'discount':r'скид|уступ|сниз|подвин|сбав|скин',
    'greeting':r'здрав|привет|добры[ей]|доброго|день добрый|доброе|ассал',
    'measure':r'пробег|размер|габарит|ширин|диаметр|длина|длиной|высот|вес|площад|объем|комплект|год выпуск',
    'schedule':r'сегодня|завтра|утром|вечером|прие[зх]|подъе|приду|сейчас',
    'rate':r'помесяч|в месяц|ежемесяч|в сутки|в день|в час|за час|за день',
    'listing':r'объявлен|указан|написан',
    'days':r'^\s*(?:дн[яеё]|день|недел|месяц|суток|сутки)',
    'refusal':r'^\s*(?:нет|дорого|мало|не интерес|не устра|не готов|не вариант|не подхо|не возмож|минимум|край|без торга|окончат)',
}
RULES = {k:re.compile(v,re.I) for k,v in RULES.items()}
VERT = {v:i for i,v in enumerate(VERTICALS)}
MULT = re.compile(r'кк|млн|мил|мл|лям|лимон|\bм\b',re.I)
THOUSAND = re.compile(r'ты|тр|(?:^|\s)т\b|[кk]|т\.р|т\.\s*р|^т$',re.I)
NORMNUM = re.compile(r'\d+(?:[.,]\d+|[ \u00a0\u202f]\d{3}(?!\d))*')
MASKDIGITS = re.compile(r'\d+(?:[.,]\d+)*')
RANGE = re.compile(r'(?:^|\s)(?:до|от|между)\s*$|\d\s*[-–—/]\s*$')
ACCEPT_LEFT = re.compile(r'(?:\bза|\bв|\bдо|\bпо|бюджет|максимум|\bесть|предложить|\bдам)\s*[:,-]?\s*$',re.I)
RANGE_RIGHT = re.compile(r'^\s*(?:[-–—/]\s*\d|до\s*\d|и\s+\d)',re.I)
PRICE_LAST = re.compile(r'^\s*[?!.,…\s)]*$')
CURRENCY = re.compile(r'[₽$€]|руб|\bр\b|^р\.?$',re.I)
PUNCT = re.compile(r'^\s*[,.:;?!]')

def number(raw):
    m = NORMNUM.search(raw)
    if not m:
        table={'сотку':100,'полтинник':50,'тысячу':1000,'тыща':1000,'тыщу':1000,'полмиллиона':500000,'полтора':1.5}
        text=raw.lower()
        return (1000000 if MULT.search(text) else table.get(text.split()[0],0)), (1 if MULT.search(text) else 0)
    n=m[0]
    suffix=raw[m.end():]
    normalized=re.sub(r'\s','',n)
    groups=re.split(r'[.,]',normalized)
    grouped=len(groups)>1 and all(len(g)==3 for g in groups[1:])
    v = float(''.join(groups) if grouped else '.'.join(groups[:2]))
    mult=2 if MULT.search(suffix) or re.match(r'м\d',suffix,re.I) else (1 if THOUSAND.search(suffix) else 0)
    # A decimal followed by three digits may denote a compact million price.
    return v*(1000**mult), mult

def implied(v, vertical):
    if not v:
        return v
    if vertical in ('Transport','Realty'):
        if v<15 and (vertical=='Realty' or v!=int(v)):
            return v*1e6
        if v<2000:
            return v*1000
    return v

def logarithm(v):
    return math.log1p(min(max(v,0),1e18))

def sanitize(text):
    return PLACEHOLDER.sub(' § ', text.lower().replace('ё','е'))

def mask(text):
    return MASKDIGITS.sub('#',text)

def words(text):
    return WORDTOK.findall(text)

def sparse_features(d, prefix, value, left, right, prev, nxt, vertical, nums, short):
    # Character fragments on either side encode inflection and common typos.
    for side, ctx in [('l',left),('r',right)]:
        ctx=re.sub(r'\s+',' ',ctx)
        ctx=('^'+ctx if side=='l' else ctx+'$')
        for n in range(1,16):
            fragment = ctx[-n:] if side=='l' else ctx[:n]
            if len(fragment)==n:
                d[prefix+side+fragment]=0.75
    for key, ctx, rev, lim, scale in (
        ('l',left,True,19,1),('r',right,False,19,1),
        ('p',prev,False,18,0.55),('n',nxt,False,18,0.55),
    ):
        tokens=words(ctx)
        if rev:
            tokens=tokens[::-1]
        for j,t in enumerate(tokens[:lim]):
            d[prefix+key+'w'+t]=scale
            if j<5 and key in ('l','r'):
                d[prefix+key+str(j)+t]=scale
            if len(t)>4:
                d[prefix+key+'s'+t[:4]]=scale*0.6
                d[prefix+key+'s'+t[:6]]=scale*0.55
            if j and j<lim-1:
                d[prefix+key+'b'+tokens[j-1]+' '+t]=scale*0.8
                if j<5 and key in ('l','r'):
                    d[prefix+key+'b'+str(j)+tokens[j-1]+' '+t]=scale*0.7
    form = re.sub(r'\d', '0', value.lower())
    magnitude=str(min(9,int(math.log10(max(nums,1)))))
    for feature in ('form='+form, 'vertical='+vertical, 'mag='+magnitude,
                    vertical+'mag='+magnitude, vertical+'form='+form):
        d[prefix+feature]=1
    if short:
        for feature in ('form='+form,'short',vertical+'mag='+magnitude):
            d[prefix+'short'+feature]=1
    lw=words(left)[-1:] or ['^']
    rw=words(right)[:1] or ['$']
    d[prefix+'bracket='+lw[0]+' '+rw[0]]=1
    d[prefix+vertical+'bracket='+lw[0]+' '+rw[0]]=0.75
    for side, word in [('L',lw[0]),('R',rw[0])]:
        d[prefix+side+vertical+word]=0.75
        d[prefix+side+form+word]=0.6

def vector_rows(rows, group_start=0):
    sparse=[]; numeric=[]; labels=[]; indexes=[]; values=[]; locations=[]
    for gi,row in enumerate(rows,group_start):
        messages=row['payload']
        texts=[m['text'] for m in messages]
        clean=[sanitize(t) for t in texts]
        masked=[mask(t) for t in clean]
        sellers=[i for i,m in enumerate(messages) if m['side']]
        buyers=[i for i,m in enumerate(messages) if not m['side']]
        vertical=row['vertical']
        candidates = [(i,a,b,*number(texts[i][a:b])) for i in buyers for a,b in spans(texts[i])]
        if not candidates:
            continue
        numeric_sellers=[number(x[0])[0] for i in sellers for x in NORMNUM.finditer(clean[i])]
        ns=[implied(n,vertical) for n in numeric_sellers if n>0]
        ns=np.log1p(np.array(ns,dtype=float))
        implied_buyers=np.log1p(np.array([implied(n,vertical) for _,_,_,n,_ in candidates]))
        implied_loci=defaultdict(list)
        for j,(i,a,b,n,mult) in enumerate(candidates):
            implied_loci[i,a].append(implied_buyers[j])
        raw_counts=Counter(texts[i][a:b] for i,a,b,_,_ in candidates)
        lengths=Counter(i for i,_,_,_,_ in candidates)
        for cid,(i,a,b,num,mult) in enumerate(candidates):
            text=texts[i]
            raw=text[a:b]
            norm=raw.lower()
            left0=text[max(0,a-300):a].lower().replace('ё','е')
            right0=text[b:b+300].lower().replace('ё','е')
            left=mask(sanitize(left0))
            right=mask(sanitize(right0))
            sp=bisect.bisect_left(sellers,i)
            pi=sellers[sp-1] if sp else -1
            ni=sellers[sp] if sp<len(sellers) else -1
            prev=masked[pi][:500] if pi>=0 else ''
            nxt=masked[ni][:500] if ni>=0 else ''
            premsg=masked[i-1][:500] if i>0 else ''
            nextmsg=masked[i+1][:500] if i+1<len(texts) else ''
            length=len(text)
            wordcount=len(words(masked[i]))
            short=wordcount<6
            sparse_row={}
            sparse_features(sparse_row,'',raw,left,right,prev,nxt,vertical,num,short)
            plainnum = (NORMNUM.match(raw) or [''])[0]
            sentence_l=re.split(r'[!?;\n]|\.(?!\d)',left0)[-1]
            sentence_r=re.split(r'[!?;\n]|(?<!\d)\.',right0)[0]
            logv=implied_buyers[cid]
            nt=[x for site, vv in implied_loci.items() if site!=(i,a) for x in vv]
            vals=(
                [float(vertical==v) for v in VERTICALS] +
                [len(raw),len(plainnum),len(raw)-len(plainnum),mult,num==int(num),logarithm(num),logv,len(re.findall(r'\d',raw)),
                 raw[0].isdigit(), raw[0].isupper(), raw[-1].isupper(), raw[-1].isdigit(), ' ' in raw, '\u00a0' in raw,
                 ',' in raw,'.' in raw, bool(CURRENCY.search(norm)),bool(RANGE.search(left0)),bool(RANGE_RIGHT.search(right0)),
                 bool(ACCEPT_LEFT.search(left0)),bool(PRICE_LAST.search(right0)),bool(PUNCT.search(right0)),
                 bool(re.search(r'^\s*\?',right0)),bool(re.search(r'\?\s*$',text)), bool(re.search(r'(?i)^[.,]\d|^\s+\d{3}(?!\d)',right0)),
                 bool(re.search(r'\d[.,]\s*$',left0)),bool(re.search(r'\d\s$',left0)),a>0 and text[a-1].isalpha(),
                 b<len(text) and text[b].isalpha(),a>0 and text[a-1].isdigit(),b<len(text) and text[b].isdigit(),
                 bool(re.search(r'^\s*[-–—]?\s*(?:\d|[a-zа-я])',right0)),
                 len(text[:a].rstrip()), len(text[b:].strip()), a/max(1,length),b/max(1,length),
                 len(sentence_l),len(sentence_r),wordcount,length,short,sum(c.isalpha() for c in text),len(messages),
                 len(buyers),len(sellers),i,i/max(1,len(texts)-1),buyers.index(i),len(buyers)-buyers.index(i)-1,
                 i-pi if pi>=0 else -1,ni-i if ni>=0 else -1,
                 len(candidates),len(implied_loci),lengths[i],raw_counts[raw],
                 len(implied_loci[i,a]),cid, logv-max(nt,default=logv),sum(z>logv+0.001 for z in nt),
                 sum(abs(z-logv)<0.001 for z in nt), len(ns),logv-max(ns,default=logv),logv-min(ns,default=logv),
                 min(abs(ns-logv),default=9),sum(abs(ns-logv)<0.015),sum(ns>logv),
                 num>=1900 and num<=2035,num%10==0,num%100==0,num%1000==0,num<31,
                 bool(re.search(r'\d\s*[:xх×/]\s*$',left0)),bool(re.search(r'^\s*[:xх×/]\s*\d',right0)),
                 bool(re.search(r'\b(?:за|до|по|в)\s*$',left0)),bool(re.search(r'\bна\s*$',left0)),
                 bool(re.search(r'^\s*за\b',right0)),bool(re.search(r'^\s*рубл',right0)),
                 bool(re.search(r'^(?:[а-яa-z])',right0)),bool(re.search(r'^\s*(?:тыс|млн|т\.?р|[₽$€])',right0))]
            )
            contexts=(left0[-45:],right0[:45],sentence_l[-130:],sentence_r[:130],clean[i][:1200],prev,nxt,premsg,nextmsg)
            for ri,(kind,rule) in enumerate(RULES.items()):
                for k,ctx in enumerate(contexts):
                    found=bool(rule.search(ctx))
                    vals.append(found)
                    if found and k in (0,1,4,5,6):
                        sparse_row['rule'+str(k)+kind]=0.85
                        sparse_row[vertical+'rule'+str(k)+kind]=0.5
            sparse.append(sparse_row)
            numeric.append(vals)
            labels.append(raw == row.get('target'))
            indexes.append(gi)
            values.append(raw)
            locations.append((i,a,b,logv))
    return sparse,np.asarray(numeric,np.float32),np.asarray(labels),np.asarray(indexes),np.asarray(values,object),np.asarray(locations,np.float32).reshape((-1,4))

def coverage(rows,g,values):
    targets=[r['target'] for r in rows]
    covered={gi for gi,v in zip(g,values) if v==targets[gi]}
    pos=[r['target'] for r in rows if r['target']!='NONE']
    missing=[r['target'] for i,r in enumerate(rows) if i not in covered and r['target']!='NONE']
    print('coverage',len(covered),len(pos),'missing',Counter(missing).most_common(48),flush=True)

def competition(pred, gn, vals, loc):
    offsets=np.r_[0,np.flatnonzero(gn[1:]!=gn[:-1])+1,len(gn)]
    output=np.empty((len(gn),21),np.float32)
    for s,e in zip(offsets[:-1],offsets[1:]):
        scores=pred[s:e]
        l=loc[s:e]
        v=vals[s:e]
        for i,(p,(mi,a,b,n)) in enumerate(zip(scores,l)):
            same=(l[:,0]==mi)&(l[:,1]==a)
            intersect=(l[:,0]==mi)&(l[:,1]<b)&(l[:,2]>a)
            other=v!=v[i]
            diff=scores[other]
            alt=scores[other&intersect]
            alt2=scores[other&~intersect]
            higher=scores[other&~intersect&(l[:,3]>n+0.008)]
            lower=scores[other&~intersect&(l[:,3]<n-0.008)]
            maxima=[float(np.max(sc,initial=-12)) for sc in (diff,alt,alt2,higher,lower,scores[~intersect&(l[:,0]==mi)],scores[~intersect&(l[:,0]<mi)],scores[~intersect&(l[:,0]>mi)],scores[~other&~same])]
            output[s+i]=[p,*maxima,*(p-x for x in maxima[:5]),sum(diff>p),sum(alt>p),
                         sum(higher>0),sum(lower>0),sum(scores>0),sum(~other)]
    return output

def best_predictions(g,p,values,size):
    out=np.full(size,'NONE',object)
    score=np.full(size,-99.)
    for i,x,v in zip(g,p,values):
        if x>score[i]:
            out[i]=v
            score[i]=x
    return out,score

def evaluate(rows,out,scores,thresholds=None,tag=''):
    tgt=np.array([x['target'] for x in rows])
    vert=np.array([x['vertical'] for x in rows])
    metrics={}
    final={}
    for cat in VERTICALS:
        m=vert==cat
        mscore=scores[m]
        gt=tgt[m]
        cp=out[m]==gt
        t=(gt!='NONE').sum()
        if thresholds is None:
            order=np.argsort(mscore)[::-1]
            s=mscore[order]
            c=np.cumsum((cp & (gt!='NONE'))[order])
            ps=np.arange(1,len(c)+1)
            fs=2*c/(ps+t)
            eligible=np.flatnonzero((np.r_[s[1:]<s[:-1],True]) & (s>-90))
            k=eligible[np.argmax(fs[eligible])]
            th=s[k]
        else:
            th=thresholds[cat]
        pred=mscore>=th
        c=(cp&pred&(gt!='NONE')).sum()
        pp=pred.sum()
        metrics[cat]=(round(2*c/(pp+t),6),round(float(th),6),int(c),int(pp),int(t))
        final[cat]=float(th)
    print(tag,round(np.mean([v[0] for v in metrics.values()]),6),metrics,flush=True)
    return final

def main():
    import pickle
    if Path('features.pkl').exists():
        with open('features.pkl','rb') as f:
            X,N,y,g,v,l=pickle.load(f)
    else:
        D,N,y,g,v,l=vector_rows(train+val+test)
        coverage(train,g[g<len(train)],v[g<len(train)])
        print('vectorizing',len(D),N.shape,flush=True)
        vec=DictVectorizer(dtype=np.float32,sort=False)
        X=vec.fit_transform(D)
        del D
        keep=np.asarray((X!=0).sum(axis=0)).ravel()>=3
        X=X[:,keep].tocsr()
        print('design',X.shape,X.nnz,flush=True)
        with open('features.pkl','wb') as f:
            pickle.dump((X,N,y,g,v,l),f,protocol=5)
    nv=len(train)+len(val)
    oof = np.zeros(len(g),np.float32)
    text_result=np.zeros(len(g),np.float32)
    threshold_strata = [r['vertical'] + str(r['target']!='NONE') for r in train]
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=327).split(train,threshold_strata))
    with threadpool_limits(limits=4):
        for j,(fit,hold) in enumerate(folds):
            tr=np.isin(g,fit); ev=np.isin(g,hold)
            model=LogisticRegression(C=1.4,solver='liblinear',max_iter=200,random_state=22)
            model.fit(X[tr],y[tr])
            oof[ev]=model.decision_function(X[ev])
            text_result[g>=len(train)]+=model.decision_function(X[g>=len(train)])/len(folds)
            print('text fold',j,flush=True)
        oof[g>=len(train)]=text_result[g>=len(train)]
        comp=competition(oof,g,v,l)
        m=(g>=len(train))&(g<nv)
        evaluate(val,*best_predictions(g[m]-len(train),oof[m],v[m],len(val)),tag='text')
        Z=np.column_stack((N,comp))
        pot=[]
        for j,(max_leaves,iterations,rate,minimum,l2) in enumerate([(15,350,.07,26,2),(31,370,.055,23,4),(47,340,.045,33,5)]):
            model=HistGradientBoostingClassifier(max_iter=iterations,learning_rate=rate,max_leaf_nodes=max_leaves,
                                                min_samples_leaf=minimum,l2_regularization=l2,early_stopping=False,random_state=13)
            tr=g<len(train)
            model.fit(Z[tr],y[tr])
            probs=model.predict_proba(Z[~tr])[:,1]
            out,score=best_predictions(g[m]-len(train),probs[:m.sum()],v[m],len(val))
            evaluate(val,out,score,tag=f'tree {j}')
            pot.append(probs)
        np.savez('predictions.npz',tree=np.stack(pot), text=oof,g=g,v=v,l=l)

if __name__=='__main__':
    main()
