import pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import solve

def main():
    n=len(solve.train)
    nv=n+len(solve.val)
    with open('features.pkl','rb') as file:
        _,N,y,g,v,l=pickle.load(file)
    base=np.load('predictions.npz',allow_pickle=True)
    oof=base['text']
    X=np.column_stack((N,solve.competition(oof,g,v,l)))
    actual=[r['vertical'] for r in solve.train+solve.val+solve.test]
    vr=np.asarray([actual[i] for i in g])
    m=(g>=n)&(g<nv)
    tr=g<n
    scores=base['tree'].mean(axis=0)
    specialized=scores.copy()
    with threadpool_limits(limits=4):
        for cat in ('Services','Realty'):
            is_cat=vr==cat
            fit_rows=tr&(is_cat | (vr=='Goods') | (vr=='Realty') | (vr=='Services') | (oof>-4))
            weights=np.select([is_cat[fit_rows],vr[fit_rows]=='Transport'],[3.5,.45],default=1.25)
            classifier=HistGradientBoostingClassifier(max_iter=270,learning_rate=.06,max_leaf_nodes=25,
                                                      min_samples_leaf=17,l2_regularization=5,early_stopping=False)
            classifier.fit(X[fit_rows],y[fit_rows],sample_weight=weights)
            where=is_cat[g>=n]
            scores_new=classifier.predict_proba(X[~tr & is_cat])[:,1]
            specialized[where]=scores_new
            p=.5*scores[where]+.5*scores_new
            scores[where]=p
            print(cat,'trained',flush=True)
    solve.evaluate(solve.val,*solve.best_predictions(g[m]-n,scores[:m.sum()],v[m],len(solve.val)),tag='specialist blend')
    solve.evaluate(solve.val,*solve.best_predictions(g[m]-n,specialized[:m.sum()],v[m],len(solve.val)),tag='specialist')
    np.savez('specialized_predictions.npz',tree=np.stack([scores]),g=g,v=v)

if __name__=='__main__':
    main()
