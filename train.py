from pathlib import Path
import argparse, hashlib, json
import sklearn
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, VotingRegressor, StackingRegressor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from schema import FIELDS
BASE=Path(__file__).resolve().parent

def generate(path=BASE/"properties.csv"):
    r=np.random.default_rng(42); n=2500
    d={}
    for k,label,lo,hi,sample in FIELDS:
        if isinstance(lo,list): d[k]=r.choice(lo,n)
        elif k in ('garage','pool','garden'): d[k]=r.integers(0,2,n)
        else: d[k]=r.uniform(lo,hi,n)
    d.update(latitude=r.uniform(12.75,13.2,n),longitude=r.uniform(77.4,77.85,n),area=r.integers(500,4001,n),distance=r.uniform(1,30,n),benchmark=r.uniform(3000,14000,n),year=r.integers(1980,2027,n),bedrooms=r.integers(1,6,n),bathrooms=r.integers(1,5,n),amenities=r.integers(0,21,n),income=r.uniform(300000,3000000,n),tax=r.uniform(.2,2,n),crime=r.uniform(0,15,n),aqi=r.uniform(30,180,n),noise=r.uniform(35,90,n))
    d['rooms']=d['bedrooms']+d['bathrooms']+1; d['ratio']=d['rooms']/d['area']
    x=pd.DataFrame(d)
    factor=x['condition'].map({'New':1.08,'Good':1,'Average':.9,'Poor':.78})*x['type'].map({'Villa':1.12,'Apartment':1,'Independent House':1.05})
    y=x.area*x.benchmark*factor*(1-.004*x.distance)*(1-.003*(2026-x.year)) + 200000*x.garage+350000*x.pool+150000*x.garden+15000*x.amenities+r.normal(0,250000,n)
    x['price']=y.clip(lower=100000)
    x.to_csv(path,index=False)

def train(dataset=BASE/'properties.csv', out=BASE/'artifacts', *, dataset_kind='synthetic'):
    dataset, out = Path(dataset), Path(out)
    if not dataset.exists():
        if dataset_kind != 'synthetic': raise FileNotFoundError(dataset)
        generate(dataset)
    names=[f[0] for f in FIELDS]
    df=pd.read_csv(dataset)
    required=set(names)-{'ratio'} | {'price'}
    if not required.issubset(df.columns): raise ValueError(f'Missing columns: {sorted(required-set(df.columns))}')
    if len(df)<100: raise ValueError('Training requires at least 100 rows.')
    if df[list(required)].isna().any().any(): raise ValueError('Clean missing values first.')
    for k, label, lo, hi, sample in FIELDS:
        if k=='ratio': continue
        if isinstance(lo,list):
            if not df[k].isin(lo).all(): raise ValueError(f'Invalid category in {k}')
        else:
            df[k]=pd.to_numeric(df[k],errors='raise')
            if not df[k].between(lo,hi).all(): raise ValueError(f'Out-of-range {k}')
    df['price']=pd.to_numeric(df.price,errors='raise')
    if not np.isfinite(df.price).all() or (df.price<=0).any(): raise ValueError('Price must be positive and finite.')
    if (df.rooms < df.bedrooms+df.bathrooms).any(): raise ValueError('Inconsistent room counts.')
    df['ratio']=df.rooms/df.area
    if df.duplicated(subset=names).any(): raise ValueError('Remove duplicate feature rows before splitting.')
    X=df[names]; y=df.price
    a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42)
    a,cal,c,cy=train_test_split(a,c,test_size=.25,random_state=43)
    prep=lambda: ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['condition','type'])],remainder='passthrough')
    models={'Random Forest':RandomForestRegressor(n_estimators=80,random_state=42,n_jobs=2),'Gradient Boosting':GradientBoostingRegressor(random_state=42),'Extra Trees':ExtraTreesRegressor(n_estimators=80,random_state=42,n_jobs=2)}
    models['Stacking Regressor']=StackingRegressor([(str(i),clone(m)) for i,m in enumerate(models.values())],final_estimator=Ridge(alpha=1),cv=5,n_jobs=1)
    models['Voting Regressor']=VotingRegressor([(str(i),m) for i,m in enumerate(list(models.values())[:3])])
    fitted={}; metrics=[]
    for name,model in models.items():
        pipe=make_pipeline(prep(),model); pipe.fit(a,c); pred=pipe.predict(b); fitted[name]=pipe
        metrics.append(dict(model=name,r2=round(r2_score(d,pred),4),mae=round(mean_absolute_error(d,pred)),rmse=round(mean_squared_error(d,pred)**.5)))
    from sklearn.inspection import permutation_importance
    importance=permutation_importance(fitted['Stacking Regressor'],b,d,n_repeats=3,random_state=42,n_jobs=1).importances_mean
    analysis={'actual':d.tolist(),'predicted':fitted['Stacking Regressor'].predict(b).tolist(),'importance':dict(zip(names,importance.tolist()))}
    res=np.sort(np.abs(cy-fitted['Stacking Regressor'].predict(cal)))
    q=float(res[min(len(res)-1,int(np.ceil((len(res)+1)*.90))-1)])
    analysis['coverage']=float(np.mean(np.abs(d-fitted['Stacking Regressor'].predict(b))<=q))
    report={'model_version':'1.0.0','dataset_kind':dataset_kind,'dataset_sha256':hashlib.sha256(dataset.read_bytes()).hexdigest(),'rows':len(df),'train_rows':len(a),'calibration_rows':len(cal),'test_rows':len(b),'nominal_coverage':0.90,'observed_test_coverage':analysis['coverage'],'metrics':metrics,'sklearn_version':sklearn.__version__}
    out.mkdir(parents=True,exist_ok=True)
    joblib.dump({'models':fitted,'metrics':metrics,'analysis':analysis,'q':q,'report':report,'ranges':{k:[float(a[k].min()),float(a[k].max())] for k in a.select_dtypes('number')}},out/'models.joblib',compress=3)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(pd.DataFrame(metrics).to_string(index=False))
    return report
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Train reproducible property valuation ensembles.')
    parser.add_argument('--dataset',type=Path,default=BASE/'properties.csv')
    parser.add_argument('--output',type=Path,default=BASE/'artifacts')
    parser.add_argument('--dataset-kind',choices=['synthetic','user-supplied'],default='synthetic')
    args=parser.parse_args()
    train(args.dataset,args.output,dataset_kind=args.dataset_kind)
