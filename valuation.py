from pathlib import Path
import math
import pandas as pd

from schema import FIELDS, INTEGERS
BASE=Path(__file__).resolve().parent


def predict(values, bundle):
    if not isinstance(values, dict): raise ValueError('A JSON object is required.')
    row={}
    for k,label,lo,hi,sample in FIELDS:
        if k=='ratio': continue
        if isinstance(lo,list):
            v=values.get(k,'')
            if v not in lo: raise ValueError(label+' is invalid.')
        else:
            try: v=float(values.get(k,''))
            except (ValueError,TypeError): raise ValueError(label+' must be a number.')
            if not math.isfinite(v) or not lo<=v<=hi or (k in INTEGERS and not v.is_integer()): raise ValueError(label+' is out of range or not a whole number where required.')
        row[k]=v
    if row['area'] <= 0: raise ValueError('Area must be positive.')
    if row['rooms']<row['bedrooms']+row['bathrooms']: raise ValueError('Total rooms must include bedrooms and bathrooms.')
    row['ratio']=row['rooms']/row['area']; x=pd.DataFrame([row]); predictions={n:max(0,float(m.predict(x)[0])) for n,m in bundle['models'].items()}
    areas=sorted(set([500,1000,1500,2000,2500,3000,4000,row['area']]))
    scenarios=pd.DataFrame([dict(row,area=a,ratio=row['rooms']/a) for a in areas]); curve=bundle['models']['Stacking Regressor'].predict(scenarios).clip(min=0).tolist()
    price=predictions['Stacking Regressor']; model=bundle['models']['Stacking Regressor']
    scenarios2={}
    for key in ['garage','pool','garden','condition']:
        new=dict(row); new[key]='New' if key=='condition' else 1-int(row[key]); scenarios2[key]=max(0,float(model.predict(pd.DataFrame([new]))[0]))-price
    warnings=[k for k,(lo,hi) in bundle['ranges'].items() if not lo<=row[k]<=hi]
    return {'interval':[max(0,price-bundle['q']),price+bundle['q']], 'scenarios':scenarios2,'warnings':warnings,'curve':list(zip(areas,curve)),'predictions':predictions,'price':predictions['Stacking Regressor'],'age':2026-int(row['year']),'ratio':row['ratio'],'area':row['area'],'type':row['type']}
