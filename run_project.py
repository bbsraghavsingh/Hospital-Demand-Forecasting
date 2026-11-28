"""Forecast from the included synthetic hospital event data; demonstration only."""
from pathlib import Path
import numpy as np,pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.ensemble import RandomForestRegressor
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"outputs";OUT.mkdir(exist_ok=True)
df=pd.read_csv(ROOT/"data"/"hospital_events_synthetic_500k.csv.gz",compression="gzip",parse_dates=["event_date"])
df=df.drop_duplicates("record_id").dropna(subset=["event_date","hospital","event_type"])
df["week_start"]=df.event_date.dt.to_period("W-SUN").dt.start_time
w=df.groupby(["week_start","hospital","event_type"]).size().rename("demand").reset_index()
w.to_csv(OUT/"weekly_demand.csv",index=False)
wide=w.pivot_table(index="week_start",columns=["hospital","event_type"],values="demand").asfreq("W-MON").fillna(0)
def mape(y,p):return np.mean(np.abs(y-p)/np.maximum(np.abs(y),1))*100
def pred(name,a,h):
 a=np.asarray(a,float)
 if name=="Seasonal Naive":return np.array([a[-52+i%52] for i in range(h)])
 if name=="ETS":
  try:return np.maximum(0,np.asarray(ExponentialSmoothing(pd.Series(a),trend="add",seasonal="add",seasonal_periods=52).fit(optimized=False).forecast(h)))
  except:return pred("Seasonal Naive",a,h)
 lags=[1,2,4,13,26,52];X=[];Y=[]
 for i in range(52,len(a)):X.append([a[i-k] for k in lags]+[np.mean(a[i-4:i]),np.mean(a[i-13:i])]);Y.append(a[i])
 model=RandomForestRegressor(n_estimators=18,max_depth=4,min_samples_leaf=3,random_state=42,n_jobs=1).fit(X,Y)
 hist=list(a);out=[]
 for _ in range(h):
  i=len(hist);x=[hist[i-k] for k in lags]+[np.mean(hist[i-4:i]),np.mean(hist[i-13:i])]
  v=max(0,float(model.predict([x])[0]));out.append(v);hist.append(v)
 return np.array(out)
models=["Seasonal Naive","ETS","Random Forest"];origins=[117,143];rows=[];res={}
for col in wide.columns:
 y=wide[col].values
 for m in models:
  yy=[];pp=[]
  for o in origins:yy.extend(y[o:o+13]);pp.extend(pred(m,y[:o],13))
  yy=np.array(yy);pp=np.array(pp);res[(col,m)]=yy-pp
  rows.append({"hospital":col[0],"segment":col[1],"model":m,"MAPE_pct":mape(yy,pp),"MAE":np.mean(np.abs(yy-pp)),"Bias_pct":(pp.sum()-yy.sum())/max(yy.sum(),1)*100})
met=pd.DataFrame(rows);met.to_csv(OUT/"backtest_metrics.csv",index=False)
best=met.loc[met.groupby(["hospital","segment"]).MAPE_pct.idxmin()].set_index(["hospital","segment"]).model.to_dict()
future=pd.date_range(wide.index[-1]+pd.Timedelta(days=7),periods=13,freq="W-MON");out=[]
for col in wide.columns:
 m=best[col];p=pred(m,wide[col].values,13);q=np.quantile(res[(col,m)],[.025,.10,.90,.975])
 for i,d in enumerate(future):out.append({"week_start":d,"hospital":col[0],"segment":col[1],"selected_model":m,"forecast":p[i],"lower_80":max(0,p[i]+q[1]),"upper_80":max(0,p[i]+q[2]),"lower_95":max(0,p[i]+q[0]),"upper_95":max(0,p[i]+q[3])})
f=pd.DataFrame(out);f.to_csv(OUT/"forecast_13_weeks.csv",index=False)
f.groupby("week_start")[["forecast","lower_80","upper_80","lower_95","upper_95"]].sum().reset_index().to_csv(OUT/"network_total_forecast.csv",index=False)
print("Done. Synthetic demonstration only; not real hospital forecasts.")
