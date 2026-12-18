"""Compare scalar peak-rise regressors on exactly the same configurations."""
import json
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from .fields import DATA, CHECKPOINT, MATERIALS, split


def main():
    with np.load(DATA) as data:
        rows = data["rows"]
        peaks = data["fields"].max((1,2))
    mat,x,y,size,power,time = rows.T
    alpha = np.array([m.diffusivity for m in MATERIALS.values()])[mat.astype(int)]
    features = np.column_stack([np.minimum(x,1-x),np.minimum(y,1-y),size,power,time,
                                alpha,power*time/size**2,np.eye(3)[mat.astype(int)]])
    train,_,test = split(len(rows))
    results = {}
    models = dict(ridge=make_pipeline(StandardScaler(),Ridge()),
                  forest=RandomForestRegressor(n_estimators=120,random_state=42,n_jobs=2),
                  xgboost=XGBRegressor(n_estimators=300,max_depth=5,learning_rate=.06,
                                      random_state=42,n_jobs=2))
    for name,model in models.items():
        model.fit(features[train],peaks[train])
        error = np.abs(model.predict(features[test])-peaks[test])
        results[name] = dict(peak_mae=float(error.mean()),p95_peak=float(np.percentile(error,95)))
    CHECKPOINT.parent.mkdir(exist_ok=True)
    report = json.dumps(results,indent=2,allow_nan=False)
    (CHECKPOINT.parent/"baselines.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
