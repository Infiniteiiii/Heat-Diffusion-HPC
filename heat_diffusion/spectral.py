"""Learn a piecewise-linear response for the plate's discrete sine modes."""
import json
from functools import lru_cache
import numpy as np
from .fields import DATA, FIT, N, split, MATERIALS

k = np.arange(1,N-1)
basis = np.sqrt(2/(N-1))*np.sin(np.pi*np.outer(k,k)/(N-1))
freq = 4*np.sin(np.pi*k/(2*(N-1)))**2
decay = freq[:,None]/(.08/(N-1))**2 + freq[None,:]/(.1/(N-1))**2


def transform(rows, rates):
    alpha = np.array([m.diffusivity for m in MATERIALS.values()])[rows[:,0].astype(int)]
    time = rows[:,5,None,None]
    z = np.log1p(decay*alpha[:,None,None]*time)
    return z, (basis @ rates[:,1:-1,1:-1] @ basis)*time


def fit(rows, rates, fields, bins=128):
    # Accumulate the tridiagonal normal equations without a dense design matrix.
    knots = np.linspace(0, np.log1p(decay.max()*max(
        m.diffusivity for m in MATERIALS.values())*15), bins)
    gram = np.eye(bins)*1e-10
    rhs = np.zeros(bins)
    for i in range(0,len(rows),128):
        batch = slice(i,i+128)
        z, x = transform(rows[batch],rates[batch])
        y = (basis @ fields[batch,1:-1,1:-1] @ basis).ravel()
        p = z.ravel()/knots[1]
        j = np.minimum(p.astype(int),bins-2)
        b = (p-j)*x.ravel()
        a = x.ravel()-b
        for index, weight in [(j,a),(j+1,b)]:
            rhs += np.bincount(index,weight*y,minlength=bins)
            gram[np.diag_indices(bins)] += np.bincount(index,weight**2,minlength=bins)
        cross = np.bincount(j,a*b,minlength=bins-1)
        gram += np.diag(cross,1)+np.diag(cross,-1)
    return dict(knots=knots.tolist(), gains=np.linalg.solve(gram,rhs).tolist())


@lru_cache
def load():
    return json.loads(FIT.read_text())


def predict(rows, rates, model=None):
    model = model or load()
    z,x = transform(rows,rates)
    modes = x*np.interp(z,model["knots"],model["gains"])
    return np.pad(basis @ modes @ basis,((0,0),(1,1),(1,1)))


def metrics(pred, target):
    error = np.abs(pred-target)
    peaks = np.abs(pred.max((1,2))-target.max((1,2)))
    return dict(mae=float(error.mean()), rmse=float(np.sqrt(np.mean(error**2))),
                max_error=float(error.max()), peak_mae=float(peaks.mean()),
                p95_peak=float(np.percentile(peaks,95)))


def train():
    with np.load(DATA) as data:
        rows,rates,fields = (data[key] for key in ("rows","rates","fields"))
        train,val,test = split(len(rows))
        model = fit(rows[train],rates[train],fields[train])
        model.update(count=len(rows),seed=int(data["seed"]))
        for name,ix in (("validation",val),("test",test)):
            model[name] = metrics(predict(rows[ix],rates[ix],model),fields[ix])
            print(name, model[name])
        FIT.write_text(json.dumps(model,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    train()
