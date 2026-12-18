"""A shared tanh network learns a gain for each sine mode."""
import json
from functools import lru_cache
import numpy as np
from .fields import DATA, ROOT, split
from .spectral import basis, transform, metrics

WEIGHTS = ROOT / "data/modal_net.json"
ONNX = ROOT / "data/modal_net.onnx"


def fit(rows, rates, fields, width=12, bins=4096):
    from scipy.optimize import least_squares
    # Pool nearby frequencies with weights proportional to input mode energy.
    # This keeps the training objective close to field MSE by orthogonality.
    sums = np.zeros((3,bins))
    for i in range(0,len(rows),128):
        ix = slice(i,i+128)
        z,x = transform(rows[ix],rates[ix])
        y = basis @ fields[ix,1:-1,1:-1] @ basis
        keys = (z.ravel()*bins/10).astype(int)
        for acc, values in zip(sums,(x*x,x*x*z,x*y)):
            acc += np.bincount(keys,values.ravel(),minlength=bins)
    energy, first, cross = sums[:,sums[0]>1e-12]
    z = (first/energy)[:,None]
    target = cross/energy
    weight = np.sqrt(energy/energy.mean())

    def residual(params,jac=False):
        w,b,v = params[:-1].reshape(3,width)
        h = np.tanh(z*w+b)
        if jac:
            slope = (1-h*h)*v
            return np.column_stack((z*slope,slope,h,np.ones(len(z))))*weight[:,None]
        return (h@v+params[-1]-target)*weight

    initial = np.r_[np.ones(width), -np.linspace(0,9,width),
                    np.full(width,-.04),.48]
    result = least_squares(residual,initial,jac=lambda p: residual(p,True),
                           method="lm",max_nfev=250)
    w,b,v = result.x[:-1].reshape(3,width)
    return dict(w=w.tolist(),b=b.tolist(),v=v.tolist(),bias=float(result.x[-1]),
                evaluations=result.nfev,termination=result.message)


@lru_cache
def load():
    return json.loads(WEIGHTS.read_text())


def predict(rows,rates,model=None):
    m = model or load()
    z,x = transform(rows,rates)
    gain = np.full_like(z,m["bias"])
    for w,b,v in zip(m["w"],m["b"],m["v"]):
        gain += np.tanh(z*w+b)*v
    return np.pad(basis @ (x*gain) @ basis,((0,0),(1,1),(1,1)))


@lru_cache
def session():
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(ONNX),options,providers=["CPUExecutionProvider"])


def infer(rows,rates):
    z,x = transform(rows,rates)
    interior, = session().run(None,{"z":z.astype("f")[...,None],"modes":x.astype("f")})
    return np.pad(interior,((0,0),(1,1),(1,1)))


if __name__ == "__main__":
    with np.load(DATA) as data:
        rows,rates,fields = (data[key] for key in ("rows","rates","fields"))
        train,val,test = split(len(rows))
        model = fit(rows[train],rates[train],fields[train])
        model.update(count=len(rows),seed=int(data["seed"]))
        for name,ix in (("validation",val),("test",test)):
            model[name] = metrics(predict(rows[ix],rates[ix],model),fields[ix])
            print(name,model[name])
        WEIGHTS.write_text(json.dumps(model,indent=2,allow_nan=False)+"\n")
