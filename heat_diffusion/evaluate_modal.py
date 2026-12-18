"""Evaluate exported weights on the held-out split and time warm CPU inference."""
import json
import platform
from time import perf_counter_ns
import numpy as np
import onnxruntime as ort
from .fields import DATA, ROOT, split, case
from . import modal_net, spectral


def benchmark(calls):
    rng = np.random.default_rng(42)
    times = {key: [] for key in calls}
    for i in range(55):
        for key in rng.permutation(list(calls)):
            start = perf_counter_ns()
            calls[key]()
            elapsed = (perf_counter_ns()-start)/1e6
            if i >= 5:
                times[key].append(elapsed)
    return {key: dict(median_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)))
            for key,t in times.items()}


def main():
    with np.load(DATA) as data:
        test = split(len(data["rows"]))[-1]
        rows,rates,fields = (data[key][test] for key in ("rows","rates","fields"))
    results = dict(test_cases=len(rows),cpu=platform.processor(),numpy=np.__version__,
                   onnxruntime=ort.__version__)
    predictions = {}
    calls = {}
    default = np.array([[0,.5,.5,.2,8.,10.]])
    plate,source,time = case(default[0])
    def heating():
        return np.array([plate.source_field(source)])
    for name,fn in [("spectral",spectral.predict),("numpy_net",modal_net.predict),
                    ("onnx_net",modal_net.infer)]:
        predictions[name] = np.concatenate([fn(rows[i:i+32],rates[i:i+32])
                                             for i in range(0,len(rows),32)])
        results[name] = spectral.metrics(predictions[name],fields)
        calls[name] = lambda fn=fn: fn(default,heating())
    difference = float(np.abs(predictions["numpy_net"]-predictions["onnx_net"]).max())
    if not difference < .001:
        raise ValueError(f"ONNX disagreement {difference} K")
    results["max_export_difference"] = difference
    calls["numpy_solver"] = lambda: plate.simulate(source,time,backend="numpy")
    for key,stats in benchmark(calls).items():
        results.setdefault(key,{}).update(stats)
    report = json.dumps(results,indent=2,allow_nan=False)
    print(report)
    (ROOT/"docs/modal-results.json").write_text(report+"\n")


if __name__ == "__main__":
    main()
