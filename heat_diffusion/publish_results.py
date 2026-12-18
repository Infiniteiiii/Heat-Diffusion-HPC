"""Refresh the recorded experiment panel after all three GPU runs."""
import json
from pathlib import Path
from .web import WEB_ROOT

ROOT = WEB_ROOT.parent
OUT = ROOT / "artifacts"
COLORS = ("#52d9ca", "#ffb05b", "#98baff")
START = "<!-- training results -->"
END = "<!-- end training results -->"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def chart(runs):
    last = max(len(run["history"]) for run in runs.values())
    top = max(h["val_mae"] for run in runs.values() for h in run["history"])
    top = max(.1, (int(top*10)+1)/10)
    svg = ['<svg viewBox="0 0 630 220" role="img" aria-label="Validation field MAE in kelvin by epoch" '
           'style="width:100%;font-size:13px;fill:var(--muted)">']
    for i in range(5):
        y = 16+43*i
        svg.append(f'<text x="2" y="{y+4}">{top*(1-i/4):.2f}</text>'
                   f'<path d="M46 {y}H610" stroke="var(--border)"/>')
    def x(epoch):
        return 46+564*(epoch-1)/max(last-1,1)
    for epoch in sorted({1,last,*range(5,last,5)}):
        svg.append(f'<text x="{x(epoch)}" y="210" text-anchor="middle">{epoch}</text>')
    legend = []
    for (name,run),color in zip(runs.items(),COLORS):
        points = [(x(i+1),188-172*h["val_mae"]/top) for i,h in enumerate(run["history"])]
        coords = " ".join(f"{a:.2f},{b:.2f}" for a,b in points)
        a,b = points[run["best_epoch"]-1]
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>'
                   f'<circle cx="{a}" cy="{b}" r="4" fill="{color}"/>')
        legend.append(f'<span style="color:{color}">{name}</span>')
    return '<p>'+" &nbsp; ".join(legend)+'</p>'+"".join(svg)+'</svg>'


def main():
    runs = {label: read(OUT / folder / "unet.json") for label,folder in (
        ("U-Net",""),("Physics-informed U-Net","physics"),("Optuna U-Net","tuned"))}
    modal = read(ROOT/"data/modal_net.json")
    spectral = read(ROOT/"data/spectral.json")
    if any((r["config"]["count"],r["config"]["dataset_seed"]) != (10000,42)
           for r in runs.values()) or any((r["count"],r["seed"]) != (10000,42)
                                          for r in (modal,spectral)):
        raise ValueError("Expected the original 10,000-case benchmark")
    scalar = read(OUT/"baselines.json")
    trials = read(OUT/"tuned/trials.json")
    report = dict(runs=runs,baselines=scalar,trials=trials)
    (ROOT/"docs/gpu-results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    results = {"Modal neural network":modal["test"],"Spectral regression":spectral["test"]}
    results.update({k:r["test"] for k,r in runs.items()})
    results.update({"Ridge":scalar["ridge"],"Random forest":scalar["forest"],"XGBoost":scalar["xgboost"]})
    rows = []
    for name,m in results.items():
        field = f'{m["mae"]:.6f}' if "mae" in m else "Peak only"
        rows.append(f'<tr><th>{name}</th><td>{field}</td><td>{m["peak_mae"]:.6f}</td></tr>')
    panel = f"""{START}
          <details>
            <summary>Accuracy on 1,000 held-out simulations</summary>
            <p>Recorded results for the 100 &times; 80 &times; 2 mm plate. Each model trained on the same 8,000 cases. Lower error means closer agreement with the solver.</p>
            <div class="table-scroll"><table>
              <thead><tr><th>Model</th><th>Field MAE (K)</th><th>Peak MAE (K)</th></tr></thead>
              <tbody>{"".join(rows)}</tbody>
            </table></div>
            <p>The offline demo runs the modal and spectral models. Local PyTorch checkpoints add U-Net options to the server.</p>
          </details>
          <details>
            <summary>PyTorch training curves</summary>
            <p>Validation field MAE (K) by epoch on 1,000 separate cases. Dots mark the checkpoints selected for testing.</p>
            {chart(runs)}
            <p>Optuna compared {len(trials)} configurations using validation error. The physics-informed model adds a penalty for violating the heat equation.</p>
          </details>
          {END}"""
    path = WEB_ROOT/"index.html"
    html = path.read_text(encoding="utf8")
    before,rest = html.split(START,1)
    _,after = rest.split(END,1)
    path.write_text(before+panel+after,encoding="utf8")


if __name__ == "__main__":
    main()
