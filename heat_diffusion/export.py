"""Package Thermal Lab as a single offline HTML file for static hosting."""

from dataclasses import asdict
import json
from pathlib import Path

from .plate import MATERIALS
from .surrogate import LIMITS, load_model
from .web import WEB_ROOT


def build():
    data = WEB_ROOT.parent / "data"
    fields = {name: json.loads((data / filename).read_text()) for name,filename in (
        ("Modal neural network","modal_net.json"), ("Spectral regression","spectral.json"))}
    bundle = dict(fields=fields, materials={name: asdict(m) for name, m in MATERIALS.items()},
                  limits=LIMITS, model=load_model())
    html = (WEB_ROOT / "index.html").read_text(encoding="utf8")
    styles = (WEB_ROOT / "style.css").read_text(encoding="utf8")
    scripts = [(WEB_ROOT / name).read_text(encoding="utf8") for name in ("portable.js", "app.js")]
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>{styles}</style>")
    html = html.replace('<script defer src="app.js"></script>', "")
    code = "\n".join(["const thermalBundle = " + json.dumps(bundle) + ";", *scripts])
    return html.replace("</body>", f"<script>{code}</script></body>")


if __name__ == "__main__":
    target = Path("artifacts/index.html")
    target.parent.mkdir(exist_ok=True)
    target.write_text(build(), encoding="utf8")
    print(target.resolve())
