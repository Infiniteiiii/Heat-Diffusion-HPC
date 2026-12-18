"""Compare the offline numerical implementation and exported model to Python."""

import json
import shutil
import subprocess
import unittest

from heat_diffusion.export import build
from heat_diffusion.web import run_simulation


class PortableTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js required for browser solver parity")
    def test_exported_solver(self):
        base = dict(material="aluminum", resolution=41, width=100, height=80, thickness=2,
                    edge=25, sourceX=.5, sourceY=.5, sourceSize=.20, power=8, duration=10)
        cases = [base, dict(base, material="steel", sourceX=.31, sourceY=.67, resolution=21,
                            width=170, height=90, thickness=1.5, duration=3.7),
                 dict(base, material="copper", power=0, resolution=61, duration=.1),
                 dict(base, material="copper", power=13, resolution=81, duration=.8)]
        # Execute only the numerical part of the generated file.
        code = build().split("<script>", 1)[1].split('"use strict";', 1)[0]
        code += "\nconst cases = " + json.dumps(cases) + ";"
        code += "console.log(JSON.stringify(cases.map(c => portableSimulation(c, thermalBundle))));"
        output = subprocess.run(["node"], input=code, text=True, capture_output=True, check=True)
        portable = json.loads(output.stdout)
        for case, actual in zip(cases, portable, strict=True):
            expected = run_simulation(case)
            self.assertEqual(expected["steps"], actual["steps"])
            if "models" in expected["comparison"]:
                for name, result in expected["comparison"]["models"].items():
                    key = name.removesuffix(" (ONNX)")
                    if key.endswith("U-Net"):
                        continue
                    browser = actual["comparison"]["models"][key]
                    self.assertLess(max(abs(a-b) for a,b in zip(
                        result["field"],browser["field"],strict=True)),.001)
                    self.assertAlmostEqual(browser["mae"],result["mae"],places=4)
            elif case["resolution"] != 41:
                self.assertIn("note",actual["comparison"])
            for ref, frame in zip(expected["frames"], actual["frames"], strict=True):
                for key in ("time", "peak", "mean", "minimum", "prediction"):
                    self.assertAlmostEqual(ref[key], frame[key], places=9)
                self.assertEqual(ref["outsideDomain"], frame["outsideDomain"])
                difference = max(abs(a-b) for a, b in zip(ref["field"], frame["field"], strict=True))
                self.assertLessEqual(difference, 5.01e-6)  # API rounds to five decimals.
