import importlib.util
import unittest
from unittest.mock import patch
from heat_diffusion.web import run_simulation

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
BASE = dict(material="aluminum",resolution=41,width=100,height=80,thickness=2,
            edge=25,sourceX=.5,sourceY=.5,sourceSize=.2,power=8,duration=10)


class ComparisonTests(unittest.TestCase):
    def test_domain_and_fallback(self):
        self.assertIn("note",run_simulation(dict(BASE,duration=.1))["comparison"])
        with patch("heat_diffusion.web.importlib.util.find_spec",return_value=None):
            result = run_simulation(dict(BASE,duration=1))
            self.assertIn("NumPy",result["comparison"]["note"])
            self.assertEqual(result["backend"],"python")

    @unittest.skipUnless(HAS_NUMPY,"requires NumPy")
    def test_field_and_edges(self):
        import numpy as np
        for material in ("steel","copper","aluminum"):
            result = run_simulation(dict(BASE,material=material,sourceX=.33,sourceY=.56))
            model = result["comparison"]["models"]["Spectral regression"]
            grid = np.array(model["field"]).reshape(41,41)
            self.assertTrue(np.all(grid[[0,-1],:]==25))
            self.assertTrue(np.all(grid[:,[0,-1]]==25))
            self.assertLess(model["mae"],.02)
            error = abs(grid.ravel()-result["frames"][-1]["field"])
            self.assertAlmostEqual(model["mae"],error.mean(),places=5)

    @unittest.skipUnless(HAS_NUMPY,"requires NumPy")
    def test_fit_and_split(self):
        import numpy as np
        from heat_diffusion.fields import case,split
        from heat_diffusion.spectral import fit,predict
        a,b,c = split(10000)
        self.assertEqual((a.stop,b.start,b.stop,c.start),(8000,8000,9000,9000))
        rows = np.array([[0,.3,.5,.2,8,2],[1,.4,.2,.1,9,3],[2,.5,.5,.18,5,4]])
        cases = list(map(case,rows))
        rates = np.array([p.source_field(s) for p,s,t in cases])
        fields = np.array([p.simulate(s,t,backend="numpy").temperatures for p,s,t in cases])
        fit_model = fit(rows,rates,fields)
        result = predict(rows,rates,fit_model)
        self.assertLess(abs(result-fields).mean(),.01)
        np.testing.assert_allclose(predict(rows,2*rates,fit_model),2*result)

    @unittest.skipUnless(HAS_NUMPY and importlib.util.find_spec("torch"),"requires PyTorch")
    def test_backward(self):
        import torch
        import numpy as np
        from heat_diffusion.neural import encode,UNet,physics_loss
        from heat_diffusion.fields import case
        rows = np.array([[0,.3,.5,.2,8,2],[1,.4,.2,.1,9,3]])
        rates = np.array([p.source_field(s) for p,s,_ in map(case,rows)])
        x,s = encode(rows,rates)
        model = UNet(4)
        pred = model(x)
        self.assertEqual(tuple(pred.shape),(2,1,41,41))
        self.assertEqual(pred[:,:,0,:].abs().max().item(),0)
        loss = (pred*s).square().mean()+physics_loss(model,x,pred)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    @unittest.skipUnless(HAS_NUMPY and importlib.util.find_spec("onnxruntime"),"requires ONNX Runtime")
    def test_exported_neural_field(self):
        import numpy as np
        from heat_diffusion import modal_net
        from heat_diffusion.export_modal import build
        from heat_diffusion.fields import case
        self.assertEqual(build(modal_net.load()),modal_net.ONNX.read_bytes())
        rows = np.array([[0,.15,.85,.25,2,1],[1,.4,.2,.08,16,15],[2,.5,.5,.18,5,4]])
        rates = np.array([p.source_field(s) for p,s,_ in map(case,rows)])
        for count in (1,3):
            pred = modal_net.infer(rows[:count],rates[:count])
            ref = modal_net.predict(rows[:count],rates[:count])
            np.testing.assert_allclose(pred,ref,atol=.0001,rtol=0)
            self.assertEqual(pred.shape,(count,41,41))

    @unittest.skipUnless(HAS_NUMPY and importlib.util.find_spec("torch"),"requires PyTorch")
    def test_independent_checkpoints(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        import torch
        from heat_diffusion.neural import UNet, predict
        rows = np.array([[0,.5,.5,.2,8,10]])
        rates = np.ones((1,41,41))
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder)/name for name in ("standard.pt","physics.pt")]
            model = UNet(4)
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
                for i,path in enumerate(paths):
                    model.head.bias.fill_(i+1)
                    torch.save(dict(width=4,state=model.state_dict()),path)
            for i in [0,1,0]:
                field = predict(rows,rates,paths[i])
                self.assertAlmostEqual(field[0,20,20],10*(i+1),places=4)
                self.assertEqual(field[0,0,0],0)

    @unittest.skipUnless(HAS_NUMPY and importlib.util.find_spec("torch"),"requires PyTorch")
    def test_cuda_parity(self):
        import torch
        from heat_diffusion.neural import UNet
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        torch.manual_seed(42)
        model = UNet(8).eval()
        with torch.inference_mode():
            x = torch.rand(2,3,41,41)
            ref = model(x)
            actual = model.cuda()(x.cuda()).cpu()
            torch.testing.assert_close(actual,ref,atol=1e-4,rtol=1e-4)
