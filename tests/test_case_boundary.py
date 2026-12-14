import ast
from pathlib import Path
import numpy as np
from latinfe.materials.adapters import PerzynaAdapter
from latinfe.materials.perzyna import Perzyna
from latinfe.mesh.hexa import HexaCoupon
from latinfe.solvers.history import SolverOptions, solve_modal

def test_core_does_not_import_cases_or_concrete_materials():
    package = Path(__file__).parents[1] / 'src/latinfe'
    files = [package/'fem.py', *(package/'solvers').glob('*.py')]
    for file in files:
        for node in ast.walk(ast.parse(file.read_text())):
            mods=([node.module or ''] if isinstance(node,ast.ImportFrom)
                  else [n.name for n in node.names] if isinstance(node,ast.Import) else [])
            assert all(not m.startswith(('latinfe.cases','latinfe.materials')) for m in mods)

class ForceOnly:
    def allocate(self, mesh, path, ng): return []
    def record(self, out, i, S, Z, old, elastic, model, path):
        out.extend(float(model.m.load_modes[0]@model.force(s)) for s in S)
    def summary(self,out): return {}
    def finish(self,out): return np.asarray(out),None

def test_one_mode_case_with_different_output():
    mesh=HexaCoupon(8,2,1)
    mesh.load_modes=mesh.unit[None,:]
    path=np.array([[.001],[.002],[0.]])
    opts=SolverOptions()
    force,_,w,_=solve_modal(mesh,PerzynaAdapter(Perzyna()),ForceOnly(),path,len(path),'w2',2e-7,options=opts)
    assert w[-1]['last']==len(path)
    assert np.isfinite(force).all() and force[0]>0
    np.testing.assert_allclose(force[1],2*force[0],rtol=1e-12)
    assert force[-1]==0
