"""Constitutive policies used by the shared prescribed-displacement driver."""
from dataclasses import dataclass
from latinfe.materials.gtn import PHI_TOL
from latinfe.materials.gtn_profiled import ProfiledMixedGTN
from latinfe.materials.perzyna import MixedPerzyna

@dataclass
class MaterialAdapter:
    law: object

    def inelastic_strain(self,state):
        """Map physical internal state to its Mandel inelastic strain."""
        return state[:,:6]

@dataclass
class GTNAdapter(MaterialAdapter):
    cached_mixed: object = None
    elastic_yield_tol = PHI_TOL
    newton_mode = 'pack-warm'

    def make_mixed(self):
        if self.cached_mixed is None:
            return ProfiledMixedGTN(self.law,'warm')
        self.cached_mixed.reset()
        return self.cached_mixed

    def statistics(self,mixed):
        return mixed.snapshot()

@dataclass
class PerzynaAdapter(MaterialAdapter):
    elastic_yield_tol = 0.
    newton_mode = 'reference'

    def make_mixed(self):
        return MixedPerzyna(self.law)

    def statistics(self,mixed):
        return dict(local_seconds=mixed.local_seconds,local_submissions=mixed.local_submissions)
