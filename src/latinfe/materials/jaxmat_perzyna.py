"""Small-strain associated J2 Perzyna behavior for the JAXMAT interface."""
import jax
import jax.numpy as jnp
from jaxmat.materials.behavior import SmallStrainBehavior
from jaxmat.materials.elasticity import LinearElasticIsotropic
from jaxmat.materials.plastic_surfaces import vonMises
from jaxmat.materials.elastoplasticity import InternalState

def increment(f_trial, slope, dt, sigma_ref, rate, exponent):
    """Solve dp = dt*rate*max((f_trial-slope*dp)/sigma_ref,0)**m."""
    f = jnp.maximum(f_trial,0.)
    # dp = (f/slope)*x; x = z*(1-x)**m and z remains finite at the threshold.
    z0 = dt*rate*slope/sigma_ref
    if exponent == 1.:
        z = z0
    elif exponent == 2.:
        z = z0*(f/sigma_ref)
    else:
        # Keep the inactive branch differentiable even for 1 < m < 2:
        # evaluating f**(m-1) at zero can put NaNs in the tangent.
        f_safe = jnp.where(f>0.,f,sigma_ref)
        z = jnp.where(f>0.,z0*(f_safe/sigma_ref)**(exponent-1.),0.)
    if exponent == 1.:
        x = z/(1.+z)
    elif exponent == 2.:
        x = (2.*z)/(1.+2.*z+jnp.sqrt(1.+4.*z))
    else:
        def residual(x):
            return x-z*jnp.maximum(1.-x,0.)**exponent
        def bisect(fun, x0):
            def step(i, pair):
                lo,hi = pair
                m = (lo+hi)*.5
                return jax.lax.cond(fun(m)>0.,lambda: (lo,m),lambda: (m,hi))
            lo,hi = jax.lax.fori_loop(0,52,step,(jnp.zeros_like(x0),jnp.ones_like(x0)))
            return (lo+hi)*.5
        x = jax.lax.custom_root(residual,jnp.zeros_like(z),bisect,lambda g,b:b/g(jnp.ones_like(b)))
    return (f/slope)*x

class J2Perzyna(SmallStrainBehavior):
    elasticity: LinearElasticIsotropic
    y0: float
    hardening: float
    sigma_ref: float
    rate: float
    exponent: float
    internal_type = InternalState

    def radial(self, trial, old, dt, mu):
        surface = vonMises()
        seq = surface(trial)
        f_trial = seq-(self.y0+self.hardening*old.p)
        dp = increment(f_trial,3.*mu+self.hardening,dt,self.sigma_ref,self.rate,self.exponent)
        dep = surface.normal(trial)*dp
        return trial-(2.*mu)*dep, old.add(p=dp,epsp=dep)

    def constitutive_update(self, eps, state, dt):
        trial = self.elasticity.C @ (eps-state.internal.epsp)
        sig,z = self.radial(trial,state.internal,dt,self.elasticity.mu)
        return sig,state.update(strain=eps,stress=sig,internal=z)
