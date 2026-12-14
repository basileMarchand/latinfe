# Independent axial Perzyna check in code_aster

This replay uses the archived notched-cylinder coordinates, HEXA8 connectivity,
prescribed axial displacement, 84 increments (three 28-step cycles), and
reference fields. No JAX/prototype operators are imported in the code_aster
study. Input/output units are mm, N, MPa, s, and J as appropriate.

- Simvia code_aster Docker image (18.1.0), non-MPI, one thread; MFront via MGIS; global
  full-tangent Newton with MUMPS 5.8.2 and a 3e-11 relative residual tolerance.
- Model: 1,152 full-integration 3D HEXA8 and 9,216 Gauss points. On the left end
  UX is fixed; the two transverse components at its centre and UZ at its
  positive-Y radial node pin rigid motion. Only UX is prescribed at the right;
  lateral surfaces are traction-free. The deck sums the right-face internal
  nodal axial force without adding load reactions at the pins.
- Law: independent MFront full-tensor implicit solve with theta=1,
  E=210,000 MPa, nu=0.3, yield stress=250 MPa, isotropic H=15,000 MPa, and
  p-dot=0.02 * max((q-250-15000p)/100,0)^2. The local nonlinear unknowns
  are the elastic strain increment and the scalar equivalent inelastic strain
  increment. This is not the native VISC_ISOT_LINE or NORTON behavior, and
  does not share the prototype closed-form scalar return.
- Gauss coordinates and integration weights from code_aster are aligned to the
  archived quadrature by a unique nearest-coordinate permutation and checked
  before force, equivalent inelastic strain, von Mises stress, mean stress,
  and dissipation are compared. All physical times must match. Dissipation
  is recomputed from the same discrete definition, using code_aster fields:
  (q-Hp)*Delta p times quadrature volume, divided by 1000 for J.
- Verifies matching discrete equations, not a physical material or runtime
  benchmark.

## Reproduce

From the repository root, follow the main README to run the fresh Python case
and then the Simvia code_aster container. The verified image is pinned by
digest. The deck, MFront source and loading are independent from the Python
material implementation. The comparison scripts report errors versus both
archived and freshly computed trajectories.
