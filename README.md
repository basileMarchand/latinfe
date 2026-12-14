# LATIN finite-element benchmarks

Reproduction code for *Anderson acceleration and time-window length in full-order
LATIN finite element simulations of inelastic solids*. One Python finite-element
kernel is shared between case drivers. The stack uses JAX/JAXMAT, PETSc and MUMPS.
The two MFront behaviours are independent implementations, not wrappers around
the prototype's material updates.

## Manuscript

The [LaTeX source](paper/) builds with `bash paper/build.sh`. Download the PDF
from the **Artifacts** section of a successful
[Build manuscript PDF](https://github.com/basileMarchand/latinfe/actions/workflows/build-paper.yml) run.

## Automated M0 validation

The workflow **M0 cross-validation** runs a two-entry matrix on Linux x86-64.
Each job solves the case again with the Python Newton and LATIN solvers, builds an
independent MFront law and runs code_aster, then aligns the Gauss points and checks
the full histories. It checks both the archived targets and the freshly generated
Python results, and uploads reports and logs. This is a correctness gate, not a
timing benchmark.

| Case on M0 (1,152 HEXA8 / 9,216 Gauss points) | Time discretization | Checks |
| --- | --- | --- |
| [J2–Perzyna](validation/perzyna/) | Axial cyclic, 84 increments; LATIN window 6 | Force, accumulated inelastic strain, von Mises and mean stress, dissipation |
| [GTN](validation/gtn/) | Phase-shifted tension–torsion, 48 increments; LATIN W1 / Anderson(5) | Force, torque, notch-mean strain, full-field porosity, entry into coalescence |

The Perzyna job also reruns the M0 tension–torsion benchmark with both solvers.
These are the two code_aster validation cases in the paper. The jobs do not measure
the CPU speed ratios or rerun the M1/M2 refinement campaign. The CI does not
claim physical validation of a material.

## Run locally

Requires Docker with Linux amd64 support. The Python stack and the official
[Simvia code_aster 18.1.0 image](https://hub.docker.com/r/simvia/code_aster)
run in separate containers. Both use digest-pinned base images.
MFront is built and executed in the Simvia container, against its own runtime.

```bash
docker build --platform linux/amd64 -t latinfe-ci -f ci/Dockerfile .

for law in perzyna gtn; do
  mkdir -p "out/$law/latin"
  docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" \
    -v "$PWD:/work" latinfe-ci ci/run_m0.py "$law" "out/$law/latin"
  bash ci/validate_aster.sh "$law" "out/$law"
done
```

- **src/latinfe/**: common solver, discretization, material laws, case drivers.
- **validation/**: code_aster command and export files, mesh, loading,
  MFront sources, archived numerical references and comparison scripts.
- **comparison_fresh.json**: fresh cross-code errors in the output directory.
- **comparison_archive.json**: independent replay vs archive.

Distribution status: private review source, no public release or license declared.
