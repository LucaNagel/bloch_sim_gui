# Building the documentation

The documentation is built with Sphinx, MyST and myst-nb and published on
[Read the Docs](https://blochsimulator.readthedocs.io/) from
`.readthedocs.yaml` in the repository root.

```bash
pip install -e ".[docs]"
make -C docs html
open docs/_build/html/index.html
```

- Pages are Markdown (MyST) in `docs/`. A page appears on the site only if a
  `toctree` lists it; planning notes in `docs/` are excluded in `docs/conf.py`.
- The tutorial notebooks stay in `examples/` and `tutorials/`; `conf.py`
  copies them into `docs/tutorials/notebooks/` (ignored by git) on each build.
- Notebooks and pages with code cells run during the build and are cached in
  `docs/_build/.jupyter_cache`. `BLOCHSIM_DOCS_EXECUTE=off make -C docs html`
  builds without running anything.
- The images in `docs/_static/media/` are partly stored with Git LFS; run
  `git lfs pull` if they show as broken.
