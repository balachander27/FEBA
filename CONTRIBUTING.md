# Contributing to FEBA

## Development setup

You can use either [pixi](https://pixi.sh) or plain pip.

```bash
# pixi (also creates pixi.lock the first time)
pixi install
pixi run test        # pytest with coverage
pixi run lint        # ruff check + format check
pixi run typecheck   # mypy --strict
pixi run -e py310 test   # test on the oldest supported Python

# or pip
pip install -e ".[dev]"
pytest && ruff check . && mypy
```

Install the git hooks so that ruff and mypy run on every commit:

```bash
pre-commit install
```

## Pull requests

- Add or update tests for every behaviour change. CI fails if coverage drops below 90%.
- Note user-facing changes under a new heading at the top of `CHANGELOG.md`.
- CI must pass: lint, type-check, the test matrix (Linux, macOS, Windows) and the build check.

## Releasing

Releases are published by `.github/workflows/release.yml` using
[PyPI trusted publishing](https://docs.pypi.org/trusted-publishers/), so no API tokens are stored anywhere.

One-time setup:
1. On both [PyPI](https://pypi.org/manage/account/publishing/) and [TestPyPI](https://test.pypi.org/manage/account/publishing/), add a pending publisher with these values: project `feba`, owner `balachander27`, repository `FEBA`, workflow `release.yml`. Use environment `pypi` on PyPI and `testpypi` on TestPyPI.
2. In the GitHub repo, go to **Settings → Environments** and create `testpypi` and `pypi`. Adding yourself as a required reviewer on `pypi` is a good idea.

Each release:
1. Bump `__version__` in `src/feba/__init__.py` and move the changelog entries under the new version.
2. Commit, then tag and push: `git tag v0.1.0 && git push origin v0.1.0`.
3. The workflow checks that the tag matches the version, builds and checks the package, publishes to TestPyPI, and then publishes to PyPI.
