# Releasing GERSNIS Tiny Analyst

Everything below **requires the maintainer's explicit authorization**.
Nothing in this file is executed automatically.

## 1. Pre-flight checks

```bash
python -m pytest -q                                        # full suite
python -m pytest --cov=gersnis_tiny_analyst --cov-report=term-missing
python -m venv /tmp/release-venv && /tmp/release-venv/bin/pip install -e .[dev]
```

## 2. Build the artifacts

```bash
rm -rf dist/ build/
python -m build            # creates dist/*.whl and dist/*.tar.gz
python -m twine check dist/*
```

Then, in a clean virtual environment:

```bash
pip install dist/gersnis_tiny_analyst-0.1.0-py3-none-any.whl
python -c "import gersnis_tiny_analyst; print(gersnis_tiny_analyst.__version__)"
python examples/quickstart.py
```

## 3. Publish to TestPyPI first (optional but recommended)

Requires a TestPyPI account and API token (never commit it):

```bash
python -m twine upload --repository testpypi dist/*
pip install --index-url https://test.pypi.org/simple/ gersnis-tiny-analyst
```

## 4. Publish to PyPI

Requires a PyPI API token stored in `~/.pypirc` or in the environment
(`TWINE_USERNAME=__token__`, `TWINE_PASSWORD=...`):

```bash
python -m twine upload dist/*
```

Verify: <https://pypi.org/project/gersnis-tiny-analyst/>

## 5. Tag and GitHub release

```bash
git add -A
git commit -m "Release v0.1.0"
git tag -a v0.1.0 -m "GERSNIS Tiny Analyst v0.1.0"
git push origin main --tags
```

Then create the GitHub release for tag `v0.1.0` with the text of `CHANGELOG.md`
(or `gh release create v0.1.0 --title "v0.1.0" --notes-file <notes>`).

## 6. Post-release

- Confirm the README renders correctly on the PyPI page (it is taken from
  `README.md` through the package metadata).
- Keep `version` in `pyproject.toml`, `gersnis_tiny_analyst/models.py`
  (`__version__`) and `CHANGELOG.md` in sync for the next release.
