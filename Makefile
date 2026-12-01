# On Linux, PsychoPy is installed without dependencies to skip wxPython
PSYCHOPY_REQ := $(shell grep -o 'PsychoPy==[0-9.]*' pyproject.toml)

install:
	pip install -e .
ifeq ($(shell uname -s), Linux)
	pip install --no-deps $(PSYCHOPY_REQ)
endif

dev-install:
	pip install -e ".[dev,custom-lm]"
	make install

build:
	pip install -e ".[release]"
	python -m build --sdist --wheel

# Check that the pinned dependencies resolve for each supported Python version and platform
CHECK_PYTHON_VERSIONS := 3.11 3.12
CHECK_PLATFORMS := x86_64-manylinux_2_35 x86_64-pc-windows-msvc aarch64-apple-darwin

check-deps:
	@for py in $(CHECK_PYTHON_VERSIONS); do for platform in $(CHECK_PLATFORMS); do \
		echo "==> Python $$py on $$platform"; \
		MACOSX_DEPLOYMENT_TARGET=14.0 uv pip compile pyproject.toml --extra dev --extra custom-lm \
			--python-version $$py --python-platform $$platform --no-header -q -o /dev/null || exit 1; \
	done; done
	@echo "==> All dependencies resolve"

test-all:
	make coverage-report
	make type
	make lint

unit-test:
	pytest --mpl -k "not slow"

integration-test:
	pytest --mpl -k "slow"

coverage-report:
	coverage run --branch -m pytest --mpl -k "not slow"
	coverage report

coverage-xml:
	coverage xml -o "cobertura.xml"

coverage-html:
	coverage run --branch -m pytest --mpl -k "not slow"
	coverage html

lint:
	flake8 bcipy

lint-fix:
	autopep8 --in-place --aggressive --max-line-length 120 --ignore "E402,E226,E24,W50,W690" -r bcipy
	flake8 bcipy

type:
	mypy bcipy

type-html:
	mypy bcipy --html-report type-report 

clean:
	find . -name "*.py[co]" -o -name __pycache__ -exec rm -rf {} +
	find . -path "*/*.pyo"  -delete
	find . -path "*/*.pyc"  -delete
	find . -path "*/*/__pycache__"  -delete
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf .coverage
	rm -rf htmlcov
	rm -rf dist
	rm -rf build
	rm -rf bcipy.egg-info
	rm -rf bcipy_cache

bci-gui:
	python bcipy/gui/BCInterface.py

viewer:
	python bcipy/gui/viewer/data_viewer.py --file $(filepath)

offset:
	python bcipy/helpers/offset.py -p

offset-recommend:
	python bcipy/helpers/offset.py -r -p
