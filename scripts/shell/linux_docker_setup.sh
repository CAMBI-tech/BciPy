#!/bin/bash
###### Run the Linux CI build locally in Docker #######
# Mirrors the build-ubuntu job in .github/workflows/main.yml on Ubuntu 22.04.
#
# Usage: bash scripts/shell/linux_docker_setup.sh [options]
#   -p, --python VERSION   Python version (default: 3.12)
#   -s, --shell            Set up, then open a shell instead of running the tests
#   --cuda-torch           Install the CUDA torch wheel like CI (default: CPU-only, ~3GB smaller)
#   --with-wx              Also install wxPython and PsychoPy's full dependencies
#   --tests-only           Skip type-check and lint
#   -h, --help             Show this help
#
# Downloads are cached in the bcipy-linux-cache Docker volume.
set -euo pipefail

###### Options #######
PYTHON_VERSION="3.12"
MODE="test"
CUDA_TORCH=false
WITH_WX=false
TESTS_ONLY=false
IMAGE="ubuntu:22.04"

usage() { sed -n '5,11p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    -p|--python) PYTHON_VERSION="$2"; shift 2 ;;
    -s|--shell) MODE="shell"; shift ;;
    --cuda-torch) CUDA_TORCH=true; shift ;;
    --with-wx) WITH_WX=true; shift ;;
    --tests-only) TESTS_ONLY=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if ! docker info >/dev/null 2>&1; then
  echo "Docker is not running. Start Docker and try again." >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TTY_FLAGS="-i"
[ -t 0 ] && TTY_FLAGS="-it"

echo "==> Testing BciPy on $IMAGE with Python $PYTHON_VERSION"

###### Container #######
# shellcheck disable=SC2086
docker run --rm $TTY_FLAGS \
  --platform linux/amd64 \
  -v "$REPO_ROOT":/src:ro \
  -v bcipy-linux-cache:/root/.cache \
  -e PYTHON_VERSION="$PYTHON_VERSION" \
  -e MODE="$MODE" \
  -e CUDA_TORCH="$CUDA_TORCH" \
  -e WITH_WX="$WITH_WX" \
  -e TESTS_ONLY="$TESTS_ONLY" \
  -e DEBIAN_FRONTEND=noninteractive \
  "$IMAGE" bash -c '
set -eo pipefail

###### Setup #######
echo "==> Installing container tools"
apt-get update -qq
apt-get install -y -qq curl ca-certificates make git >/dev/null

# Copy tracked and untracked files, skipping anything in .gitignore
echo "==> Copying repository"
git config --global --add safe.directory /src
mkdir -p /work
(cd /src && git ls-files -z --cached --others --exclude-standard \
  | tar --null --ignore-failed-read -T - -cf - 2>/dev/null) | tar -C /work -xf -
cd /work

echo "==> Installing Linux requirements"
bash scripts/shell/linux_requirements.sh --headless

echo "==> Installing Python $PYTHON_VERSION"
curl -LsSf --retry 5 --retry-all-errors https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh >/dev/null
uv venv --seed --python-preference only-managed --python "$PYTHON_VERSION" /venv
export PATH="/venv/bin:$PATH"
python -m pip install --upgrade pip

###### Install #######
if [ "$CUDA_TORCH" != "true" ]; then
  TORCH_SPEC=$(grep -o "\"torch==[^\"]*\"" pyproject.toml | tr -d "\"")
  echo "==> Installing CPU-only $TORCH_SPEC"
  python -m pip install "$TORCH_SPEC" --index-url https://download.pytorch.org/whl/cpu
fi

if python -c "import sys; sys.exit(sys.version_info < (3, 12))"; then
  echo "==> Installing KenLM with max order 12 for the custom language models"
  MAX_ORDER=12 python -m pip install --no-cache-dir kenlm==0.3.0
fi

echo "==> make dev-install"
make dev-install

if [ "$WITH_WX" = "true" ]; then
  echo "==> Installing wxPython and PsychoPy dependencies"
  apt-get install -y -qq libsdl2-2.0-0 libnotify4 >/dev/null
  python -m pip install -f https://extras.wxpython.org/wxPython4/extras/linux/gtk3/ubuntu-22.04/ wxPython==4.2.2
  python -m pip install -e . "$(grep -o "PsychoPy==[0-9.]*" pyproject.toml)"
fi

if [ "$MODE" = "shell" ]; then
  echo "==> Setup complete. Run e.g.: xvfb-run -a make unit-test"
  exec bash
fi

###### Tests #######
FAILED=""

echo "==> Unit tests"
set +e
rm -f pytest-report.xml
xvfb-run -a coverage run --branch --source=bcipy -m pytest --mpl -k "not slow" --junitxml=pytest-report.xml
rc=$?
set -e
if [ $rc -eq 0 ]; then
  echo "Ubuntu run complete!"
elif [ $rc -eq 134 ] && [ -f pytest-report.xml ] && ! grep -qE "(failures|errors)=\"[1-9]" pytest-report.xml; then
  echo "Ubuntu tests run successfully, memory issues may be present"
else
  echo "Ubuntu test failure (exit code $rc)"
  FAILED="$FAILED unit-test"
fi

if [ "$TESTS_ONLY" != "true" ]; then
  echo "==> make type"
  make type || FAILED="$FAILED type-check"
  echo "==> make lint"
  make lint || FAILED="$FAILED lint"
fi

if [ -n "$FAILED" ]; then
  echo "==> FAILED:$FAILED"
  exit 1
fi
echo "==> All steps passed"
'
