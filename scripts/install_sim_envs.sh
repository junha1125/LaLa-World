#!/usr/bin/env bash
# Simulators outside the main environment (RoboCasa / LIBERO pin their own mujoco / robosuite; PyFleX is compiled).
#   bash scripts/install_sim_envs.sh robocasa   # RoboCasa v0.2 + robosuite 1.5.1 + kitchen assets (~20 GB)   -> third_party/venv-robocasa
#   bash scripts/install_sim_envs.sh libero     # LIBERO + robosuite 1.4.1 + mujoco 3.3.2                       -> third_party/venv-libero
#   bash scripts/install_sim_envs.sh pyflex     # PyFleX for rope / granular (needs a CUDA toolkit and EGL)      -> third_party/AdaptiGraph
#   bash scripts/install_sim_envs.sh all
set -euo pipefail
cd "$(dirname "$0")/.."
unset PIP_CONSTRAINT || true
TP=${LALA_THIRD_PARTY:-$PWD/third_party}
mkdir -p "$TP"
NUMPY_PIN=$(python -c "import numpy; print('numpy==' + numpy.__version__)")
WHAT=${1:-all}
MAIN_SITE=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
link_main_site() {  # make the main environment's packages (torch, transformers, this repo) visible inside the venv
  local sub; sub=$("$1/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  echo "import site; site.addsitedir('$MAIN_SITE')" > "$sub/lala_main_env.pth"
}

if [ "$WHAT" = robocasa ] || [ "$WHAT" = all ]; then
  # robosuite / robocasa runtime deps (installed --no-deps below to keep this env's numpy / mujoco)
  python -m pip install -c <(echo "$NUMPY_PIN") termcolor numba scipy mink pynput tqdm pyyaml imageio h5py pygame lxml opencv-python-headless Pillow
  python -m pip install --no-deps robosuite==1.5.1
  [ -d "$TP/robocasa" ] || git clone -b v0.2 https://github.com/robocasa/robocasa "$TP/robocasa"
  # robocasa v0.2 asserts mujoco == 3.2.6 and a numpy range at import; relax both (the venv below pins mujoco)
  python - "$TP/robocasa/robocasa/__init__.py" <<'PY'
import re, sys, pathlib
f = pathlib.Path(sys.argv[1]); s = f.read_text()
s = re.sub(r"assert \(\s*mujoco\.__version__.*?\n\), \"MuJoCo[^\n]*\n", "pass\n", s, flags=re.S)
s = re.sub(r"assert numpy\.__version__ in \[.*?\][^\n]*\n", "pass\n", s, flags=re.S)
f.write_text(s)
PY
  python -m pip install --no-deps -e "$TP/robocasa"
  [ -d "$TP/robocasa/robocasa/models/assets/objects/objaverse" ] || python "$TP/robocasa/robocasa/scripts/download_kitchen_assets.py" < <(printf 'y\n%.0s' {1..20})
  [ -d "$TP/robocasa/robocasa/models/assets/objects/aigen_objs" ] || (cd "$TP/robocasa/robocasa/scripts" &&
    python -c "from download_kitchen_assets import *; download_and_extract_zip(**DOWNLOAD_ASSET_REGISTRY['aigen_objs'])")
  [ -x "$TP/venv-robocasa/bin/python" ] || python -m venv --system-site-packages "$TP/venv-robocasa"
  link_main_site "$TP/venv-robocasa"
  "$TP/venv-robocasa/bin/pip" install -c <(echo "$NUMPY_PIN") mujoco==3.2.6
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$TP/venv-robocasa/bin/python" -c "import robosuite, robocasa, mujoco; print('robocasa ok, mujoco', mujoco.__version__)"
fi

if [ "$WHAT" = libero ] || [ "$WHAT" = all ]; then
  [ -d "$TP/LIBERO" ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$TP/LIBERO"
  [ -x "$TP/venv-libero/bin/python" ] || python -m venv --system-site-packages "$TP/venv-libero"
  link_main_site "$TP/venv-libero"
  "$TP/venv-libero/bin/pip" install -c <(echo "$NUMPY_PIN") "robosuite==1.4.1" "mujoco==3.3.2" "bddl==1.0.1" easydict future thop "hydra-core>=1.2,<1.4"
  "$TP/venv-libero/bin/pip" install --no-deps -e "$TP/LIBERO"
  echo "$TP/LIBERO" > "$("$TP/venv-libero/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/libero_repo.pth"
  mkdir -p ~/.libero
  cat > ~/.libero/config.yaml <<CFG
benchmark_root: $TP/LIBERO/libero/libero
bddl_files: $TP/LIBERO/libero/libero/bddl_files
init_states: $TP/LIBERO/libero/libero/init_files
datasets: $TP/datasets
assets: $TP/LIBERO/libero/libero/assets
CFG
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$TP/venv-libero/bin/python" -c "import robosuite, mujoco, libero; print('libero ok, robosuite', robosuite.__version__, 'mujoco', mujoco.__version__)"
fi

if [ "$WHAT" = pyflex ] || [ "$WHAT" = all ]; then
  # DINO-WM's PyFleX (AdaptiGraph), built without docker. The prebuilt FleX libraries use CUDA 9's runtime API (pre-10.1
  # launch calls, old struct layouts), so they are linked against cudart 9.2, plus glibc's dropped __powf_finite.
  if command -v apt-get >/dev/null && [ "$(id -u)" = 0 ]; then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cmake libegl-dev libgl-dev freeglut3-dev
  fi
  python -m pip install pybind11
  PF=$TP/AdaptiGraph
  [ -d "$PF" ] || git clone https://github.com/Boey-li/AdaptiGraph "$PF"
  git -C "$PF" checkout -q a7c75357793422e9108c36f58c6928f3f8a123ad
  CUDART=$TP/cudart-9.2/libcudart_static.a
  if [ ! -f "$CUDART" ]; then
    mkdir -p "$(dirname "$CUDART")"
    DEB=$(dirname "$CUDART")/cuda-cudart-dev-9-2_9.2.148-1_amd64.deb
    curl -fL -o "$DEB" "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1604/x86_64/$(basename "$DEB")"
    echo "5d9c8b61fec04cd61ca4ce7b83151477681e4c1bbe1ca493788e4be9620cab7e  $DEB" | sha256sum -c -
    dpkg-deb --fsys-tarfile "$DEB" | tar -xO ./usr/local/cuda-9.2/targets/x86_64-linux/lib/libcudart_static.a > "$CUDART"
  fi
  B=$PF/PyFleX/bindings/build
  rm -rf "$B" && mkdir -p "$B"  # the checkout ships a stale CMake cache
  printf '#include <math.h>\nextern "C" float __powf_finite(float x, float y) { return powf(x, y); }\n' |
    g++ -x c++ -O2 -fPIC -c - -o "$B/powf_finite.o"
  (cd "$B" && export PYFLEXROOT=$PF/PyFleX && cmake .. -Wno-dev -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
    -DCUDA_cudart_static_LIBRARY="$CUDART" -DCMAKE_MODULE_LINKER_FLAGS="$B/powf_finite.o" && make -j8)
  PYFLEX_HOME=$PF python -c "import evals.simu_env_planning.envs.deformable; print('pyflex ok')"
fi
