<h1 align="center">LaLa-World: Scaling Latent World Models<br>with Natural Language Actions</h1>

<p align="center">
  <a href="https://june-page.github.io/lala-world/"><img alt="Project page" src="https://img.shields.io/badge/Project%20page-lala--world-blue"></a>
  <a href="https://huggingface.co/LaLa-World"><img alt="Hugging Face" src="https://img.shields.io/badge/🤗%20Hugging%20Face-LaLa--World-ffc107"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.27851"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2610.27851-b5212f?logo=arxiv"></a>
  <a href="https://www.alphaxiv.org/abs/2610.27851"><img alt="alphaXiv" src="https://img.shields.io/badge/alphaXiv-2610.27851-7b61ff"></a>
  <a href="https://huggingface.co/papers/2610.27851"><img alt="Hugging Face Papers" src="https://img.shields.io/badge/🤗%20Papers-2610.27851-ffc107"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/naver_ai_lab_dark.png">
    <img src="assets/naver_ai_lab_light.png" alt="NAVER AI Lab" width="190">
  </picture>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/junha1125/Imgaes_For_GitBlog/master/google_blogger/LaLa-World_20s.gif" alt="LaLa-World teaser" width="800">
</p>

**LaLa-World** is a **La**nguage-conditioned **La**tent **World** model that uses natural language as a shared action
interface to learn from simulation, robotics, images, and videos. It predicts future visual representations for
efficient planning across domains and can be fine-tuned into **LaLa-Policy**, which jointly predicts robot actions and
future representations.

- Higher average MPC planning performance than latent world models trained separately for each domain or task; adding
  image and video data further improves planning and robustness to action phrasing.
- Planning performance comparable to a matched RAEv2-based video generation model with 6× less training cost and
  13.9× faster planning.
- LaLa-Policy is competitive with Cosmos Policy on LIBERO and RoboCasa with up to 5.5× faster inference.

## Contents

- [Installation](#installation)
- [LaLa-World](#lala-world): [Data](#data) · [Training](#training) · [Planning evaluation](#planning-evaluation)
- [LaLa-Policy](#lala-policy): [Data](#data-1) · [Training](#training-1) · [Evaluation](#evaluation)
- [Decoder](#decoder)
- [Video generation baseline](#video-generation-baseline)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Installation

Tested on Ubuntu 24.04 with 8 x H100, Python 3.12, PyTorch 2.8 (`nvcr.io/nvidia/pytorch:25.06-py3` and a plain
PyPI install), transformers 5.19, flash-linear-attention 0.5.2.

**Docker (recommended)**

```bash
git clone https://github.com/junha1125/LaLa-World.git && cd LaLa-World
docker build -t lala-world -f docker/Dockerfile .
docker run --gpus all -it --shm-size 128g -v $PWD:/workspace/LaLa-World -v /path/to/data:/workspace/LaLa-World/data lala-world
```

**pip**

```bash
conda create -n lala-world python=3.12 -y && conda activate lala-world
pip install "torch>=2.8" torchvision
bash scripts/install_deps.sh        # apt (ffmpeg, EGL/OSMesa) + pip install -e ".[sim,data,decoder,dev]"
```

**Pretrained encoders and LLM** (DINOv3 is gated: `hf auth login` first)

```bash
bash scripts/download_models.sh     # hf-models/: Qwen3.5-0.8B, DINOv2 ViT-S/14, DINOv3 ViT-L/16, SigLIP2 So400M/14
```

**Simulators for planning evaluation.** Wall, PointMaze, Push-T and Meta-World come with the `sim` extra
(`export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` for Meta-World); OGBench-Cube and Reacher run in the
[Stable-WorldModel](https://github.com/galilai-group/stable-worldmodel) environments that `install_deps.sh` and the
Dockerfile add (`MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`). Rope and Granular need PyFleX, built below from
the copy [DINO-WM](https://github.com/gaoyuezhou/dino_wm) uses (needs a CUDA toolkit and NVIDIA EGL,
`NVIDIA_DRIVER_CAPABILITIES=all` in a container); RoboCasa planning uses the RoboCasa venv below.

```bash
bash scripts/install_sim_envs.sh pyflex      # third_party/AdaptiGraph (or set PYFLEX_HOME)
```

**Simulators for policy evaluation.** LIBERO and RoboCasa pin their own `robosuite`/`mujoco`, so the evaluation
drivers use two small venvs that share the main site-packages:

```bash
bash scripts/install_sim_envs.sh libero      # third_party/venv-libero
bash scripts/install_sim_envs.sh robocasa    # third_party/venv-robocasa (+ ~20 GB kitchen assets)
```

**Data root.** All datasets are downloaded and preprocessed under `data/` (or `$LALA_DATA_ROOT`) by
`data_preparation/prepare_data.sh`; the per-model commands are in the sections below, and per-dataset commands,
sizes and the output layout are in [`data_preparation/README.md`](data_preparation/README.md).

## LaLa-World

### Data

```bash
bash data_preparation/prepare_data.sh sim      --root data   # Wall, PointMaze, Push-T, Meta-World, Rope, Granular
bash data_preparation/prepare_data.sh droid    --root data   # DROID (LeRobot release, three cameras, 415 GB)
bash data_preparation/prepare_data.sh openvid  --root data   # OpenVid-1M frame sequences + change captions
bash data_preparation/prepare_data.sh edit     --root data   # OmniEdit (25% shards) + ShareGPT-4o-Image
bash data_preparation/prepare_data.sh eval     --root data   # planning-only data: RoboCasa demos, Franka trajectories (5 GB)
bash data_preparation/prepare_data.sh world    --root data   # all of the above
bash data_preparation/prepare_data.sh swm      --root data   # OGBench-Cube, Reacher (LeWM release, 70 GB)
```

Outputs: `data/jsonl/traj/<dataset>.jsonl` (one line per episode; a frame is a JPEG under `data/<dataset>/frames/`
for Wall, PointMaze, Rope and Granular, and a reference into the source mp4 or frame tar otherwise, see
`app/lala_world/data/frames.py`) and `data/jsonl/pair/{omniedit,sharegpt}.jsonl`. The action-text normalization specs used by both the builders and
the planner are shipped in `data_preparation/specs/` and `data_preparation/lang_bins/`.

The OpenVid frame sequences and change captions are on the Hub:
[LaLa-World/openvid-frame-sequences-1M](https://huggingface.co/datasets/LaLa-World/openvid-frame-sequences-1M)
(`prepare_data.sh openvid` downloads both).

### Training

```bash
python -m app.main --fname configs/lala_world/base.yaml --devices cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5 cuda:6 cuda:7
```

| config | vision encoder | predictor |
|---|---|---|
| `base.yaml` | DINOv2-S/14 | Qwen3.5-0.8B, 24 layers |
| `dinov3_l.yaml` | DINOv3-L/16 | Qwen3.5-0.8B, 24 layers |
| `siglip2_so400m.yaml` | SigLIP2-So400M/14 | Qwen3.5-0.8B, 24 layers |

`base_cube_reacher.yaml` and `dinov3_l_cube_reacher.yaml` add OGBench-Cube and Reacher to the first two, with up to
2 context frames and half of Push-T.

One process per GPU, 20 epochs x 1M samples at global batch 512 (`batch_size x #GPUs x grad_accum_steps`), about
2 days on 8 x H100.

### Planning evaluation

```bash
CK=checkpoints/lala-world-dinov2-s.pth.tar
python -m evals.lala_world.probe_onestep --ckpt $CK --env wall pusht --val-only --ctxt-windows 1 2 3   # 1-step check: the prediction must beat copying the current frame
python -m evals.lala_world.run_planning --ckpt $CK --env wall --episodes 96                             # wall | point_maze | pusht
python -m evals.lala_world.run_planning --ckpt $CK --env metaworld --mw-task reach --goal-H 20 --horizon 6 --iterations 15 --num-act-stepped 3 --episodes 48
python -m evals.lala_world.run_planning --ckpt $CK --env rope --goal-H 5 --horizon 5 --iterations 30 --num-elites 30 --num-act-stepped 1 --episodes 24   # rope | granular (PyFleX)
python -m evals.lala_world.run_planning --ckpt $CK --env cube --goal-H 10 --horizon 5 --num-elites 30 --num-act-stepped 5 --episodes 100                  # cube | reacher (Stable-WorldModel)
python -m evals.lala_world.run_planning_droid_franka --ckpt $CK --horizon 3 --ctxt-window 2 --episodes 64   # offline action score on DROID
bash evals/lala_world/driver_robocasa.sh $CK reach 0 plan 32                                            # zero-shot RoboCasa reach | place (RoboCasa venv)
```

MPC with CEM in latent space on Wall, PointMaze, Push-T, Meta-World (reach, reach-wall), Rope, Granular, OGBench-Cube
and Reacher, an offline action score on DROID, and zero-shot reach / place in RoboCasa; results go to
`logs/planning/<env>/<tag>/result.json`.
Per-benchmark settings, sharding over GPUs and decoding the imagined futures:
[`evals/lala_world/README.md`](evals/lala_world/README.md).

## LaLa-Policy

### Data

```bash
bash data_preparation/prepare_data.sh libero       --root data   # nvidia/LIBERO-Cosmos-Policy (22 GB)
bash data_preparation/prepare_data.sh robocasa     --root data   # nvidia/RoboCasa-Cosmos-Policy (152 GB)
bash data_preparation/prepare_data.sh robocasa_mg  --root data   # RoboCasa MimicGen, 300-demo protocol (816 GB)
bash data_preparation/prepare_data.sh policy       --root data   # all of the above
```

Outputs: `data/cosmos_libero/`, `data/cosmos_robocasa/`, `data/robocasa_mg/` (episode JSONL + `stats*.json`;
images stay in the HDF5 files).

### Training

```bash
python -m app.main --fname configs/lala_policy/base.yaml --devices cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5 cuda:6 cuda:7
```

| config | data | views | chunk | epochs |
|---|---|---|---|---|
| `base.yaml` | LIBERO, 4 suites (Cosmos Policy replays) | agentview + wrist | 16 | 8 |
| `robocasa.yaml` | RoboCasa, 24 tasks, about 50 human demos per task | left + right + wrist | 32 | 12 |
| `robocasa_mg300.yaml` | RoboCasa, 300 MimicGen demos per task | left + right + wrist | 32 | 3 |

Global batch 256; about 5 hours for LIBERO and 14 hours for RoboCasa on 8 x H100.

### Evaluation

```bash
bash evals/lala_policy/run_libero_all.sh checkpoints/lala-policy-libero.pth.tar lala-policy-libero 50 16          # 4 suites x 10 tasks x 50 episodes, 16 processes
bash evals/lala_policy/run_robocasa_all.sh checkpoints/lala-policy-robocasa50.pth.tar lala-policy-robocasa 50 12  # 24 tasks x 50 episodes on the 5 held-out scenes
```

Decoding the imagined frames:
[`evals/lala_policy/README.md`](evals/lala_policy/README.md).

### Checkpoints

| model | training data | weights |
|---|---|---|
| LaLa-Policy (LIBERO) | LIBERO, 4 suites (Cosmos Policy replays) | [lala-policy-libero](https://huggingface.co/LaLa-World/lala-policy-libero) |
| LaLa-Policy (RoboCasa) | RoboCasa, 24 tasks, about 50 human demos per task | [lala-policy-robocasa50](https://huggingface.co/LaLa-World/lala-policy-robocasa50) |
| LaLa-Policy (RoboCasa, MimicGen) | RoboCasa, 300 MimicGen demos per task | [lala-policy-robocasa300](https://huggingface.co/LaLa-World/lala-policy-robocasa300) |

## Decoder

Used only for visualization. Pretrained decoders:
[lala-decoder-dinov2-s](https://huggingface.co/LaLa-World/lala-decoder-dinov2-s),
[lala-decoder-dinov3-l](https://huggingface.co/LaLa-World/lala-decoder-dinov3-l),
[lala-decoder-siglip2-so400m](https://huggingface.co/LaLa-World/lala-decoder-siglip2-so400m).

```bash
bash decoder/launch.sh decoder/configs/dinov2s.yaml                                                        # train; dinov3l.yaml, siglip2so400m.yaml
python -m decoder.recon --ckpt checkpoints/lala-decoder-dinov2-s.pt --images a.png b.png --out recon.png   # [originals; reconstructions]
```

The planning and policy evaluations decode imagined futures with `--decoder-ckpt` (`--save-pred-decode N` and
`--save-imagine N`); details in [`decoder/README.md`](decoder/README.md).

## Video generation baseline

The paper compares LaLa-World with a generative world model built on [RAEv2](https://github.com/nanovisionx/RAEv2):
the same DINOv3-L/16 encoder, language actions and training transitions, but a DiT-XL predictor that denoises the
next-frame latent instead of regressing it. `RAEv2/` holds the trimmed upstream code, the world-model trainer and the
planning backend; setup and details in [`RAEv2/README.md`](RAEv2/README.md).

```bash
cd RAEv2
pip install timm && pip install --no-deps "git+https://github.com/nanovisionx/gmuon.git"
bash scripts/download_weights.sh                      # RAE encoder/decoder, ImageNet stage-2 DiT, Qwen3-0.6B
bash scripts/train.sh configs/rae_xl.yaml             # 8 x H100, 12 h  (configs/rae_dit7.yaml: 1/4-depth DiT)
cd ..
CK=RAEv2/runs/rae_xl/checkpoints/step-0073767.pt
bash RAEv2/scripts/eval_planning.sh $CK RAEv2/runs/rae_xl/planning                                # 6 domains, 8 GPUs, 1 denoising step (NFE=5 for 5)
python -m evals.lala_world.run_planning --wm rae --ckpt $CK --env wall --episodes 96 --rae-nfe 1   # one domain
```

## Repository layout

```
data_preparation/   download and preprocessing scripts, normalization specs (specs/, lang_bins/)
docker/, scripts/   Dockerfile, dependency and simulator setup, pretrained-model download
pyproject.toml      package and extras (sim, data, decoder, dev)
app/, configs/      LaLa-World and LaLa-Policy training code and configs (entry point app/main.py)
evals/              planning evaluation, policy rollouts, simulators and the CEM planner
decoder/            latent-to-pixel decoder
RAEv2/              RAEv2 generative world-model baseline (trainer and planning backend)
tests/              unit tests (pytest tests)
```

## Citation

```bibtex
@article{song2026lalaworld,
  title   = {LaLa-World: Scaling Latent World Models with Natural Language Actions},
  author  = {Song, Junha and Gu, Geonmo and Park, Jeongeun and Nam, Heejeong and Maes, Lucas and Heo, Byeongho and Han, Dongyoon and Yun, Sangdoo},
  journal = {arXiv preprint arXiv:2610.27851},
  year    = {2026}
}
```

## Acknowledgements

- [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms): this repository is built on it (training
  scaffold, simulators, planner, evaluation data).
- [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm): the Wall, PointMaze, Push-T and deformable environments.
- [galilai-group/stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) and
  [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm): the OGBench-Cube and Reacher environments, data and
  evaluation protocol.
- [nanovisionx/RAEv2](https://github.com/nanovisionx/RAEv2): the generative world-model baseline and the decoder recipe.
- [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T): the flow-matching action head of LaLa-Policy.
- [nvidia/LIBERO-Cosmos-Policy](https://huggingface.co/datasets/nvidia/LIBERO-Cosmos-Policy) and
  [nvidia/RoboCasa-Cosmos-Policy](https://huggingface.co/datasets/nvidia/RoboCasa-Cosmos-Policy): the policy
  training data and evaluation protocol.

## License

This project is licensed under CC-BY-NC 4.0. See [THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md) for third-party components.
