# Data preparation

All scripts take `--root DIR` (default `$LALA_DATA_ROOT`, else `./data`) and write into that directory.
`prepare_data.sh <target>` runs the download and build steps below in order; each step can also be run on its own.

```bash
bash data_preparation/prepare_data.sh world  --root data --workers 24    # sim + droid + openvid + edit + eval
bash data_preparation/prepare_data.sh policy --root data --workers 24    # libero + robocasa + robocasa_mg
```

The episode JSONLs name their frames relative to the root, so the root can move; the pair JSONLs embed absolute
paths (rebuild them after moving the data).

## Layout

```
data/
  sim_raw/            raw downloads: pusht_noise/ point_maze/ wall_single/ metaworld/data/ deformable/{rope,granular}/ droid_lerobot/ lewm/
  <dataset>/frames/   JPEG frames decoded from the raw tensors (wall, point_maze, rope, granular); frames-NNN.tar (cube, reacher)
  metaworld/videos/   one mp4 per episode, copied out of the parquet files
  jsonl/traj/         <dataset>.jsonl   one line per episode (world-model training)
  jsonl/pair/         omniedit.jsonl sharegpt.jsonl   one line per (image, instruction, image) pair
  openvid_raw/        sequences.jsonl frames/frames-NNN.tar outputs/captions.jsonl
  omniedit_raw/ omniedit/frames/ sharegpt_raw/ sharegpt/image/
  eval_only/          robocasa/combine_all_im256.hdf5 franka_custom/data/   (planning evaluation only)
  cosmos_libero_raw/ cosmos_libero/{jsonl,stats.json}
  cosmos_robocasa_raw/ cosmos_robocasa/{jsonl,stats.json}
  robocasa_mg_raw/ robocasa_mg/{hdf5,jsonl,stats_300.json}
```

A frame in an episode record is a JPEG path (`wall/frames/ep0000/000000.jpg`), a frame of an mp4
(`sim_raw/pusht_noise/train/obses/episode_000.mp4#17`: Push-T, Meta-World, DROID) or a JPEG inside a tar
(`openvid_raw/frames/frames-036.tar#121847808+17559`: OpenVid, Cube, Reacher); `app/lala_world/data/frames.py` reads all three
(mp4 frames are decoded with PyAV). Only the four tensor-based simulators are extracted to files, which keeps the
number of files on disk small.

`specs/<dataset>_v1.yaml` (action/proprio mean, std, clip bounds) and `lang_bins/<dataset>_v1.yaml` (quantile bins
and phrases for the qualitative descriptions) are the normalization used by the paper. The builders read them and
abort if the rebuilt data disagree with them; `--stats-only` regenerates them from scratch.

## LaLa-World

| dataset | source | download | built |
|---|---|---|---|
| Wall, PointMaze, Push-T, Meta-World | [facebook/jepa-wms](https://huggingface.co/datasets/facebook/jepa-wms) | 6 GB (zips) | 97 GB raw, 3 GB frames, 0.6 GB Meta-World mp4s |
| Rope, Granular | [DINO-WM OSF release](https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28) | 16 GB (split zip) | 0.7 GB frames |
| OGBench-Cube, Reacher | [quentinll/lewm-cube](https://huggingface.co/datasets/quentinll/lewm-cube), [quentinll/lewm-reacher](https://huggingface.co/datasets/quentinll/lewm-reacher) | 70 GB | 201 GB raw, 38 GB frames |
| DROID | [lerobot/droid_1.0.1](https://huggingface.co/datasets/lerobot/droid_1.0.1) | 415 GB | frames stay in the videos |
| OpenVid-1M sequences | [LaLa-World/openvid-frame-sequences-1M](https://huggingface.co/datasets/LaLa-World/openvid-frame-sequences-1M) | 54 GB | frames stay in the tars |
| OmniEdit | [TIGER-Lab/OmniEdit-Filtered-1.2M](https://huggingface.co/datasets/TIGER-Lab/OmniEdit-Filtered-1.2M), every 4th shard | 745 GB | 32 GB frames |
| ShareGPT-4o-Image | [FreedomIntelligence/ShareGPT-4o-Image](https://huggingface.co/datasets/FreedomIntelligence/ShareGPT-4o-Image), I2I split | 171 GB | 161 GB images |
| RoboCasa demos, Franka trajectories (evaluation only) | [facebook/jepa-wms](https://huggingface.co/datasets/facebook/jepa-wms) | 5 GB | - |

The configs train on `droid.jsonl` alone (about 40% of `lerobot/droid_1.0.1` by size), and the OpenVid-1M sequences
cover 8.5% of its clips (87,002 of 1,019,957). Training on more of both is worth considering to inject more world
knowledge.

**Simulation** (`sim`): one transition = 5 simulator steps (Wall, PointMaze, Push-T, Meta-World) or one push (Rope,
Granular); frames are stored densely and every window start is a transition.

```bash
python data_preparation/download_sim.py --root data                        # needs zip/unzip for the OSF split archive
for env in wall point_maze pusht metaworld rope granular; do
  python data_preparation/build_sim_traj.py --env $env --root data --workers 24
done
```

**OGBench-Cube, Reacher** (`swm`): the [LeWM](https://github.com/lucas-maes/le-wm) release, 10,000 episodes of 200
steps per environment; one transition = 5 steps. The frames are re-encoded into tars of JPEGs.

```bash
python data_preparation/download_sim.py --root data --env cube reacher
for env in cube reacher; do
  python data_preparation/build_sim_traj.py --env $env --root data --workers 24
done
```

**DROID** (`droid`): every 4th frame of the 15 fps video, one transition per retained frame, action = end-effector
delta (xyz, euler, gripper). `droid.jsonl` takes the `exterior_1_left` camera; `droid_exterior_2_left.jsonl` and
`droid_wrist_left.jsonl` take the other two (same episodes and actions) and are used by adding them to a config. The
records refer to frames of the downloaded AV1 videos (about 300 episodes per file); nothing is extracted.

```bash
python data_preparation/droid/download_droid.py --root data
python data_preparation/droid/build_droid_traj.py --root data --workers 24     # a few minutes
python data_preparation/droid/validate_droid_traj.py --root data
```

**OpenVid-1M** (`openvid`): ten frames 0.5 s apart per sequence; the condition for each adjacent pair is a change
caption written by Qwen3-VL-30B-A3B-Instruct. The frames (64 tars, left packed; the records point at the JPEG
bytes inside them) and the captions (`outputs/captions.jsonl`) are on the Hub and `download_openvid.py` fetches
both. To regenerate the captions, serve the VLM behind an OpenAI-compatible endpoint:

```bash
python data_preparation/openvid/download_openvid.py --root data
export OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=none
python data_preparation/openvid/caption_sequences.py --root data --model Qwen/Qwen3-VL-30B-A3B-Instruct --workers 32   # 1,049,364 requests
python data_preparation/openvid/build_openvid_traj.py --root data --workers 16
python data_preparation/openvid/validate_openvid_traj.py --root data
```

`openvid/raw/` rebuilds the frame sequences from the original OpenVid-1M videos (see its README); pack its
`frames/<bucket>/` directories into `frames/frames-NNN.tar` files before building the JSONL.

**OmniEdit, ShareGPT-4o-Image** (`edit`): one line per edit pair; the edit instruction is the condition.

```bash
python data_preparation/edit/download_omniedit.py --root data            # --all for every shard
python data_preparation/edit/build_omniedit_pair.py --root data --workers 32
python data_preparation/edit/download_sharegpt.py --root data
python data_preparation/edit/build_sharegpt_pair.py --root data
```

**Planning-only data** (`eval`): the RoboCasa demonstrations (zero-shot planning targets) and the Franka
trajectories (DROID action score), into `data/eval_only/`.

```bash
python data_preparation/download_eval_only.py --root data
```

## LaLa-Policy

| dataset | source | download | notes |
|---|---|---|---|
| LIBERO (Cosmos Policy replays) | [nvidia/LIBERO-Cosmos-Policy](https://huggingface.co/datasets/nvidia/LIBERO-Cosmos-Policy) | 22 GB | 1,700 demos + 2,000 rollouts, 4 suites |
| RoboCasa (Cosmos Policy replays) | [nvidia/RoboCasa-Cosmos-Policy](https://huggingface.co/datasets/nvidia/RoboCasa-Cosmos-Policy) | 152 GB | 1,199 demos + 1,291 rollouts, 24 tasks |
| RoboCasa MimicGen (300-demo protocol) | RoboCasa `mg_im` Box links (`policy/robocasa_mg_urls.tsv`) | 816 GB | 300 demos per task via the in-file `mask/300_demos`; repacked to 46 GB |

```bash
python data_preparation/policy/download_cosmos.py --root data --what libero
python data_preparation/policy/build_cosmos_libero_jsonl.py --root data
python data_preparation/policy/download_cosmos.py --root data --what robocasa
python data_preparation/policy/build_cosmos_robocasa_jsonl.py --root data
bash   data_preparation/policy/download_robocasa_mg.sh --root data 8        # 8 parallel downloads, resumable
python data_preparation/policy/verify_robocasa_mg.py --root data
python data_preparation/policy/build_robocasa_mg_jsonl.py --root data --mask 300_demos --workers 24
```

The policy JSONL records keep actions and proprio inline and point at the HDF5 files for images; `stats.json`
(`stats_300.json` for MimicGen) holds the min/max used for normalization.
