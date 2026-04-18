<div align="center">

# SoccerNet Game State Reconstruction
## End-to-End Athlete Tracking and Identification on a Minimap

[[Paper](https://arxiv.org/abs/2404.11335)] [[Video](https://www.youtube.com/watch?v=UDeSdOR9Ing)] [[Demo](https://www.youtube.com/watch?v=0JRB7hjyOOk)] [[Tutorial](https://www.youtube.com/watch?v=Ir-6D3j_lkA)] [[Website](https://www.soccer-net.org/tasks/new-game-state-reconstruction)] [[TrackLab](https://github.com/TrackingLaboratory/tracklab)] [[EvalAI](https://eval.ai/web/challenges/challenge-page/2251/overview)]

[![arXiv](https://img.shields.io/badge/arXiv-2404.11335-<COLOR>.svg)](https://arxiv.org/abs/2404.11335) [![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/soccernet-game-state-reconstruction-end-to/game-state-reconstruction-on-soccernet-gsr)](https://paperswithcode.com/sota/game-state-reconstruction-on-soccernet-gsr?p=soccernet-game-state-reconstruction-end-to)

</div>

![Gamestate example](images/soccerner_gsr_gif-3.gif)

## What Problem This Solves

Broadcasting a soccer match gives viewers a single moving camera angle. Coaches, analysts, and fans want more: a real-time bird's-eye view showing **every player's position, identity, and role** — like a video game minimap — without requiring GPS vests, RFID chips, or multi-camera stadium installations.

**SoccerNet Game State Reconstruction (GSR)** takes a standard broadcast video as input and produces:

- The **2D pitch position** of every visible person (players, goalkeepers, referees)
- Their **role** (player, goalkeeper, referee, other)
- Their **jersey number**
- Their **team** (left or right relative to the camera)
- The **ball position** on the pitch

The output is rendered as a broadcast video with player tracking overlay and a compact radar minimap, plus an interactive web-based bird's-eye viewer.

## Key Features

- **Broadcast overlay with radar minimap** — The output video preserves the original match footage, overlays player tracking ellipses with jersey numbers, and adds a compact BEV radar in the bottom-right corner.
- **Ball tracking on pitch** — Ball position is shown on both the video radar and the web BEV viewer.
- **Last-known position persistence** — When players leave the camera view, their last-known position remains on the minimap (dimmed) until they reappear.
- **Interactive web BEV viewer** — An HTML5 Canvas replay with play/pause, scrub, speed controls, and interpolated player movement. Opens directly in a browser with no server needed.
- **Player name mapping** — In the web viewer, assign player names to jersey numbers. Names persist in `localStorage` across sessions.
- **Pipeline progress logging** — Console output shows which pipeline stage is running, with timing information and a completion banner.
- **Disk footprint reduction** — Heavy intermediate data (embeddings, body masks) is stripped from saved state files, reducing them from ~17MB to ~300KB.

## How It Works

The pipeline chains together several deep learning models, each handling one subtask:

```
Input Video
    │
    ▼
┌─────────────────┐
│  YOLOv11        │  Detect bounding boxes for all people + ball
│  (bbox_detector) │
└────────┬────────┘
         ▼
┌─────────────────┐
│  PRTReid        │  Extract appearance embeddings for re-identification
│  (reid)         │
└────────┬────────┘
         ▼
┌─────────────────┐
│  StrongSORT     │  Link detections across frames into tracks
│  (track)        │
└────────┬────────┘
         ▼
┌─────────────────┐
│  NBJW Calib     │  Detect pitch lines and compute camera calibration
│  (pitch + calib)│
└────────┬────────┘
         ▼
┌─────────────────┐
│  EasyOCR/MMOCR  │  Read jersey numbers from player crops
│  (jersey_number)│
└────────┬────────┘
         ▼
┌─────────────────┐
│  KMeans + Logic │  Cluster teams by jersey color, assign left/right
│  (team + side)  │
└────────┬────────┘
         ▼
    Output Video + Web BEV Viewer
```

Each module runs independently and can be replaced or skipped. Results are saved as a compressed state file (`.pklz`) so you can re-run later stages without re-processing earlier ones.

For detailed architecture documentation, see [architecture.md](architecture.md).

## Quick Start

### 1. Install

```bash
git clone https://github.com/SoccerNet/sn-gamestate.git
cd sn-gamestate
uv venv --python 3.9
uv pip install -e .
uv run mim install mmcv==2.0.1
```

Alternatively, use conda:
```bash
conda create -n tracklab pip python=3.9 pytorch==1.13.1 torchvision==0.14.1 pytorch-cuda=11.7 -c pytorch -c nvidia -y
conda activate tracklab
pip install -e .
mim install mmcv==2.0.1
```

### 2. Run on the SoccerNet Dataset

```bash
uv run tracklab -cn soccernet
```

This processes one validation sequence, downloading the dataset and model weights automatically on first run.

### 3. Run on Your Own Video

```bash
set TRACKLAB_VIDEO_PATH=/path/to/your/video.mp4
uv run tracklab -cn soccernet dataset=youtube dataset.eval_set=val eval_tracking=False modules/jersey_number_detect=easyocr
```

On Linux/macOS, use `export` instead of `set`.

### 4. View Results

After the pipeline completes, you'll find the output in the timestamped directory under `outputs/`:

```
outputs/sn-gamestate/YYYY-MM-DD/HH-MM-SS/
├── visualization/
│   ├── videos/           # MP4 with broadcast overlay + radar minimap
│   └── bev_web/          # Interactive web BEV viewer
│       └── <video_name>/
│           ├── bev_replay.html   # Open this in a browser
│           ├── frames.jsonl      # Per-frame detection data
│           ├── manifest.json     # Video metadata
│           └── Radar.png         # Pitch background image
└── states/               # Saved pipeline state (.pklz)
```

- **Video output**: Open the `.mp4` file in `visualization/videos/`.
- **Web BEV viewer**: Open `bev_replay.html` directly in your browser (no server needed — data is embedded in the HTML).

## Configuration

This project uses [Hydra](https://hydra.cc/) for configuration. Key config files:

| File | Purpose |
|------|---------|
| `sn_gamestate/configs/soccernet.yaml` | Main config: pipeline modules, paths, machine settings |
| `sn_gamestate/configs/visualization/gamestate.yaml` | Visualization: which overlays to render |
| `sn_gamestate/configs/engine/soccernet_offline.yaml` | Engine: callbacks (progress, logging, export) |
| `sn_gamestate/configs/dataset/youtube.yaml` | Custom video input via `TRACKLAB_VIDEO_PATH` |

Common overrides:
```bash
# Skip evaluation (for custom videos)
eval_tracking=False

# Use EasyOCR instead of MMOCR for jersey numbers
modules/jersey_number_detect=easyocr

# Limit to first N frames (for testing)
dataset.nframes=50

# Disable video export (keep only web BEV)
visualization.save_videos=False
```

## Reducing Disk Usage

Each pipeline run creates a new timestamped output directory. Over time this accumulates.

**Automatic**: The `StateSlimmer` callback (enabled by default) strips heavy intermediate columns (embeddings, body masks, visibility scores) from the saved state before writing, reducing `.pklz` files from ~17MB to ~300KB.

**Manual cleanup**: Remove old output directories, keeping only the 3 most recent:
```bash
python scripts/cleanup_outputs.py --outputs-dir outputs/sn-gamestate --keep 3
```

Add `--dry-run` to preview what would be deleted.

## Web BEV Viewer

The web viewer is a self-contained HTML file that plays back the bird's-eye detection data with smooth interpolation.

**Controls:**
- Play/Pause, scrub bar, speed selection (0.5x–2x)
- Timer offset adjustment (to sync with match clock)

**Player Name Mapping:**
1. Click "Player Names" in the control bar
2. Enter names next to jersey numbers (organized by team)
3. Names replace jersey numbers on the pitch display
4. Names persist in browser `localStorage` — they'll be there next time you open the file

## Evaluation

The GS-HOTA metric evaluates tracking and identification quality. It extends the standard HOTA metric with:
- **Localization similarity**: Gaussian kernel over Euclidean distance in pitch coordinates (τ = 5m)
- **Identification similarity**: All attributes (role, team, jersey number) must match

Evaluation runs automatically when processing SoccerNet dataset sequences. For custom videos, disable it with `eval_tracking=False`.

## Troubleshooting

- **Out of memory**: Lower `batch_size` values in `soccernet.yaml` under "Machine configuration"
- **Slow first run**: Model weights and dataset download automatically — this is normal
- **Missing detections**: Some players may not be detected in every frame. The last-known position feature helps maintain continuity on the minimap.
- **Update**: Run `git pull` then `uv pip install -e .` to stay current

## References

 - Bbox detection: YOLOv11 [[Code](https://github.com/ultralytics/ultralytics)]
 - Re-Identification: PRTReid [[Paper](https://arxiv.org/abs/2401.09942)] [[Code](https://github.com/VlSomers/Prtreid)] | BPBreID [[Paper](https://arxiv.org/abs/2211.03679)][[Code](https://github.com/VlSomers/bpbreid)]
 - Camera calibration: TVCalib [[Paper](https://arxiv.org/abs/2207.11709)] [[Code](https://github.com/MM4SPA/tvcalib/tree/main)] | NBJW [[Code](https://github.com/mguti97/No-Bells-Just-Whistles)] | PnLCalib [[Code](https://github.com/mguti97/PnLCalib)]
 - Jersey number recognition: MMOCR [[Paper](https://arxiv.org/abs/2108.06543)] [[Code](https://github.com/open-mmlab/mmocr)] | EasyOCR [[Code](https://github.com/JaidedAI/EasyOCR)]

## Citation

If you use this repository for your research, please cite:

[SoccerNet Game State Reconstruction](https://arxiv.org/abs/2404.11335):
```
@inproceedings{Somers2024SoccerNetGameState,
        title = {{SoccerNet} Game State Reconstruction: End-to-End Athlete Tracking and Identification on a Minimap},
        author = {Somers, Vladimir and Joos, Victor and Giancola, Silvio and Cioppa, Anthony and Ghasemzadeh, Seyed Abolfazl and Magera, Floriane and Standaert, Baptiste and Mansourian, Amir Mohammad and Zhou, Xin and Kasaei, Shohreh and Ghanem, Bernard and Alahi, Alexandre and Van Droogenbroeck, Marc and De Vleeschouwer, Christophe},
        booktitle = cvsports,
	shortjournalproceedings = {2024 IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Work. (CVPRW)},
        month = Jun,
        year = {2024},
        address = city-seattle,
}
```

[TrackLab](https://github.com/TrackingLaboratory/tracklab):
```
@misc{Joos2024Tracklab,
	title = {{TrackLab}},
	author = {Joos, Victor and Somers, Vladimir and Standaert, Baptiste},
	journal = {GitHub repository},
	year = {2024},
	howpublished = {\url{https://github.com/TrackingLaboratory/tracklab}}
}
```

[PRTReid](https://arxiv.org/html/2401.09942v1):
```
@inproceedings{Mansourian2023Multitask,
	title = {Multi-task Learning for Joint Re-identification, Team Affiliation, and Role Classification for Sports Visual Tracking},
	author = {Mansourian, Amir M. and Somers, Vladimir and De Vleeschouwer, Christophe and Kasaei, Shohreh},
	booktitle = mmsports,
	shortjournalproceedings = {Proc. 6th Int. Work. Multimedia Content Anal. Sports},
	pages = {103–112},
	month = Oct,
	year = {2023},
	publisher = {ACM},
	address = city-ottawa,
	doi = {10.1145/3606038.3616172},
	url = {https://doi.org/10.1145/3606038.3616172}
}
```
