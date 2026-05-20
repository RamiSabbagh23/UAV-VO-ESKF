# DLVision

UAV state estimation combining an Extended Kalman Filter (ESKF) with learned
monocular visual odometry, evaluated in real-time via AirSim.

> **License**: MIT — see [LICENSE](LICENSE) for full terms and third-party notices.

## Included

- `src/fusionUAV/`: ESKF runtime, control, sensors, and visualization
- `src/vonet/`: visual odometry models, training, preprocessing, and utilities
- `scripts/`: runnable entry scripts
- `configs/`: active YAML configs

## Main Entry Points

ESKF + sensors:

```powershell
python scripts\main.py
```

VO only:

```powershell
python scripts\main_vo.py
```

## Optional Utilities

- `scripts/train_model.py`: retrain the VO model
- `scripts/eval_model.py`: offline evaluation
- `scripts/collect_data.py`: AirSim data collection
- `scripts/process_data.py`: dataset preprocessing
- `scripts/benchmark_modes.py`: four-mode comparison runner

These utilities require external datasets or will generate new outputs locally.

## Pretrained Weights (not included in repo)

The repository does **not** distribute third-party model weights.
You must download them manually and place them at the paths below:

| File | Source | Place at |
|---|---|---|
| `tartanvo_1914.pkl` | [Azure](https://tartanair.blob.core.windows.net/tartanvo/models/tartanvo_1914.pkl) or [CMU Box](https://cmu.box.com/shared/static/t1a5u4x6dxohl89104dyrsiz42mvq2sz.pkl) | `models/tartanvo_1914.pkl` |
| `joint_stage2.pt` | Provided separately by the author | `checkpoints/joint_stage2.pt` |

Create the directories if they don't exist:
```powershell
mkdir models, checkpoints
```

## Installation

```powershell
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Notes:
- Python `3.8+`
- AirSim must already be installed and running
- CUDA is optional
- `pyqtgraph` may require a Qt backend such as `PyQt5`

`installation.txt` is kept as a legacy setup note.

## Config Notes

- `configs/eskf_config.yaml`: active ESKF runtime config
- `configs/vo_only_live.yaml`: active VO-only runtime config
- the packaged checkpoint path is already patched to `checkpoints/joint_stage2.pt`

## Attribution

This project builds on the following works:

- **TartanVO** — Wang, Wenshan; Hu, Yaoyu; Scherer, Sebastian. CMU AirLab (2020).
  [github.com/castacks/tartanvo](https://github.com/castacks/tartanvo) — BSD 3-Clause License.
  The VO architecture (`TartanVOModel`) and the pretrained optical-flow backbone
  (`tartanvo_1914.pkl`) originate from this work. The model code in this repo is
  a clean PyTorch reimplementation; no source files were copied from TartanVO.

- **PWC-Net** — Sun et al., CVPR 2018.
  [arxiv.org/abs/1709.02371](https://arxiv.org/abs/1709.02371).
  The optical-flow network architecture. Implemented from scratch in
  `src/vonet/models/pwc_net.py`; no code from NVIDIA's original repository is included.

- **AirSim** — Microsoft Corporation.
  [github.com/microsoft/AirSim](https://github.com/microsoft/AirSim) — MIT License.
  Used as the UAV simulation and sensor environment.

Full third-party license text is in [LICENSE](LICENSE).

## Excluded From Repo

- `models/` and `checkpoints/` — large weight files (see above for download instructions)
- `outputs/`, `ToPlot/`, `Latex/` — generated results
- Backups, archives, and cached bytecode
