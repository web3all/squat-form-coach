# Squat Pose Correction and Feedback from a Photo

From one photo of person at the bottom of a squat, the system detects five form errors (shallow depth, knee cave, forward lean, heel lift, lateral shift), draws a corrected skeleton over the photo, and writes coaching text.

1. **Pose:** a frozen MediaPipe (BlazePose) model gives 17 keypoints.
2. **Error detection:** a keypoint MLP or skeleton graph network, pretrained on synthetic poses and fine-tuned on real ones; errors the camera view cannot show are marked not assessable.
3. **Correction:** a residual network moves the joints the detected errors involve.
4. **Coaching text:** Qwen3-VL-2B with LoRA, fine-tuned on grounded annotation.

## Data (not included)

The datasets, extracted frames, checkpoints, result files and the report and poster sources are not in this repository. 

| Dataset                               | Source                                                                                                                             |
|---------------------------------------|------------------------------------------------------------------------------------------------------------------------------------|
| EC3D (Zhao et al., ACCV 2022)         | `data_3D.pickle` in `data/EC3D/` of https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises                    |
| REHAB24-6 (Cernek et al., SISAP 2024) | https://zenodo.org/records/13305826                                                                                                |
| Penn Action (Zhang et al., ICCV 2013) | https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz (the link in the dataset's README, https://github.com/dreamdragon/PennAction) |
| MediaPipe pose model | https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task    |


## Layout

| Path                   | Contents |
|------------------------|--- |
| `src/squatform/`       | the package: shared definition, data, models, training and evaluation commands |
| `src/squatform/synth/` | the parametric 3D squat model that generates synthetic training pairs |
| `src/squatform/real/` | importers for EC3D  and REHAB24-6, the Penn Action qualitative run, shared detected-keypoint helpers (`build_real`), and the MediaPipe wrapper |
| `src/squatform/feedback/` | Stage 3: annotation, training examples, LoRA SFT, DPO, evaluation, judge ratings |


## Setup
Python 3.11 or later, managed with [uv](https://docs.astral.sh/uv/): `uv sync` resolves the dependencies in `pyproject.toml` from your configured index.

```bash
uv sync
```

## Running
Every command is `uv run python -m squatform.<module>...` from the repository root;