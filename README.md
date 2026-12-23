# Unsupervised Seal Tracking with DINOv2

Can a vision model that was never trained on seals find and follow them in video, with no labels, no annotations and no training?

This project uses the patch features of [DINOv2](https://github.com/facebookresearch/dinov2) (ViT-S/14), a self-supervised Vision Transformer, to localise and track seals in three videos. A seal is located by cosine similarity to a few hand-picked reference patches, then followed with a motion-constrained tracker. The notebooks also compare feature resolutions (including the learned upsampler [FeatUp](https://github.com/mhamilton723/FeatUp)) and look at what the model's attention heads focus on without any prompt.

![Single-seal tracking on video 1](assets/tracking_demo.gif)

## How it works

1. **Features**: each frame is resized to 518x518 and passed through DINOv2. The 14x14 pixel patches give a 37x37 grid of 384-dimensional features.
2. **Reference**: a few patches on the seal in the first frame are averaged into one reference feature. This is the only manual input.
3. **Similarity**: every patch in every frame is scored by cosine similarity to the reference.
4. **Tracking**: the search is limited to a window around the previous box, frames whose best matches are too weak get no box, and the box covers the top 3% most similar patches.
5. **Multi-seal**: connected components of high-similarity patches become detections, and track IDs are kept by matching each detection to the nearest previous centre.

## Results

| Notebook | Question | Finding |
|---|---|---|
| [01](notebooks/01_dino_feature_exploration_and_tracking.ipynb) | Can similarity alone track one seal? | Yes while the seal is visible. The white wake behind the seal is also seal-like, and the tracker loses the seal when it dives. |
| [02](notebooks/02_resolution_experiment_518_vs_728.ipynb) | Does a larger input (728 vs 518) help? | The 52x52 grid gives a tighter, more seal-shaped response, at roughly twice the compute. The wake problem remains. |
| [03](notebooks/03_multi_seal_tracking.ipynb) | Can it track several seals and keep their IDs? | It undercounts (4.5 detections per frame for 5 to 8 visible seals). Splitting merged blobs with KMeans matched the hand count better in 10 of 11 sampled frames (tied in the other). IDs swap when seals swim close together. |
| [04](notebooks/04_attention_maps.ipynb) | What does the model attend to on its own? | Some attention heads highlight the seals with no prompt at all, but also other salient objects such as the dock. |
| [05](notebooks/05_Featup_resolution.ipynb) | Does FeatUp's 512x512 upsampling help? | Cleaner maps and a flatter background, but no sharper seal boundary than native DINOv2. Not worth the extra compute for box-level tracking. |

**Similarity to the seal at two input resolutions** (notebook 02)

![Similarity map at 518 vs 728](outputs/figures/resolution_similarity_comparison.png)

**Seal counts against 11 hand-counted frames** (notebook 03)

![Detected vs visible seals](outputs/figures/detection_count_vs_manual.png)

**Native DINOv2 vs input upscaling vs FeatUp** (notebook 05)

![Similarity map comparison with FeatUp](outputs/featup/similarity_map_comparison.png)

All figures are in [`outputs/`](outputs/), and the tracking videos are in [`outputs/videos/`](outputs/videos/).

## Limitations

- The reference patches are picked by hand for each video.
- Foam and wake look similar to the seal and cause false positives.
- Seals that dive or are partly submerged are often lost.
- Similar-looking seals are hard to tell apart, so IDs swap in groups.
- The multi-seal detector keeps the top 5% of patches, so its detection count barely changes with the number of seals present.

## Project structure

```
├── notebooks/            01-05, run in order
├── src/seal_tracking.py  shared feature, tracking and plotting functions
├── outputs/              saved figures, attention maps and tracking videos
├── assets/               README media
├── third_party/FeatUp/   FeatUp, patched to run without CUDA (see PATCHES.md)
└── data/
    ├── raw_videos/       input videos (not in the repo)
    └── frames/           extracted frames (created by the notebooks)
```

## Running it

```bash
conda env create -f environment.yml
conda activate seal-tracking

# only needed for notebook 05
pip install --no-build-isolation ./third_party/FeatUp
```

Or use `pip install -r requirements.txt` in a virtual environment.

The raw videos (about 370 MB) are not included in the repository because of their size. Put them in `data/raw_videos/` as `seal_01.mp4`, `seal_02.mp4` and `seal_03.mp4`, then run the notebooks in order. Notebook 01 extracts the frames that later notebooks use.

Everything runs on CPU. On an Apple Silicon laptop each notebook takes between 15 seconds and 3 minutes. A CUDA GPU is used automatically if available.

## Acknowledgements

- [DINOv2](https://github.com/facebookresearch/dinov2) by Meta AI Research
- [FeatUp](https://github.com/mhamilton723/FeatUp) by Mark Hamilton, Stephanie Fu et al. (MIT license)
