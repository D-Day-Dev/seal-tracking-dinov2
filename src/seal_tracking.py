"""Shared helpers for the seal tracking notebooks.

Everything here works on DINOv2 patch features laid out as a (grid, grid, dim)
array. Bounding boxes are (x_min, y_min, x_max, y_max) in patch-grid units
unless a function says otherwise.
"""

import contextlib
import io
import warnings
from pathlib import Path

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
VIDEO_DIR = DATA_DIR / "raw_videos"
FRAME_DIR = DATA_DIR / "frames"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
VIDEO_OUTPUT_DIR = OUTPUT_DIR / "videos"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
PATCH_SIZE = 14


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@contextlib.contextmanager
def quiet_loading():
    """Hide torch.hub cache messages and the optional-xFormers warnings while loading models."""
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


def load_dinov2(device, name="dinov2_vits14"):
    with quiet_loading():
        model = torch.hub.load("facebookresearch/dinov2", name)
    return model.to(device).eval()


def make_transform(image_size):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def extract_frames(video_path, output_dir, frame_interval):
    """Save every `frame_interval`-th frame as frame_XXXX.jpg (XXXX = frame index).

    Old frames in output_dir are removed first so runs with different
    intervals never mix.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in output_dir.glob("frame_*.jpg"):
        old_frame.unlink()

    cap = cv2.VideoCapture(str(video_path))
    frame_idx = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            cv2.imwrite(str(output_dir / f"frame_{frame_idx:04d}.jpg"), frame)
            saved_count += 1

        frame_idx += 1

    cap.release()
    return sorted(output_dir.glob("frame_*.jpg"))


def video_info(video_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    return {
        "fps": fps,
        "frames": frame_count,
        "resolution": f"{width} x {height}",
        "duration_s": round(frame_count / fps, 2),
    }


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def extract_dino_patch_features(image_path, model, transform, device):
    """Return (PIL image, patch features of shape (grid, grid, dim), grid size)."""
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model.forward_features(image_tensor)

    patch_tokens = features["x_norm_patchtokens"]
    batch_size, num_patches, feature_dim = patch_tokens.shape
    grid_size = int(num_patches ** 0.5)

    patch_grid = patch_tokens.reshape(batch_size, grid_size, grid_size, feature_dim)
    patch_features = patch_grid[0].cpu().numpy()

    return image, patch_features, grid_size


def reference_from_points(patch_features, points):
    """Average the features at a list of (row, col) patches into one reference vector."""
    return np.mean([patch_features[y, x] for y, x in points], axis=0)


def compute_similarity_map(patch_features, reference_feature):
    """Cosine similarity between every patch and the reference feature."""
    patch_features = patch_features.astype(np.float64)
    reference_feature = reference_feature.astype(np.float64)

    reference_feature = reference_feature / np.linalg.norm(reference_feature)
    patch_norms = np.linalg.norm(patch_features, axis=-1, keepdims=True)

    return (patch_features / (patch_norms + 1e-8)) @ reference_feature


def features_to_pca_rgb(features, n_components=3):
    """Project (H, W, C) features to 3 PCA components scaled to [0, 1] for display."""
    height, width, channels = features.shape
    reduced = PCA(n_components=n_components, random_state=42).fit_transform(
        features.reshape(-1, channels)
    )

    col_min = reduced.min(axis=0)
    col_max = reduced.max(axis=0)
    reduced = (reduced - col_min) / np.maximum(col_max - col_min, 1e-8)

    return reduced.reshape(height, width, n_components)


# ---------------------------------------------------------------------------
# Boxes and single-seal tracking
# ---------------------------------------------------------------------------

def get_bbox_from_topk(similarity_map, top_percent=5):
    """Box around all patches in the top `top_percent` % of similarity."""
    cutoff = np.percentile(similarity_map, 100 - top_percent)
    binary_mask = similarity_map >= cutoff

    ys, xs = np.where(binary_mask)
    if len(xs) == 0:
        return None, binary_mask

    return (xs.min(), ys.min(), xs.max(), ys.max()), binary_mask


def get_bbox_from_topk_component(similarity_map, top_percent=3):
    """Like get_bbox_from_topk, but keep only the connected blob holding the peak.

    Patches outside the motion search window are set to -1, so they are ignored
    when picking the percentile cutoff.
    """
    valid_mask = similarity_map > -0.5
    valid_values = similarity_map[valid_mask]

    if len(valid_values) == 0:
        return None, np.zeros_like(similarity_map, dtype=bool)

    cutoff = np.percentile(valid_values, 100 - top_percent)
    binary_mask = (similarity_map >= cutoff) & valid_mask

    num_labels, labels = cv2.connectedComponents(binary_mask.astype(np.uint8))
    if num_labels <= 1:
        return None, binary_mask

    peak_y, peak_x = np.unravel_index(np.argmax(similarity_map), similarity_map.shape)
    target_label = labels[peak_y, peak_x]
    if target_label == 0:
        return None, binary_mask

    component_mask = labels == target_label
    ys, xs = np.where(component_mask)

    return (xs.min(), ys.min(), xs.max(), ys.max()), component_mask


def get_similarity_confidence(similarity_map, top_k=20):
    """Return (max similarity, mean of the top_k similarities)."""
    top_values = np.sort(similarity_map.flatten())[-top_k:]
    return similarity_map.max(), top_values.mean()


def get_bbox_center(bbox):
    x_min, y_min, x_max, y_max = bbox
    return (x_min + x_max) / 2, (y_min + y_max) / 2


def apply_motion_constraint(similarity_map, previous_bbox, search_radius=6):
    """Keep similarity only inside a square window around the last box (rest set to -1)."""
    if previous_bbox is None:
        return similarity_map

    grid_size = similarity_map.shape[0]
    center_x, center_y = get_bbox_center(previous_bbox)

    x_min = max(0, int(center_x - search_radius))
    x_max = min(grid_size, int(center_x + search_radius + 1))
    y_min = max(0, int(center_y - search_radius))
    y_max = min(grid_size, int(center_y + search_radius + 1))

    constrained_map = np.full_like(similarity_map, -1.0)
    constrained_map[y_min:y_max, x_min:x_max] = similarity_map[y_min:y_max, x_min:x_max]

    return constrained_map


def patch_bbox_to_image_bbox(bbox, grid_size, image_size=518):
    """Convert a patch-grid box to pixel coordinates in an image_size x image_size image."""
    x_min, y_min, x_max, y_max = bbox
    patch_size = image_size / grid_size

    return (
        int(x_min * patch_size),
        int(y_min * patch_size),
        int((x_max + 1) * patch_size),
        int((y_max + 1) * patch_size),
    )


def track_single_seal(
    frame_paths,
    model,
    transform,
    device,
    reference_feature,
    top_percent=3,
    confidence_threshold=0.65,
    search_radius=9,
    bbox_fn=get_bbox_from_topk,
):
    """Motion-constrained tracking with a fixed reference feature.

    For each frame: compute similarity to the reference, keep only a window
    around the previous box, skip the frame if the top similarities are below
    `confidence_threshold`, otherwise box the most similar patches.
    """
    results = []
    previous_bbox = None

    for frame_path in frame_paths:
        image, patch_features, grid_size = extract_dino_patch_features(
            frame_path, model, transform, device
        )
        similarity_map = compute_similarity_map(patch_features, reference_feature)
        constrained_map = apply_motion_constraint(similarity_map, previous_bbox, search_radius)

        max_sim, mean_top_sim = get_similarity_confidence(constrained_map)

        if mean_top_sim < confidence_threshold:
            bbox = None
            binary_mask = np.zeros_like(constrained_map, dtype=bool)
        else:
            bbox, binary_mask = bbox_fn(constrained_map, top_percent=top_percent)

        if bbox is not None:
            previous_bbox = bbox

        results.append({
            "image_path": frame_path,
            "image": image,
            "similarity_map": similarity_map,
            "constrained_similarity_map": constrained_map,
            "bbox": bbox,
            "binary_mask": binary_mask,
            "grid_size": grid_size,
            "max_similarity": max_sim,
            "mean_top_similarity": mean_top_sim,
        })

    return results


def print_tracking_summary(results):
    for result in results:
        print(
            result["image_path"].name,
            "max:", round(float(result["max_similarity"]), 3),
            "mean_top:", round(float(result["mean_top_similarity"]), 3),
            "bbox:", None if result["bbox"] is None else tuple(int(v) for v in result["bbox"]),
        )


# ---------------------------------------------------------------------------
# Multi-seal detection and ID assignment
# ---------------------------------------------------------------------------

def get_multi_bboxes_from_similarity(similarity_map, top_percent=5, min_area=3):
    """One detection per connected blob in the top `top_percent` % of similarity."""
    cutoff = np.percentile(similarity_map, 100 - top_percent)
    binary_mask = similarity_map >= cutoff

    num_labels, labels = cv2.connectedComponents(binary_mask.astype(np.uint8))
    detections = []

    for label_id in range(1, num_labels):
        component_mask = labels == label_id
        area = component_mask.sum()
        if area < min_area:
            continue

        ys, xs = np.where(component_mask)
        bbox = (xs.min(), ys.min(), xs.max(), ys.max())

        detections.append({
            "bbox": bbox,
            "center": get_bbox_center(bbox),
            "score": similarity_map[component_mask].mean(),
            "area": area,
        })

    return detections, binary_mask


def split_large_detection_with_kmeans(det, similarity_map, max_area=20, n_clusters=2):
    """Split a blob bigger than max_area (likely two touching seals) with KMeans."""
    if det["area"] <= max_area:
        return [det]

    x_min, y_min, x_max, y_max = det["bbox"]
    region = similarity_map[y_min:y_max + 1, x_min:x_max + 1]

    cutoff = np.percentile(region, 70)
    ys, xs = np.where(region >= cutoff)
    if len(xs) < n_clusters:
        return [det]

    points = np.column_stack([xs + x_min, ys + y_min])
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(points)

    split_detections = []
    for cluster_id in range(n_clusters):
        cluster_points = points[labels == cluster_id]
        if len(cluster_points) == 0:
            continue

        new_bbox = (
            cluster_points[:, 0].min(),
            cluster_points[:, 1].min(),
            cluster_points[:, 0].max(),
            cluster_points[:, 1].max(),
        )
        split_detections.append({
            "bbox": new_bbox,
            "center": get_bbox_center(new_bbox),
            "score": det["score"],
            "area": len(cluster_points),
        })

    return split_detections


def extract_bbox_feature(patch_features, bbox):
    """Mean DINOv2 feature inside a patch-grid box."""
    x_min, y_min, x_max, y_max = bbox
    box_features = patch_features[y_min:y_max + 1, x_min:x_max + 1]
    return box_features.reshape(-1, box_features.shape[-1]).mean(axis=0)


def cosine_similarity(feature_a, feature_b):
    feature_a = feature_a / (np.linalg.norm(feature_a) + 1e-8)
    feature_b = feature_b / (np.linalg.norm(feature_b) + 1e-8)
    return float(np.dot(feature_a, feature_b))


def distance_between_centers(c1, c2):
    return float(np.hypot(c1[0] - c2[0], c1[1] - c2[1]))


def detect_seals(
    frame_paths,
    model,
    transform,
    device,
    reference_feature,
    top_percent=5,
    min_area=3,
    split_large=False,
    keep_features=False,
):
    """Run multi-seal detection on every frame. IDs are assigned separately."""
    frame_results = []

    for frame_path in frame_paths:
        _, patch_features, grid_size = extract_dino_patch_features(
            frame_path, model, transform, device
        )
        similarity_map = compute_similarity_map(patch_features, reference_feature)
        detections, _ = get_multi_bboxes_from_similarity(similarity_map, top_percent, min_area)

        if split_large:
            detections = [
                part
                for det in detections
                for part in split_large_detection_with_kmeans(det, similarity_map)
            ]

        if keep_features:
            for det in detections:
                det["feature"] = extract_bbox_feature(patch_features, det["bbox"])

        frame_results.append({
            "image_path": frame_path,
            "detections": detections,
            "grid_size": grid_size,
        })

    return frame_results


def assign_track_ids(frame_results, max_distance=10, appearance_weight=0.0):
    """Give each detection a track ID, matching greedily to the previous positions.

    appearance_weight = 0 uses centre distance only (nearest-centre). A value
    above 0 mixes in (1 - cosine similarity) of the box features, which needs
    detect_seals(..., keep_features=True).
    """
    next_track_id = 0
    active_tracks = {}
    tracked_results = []

    for result in frame_results:
        used_track_ids = set()
        frame_tracks = []

        for det in result["detections"]:
            best_track_id = None
            best_cost = float("inf")

            for track_id, track in active_tracks.items():
                if track_id in used_track_ids:
                    continue

                distance = distance_between_centers(det["center"], track["center"])
                if distance > max_distance:
                    continue

                cost = distance / max_distance
                if appearance_weight > 0:
                    appearance_cost = 1 - cosine_similarity(det["feature"], track["feature"])
                    cost = (1 - appearance_weight) * cost + appearance_weight * appearance_cost

                if cost < best_cost:
                    best_cost = cost
                    best_track_id = track_id

            if best_track_id is None:
                best_track_id = next_track_id
                next_track_id += 1

            det = dict(det, track_id=best_track_id)
            active_tracks[best_track_id] = {"center": det["center"], "feature": det.get("feature")}
            used_track_ids.add(best_track_id)
            frame_tracks.append(det)

        tracked_results.append({
            "image_path": result["image_path"],
            "tracks": frame_tracks,
            "grid_size": result["grid_size"],
        })

    return tracked_results


def id_stability(tracked_results, name):
    per_frame = [[d["track_id"] for d in r["tracks"]] for r in tracked_results]
    all_ids = {i for ids in per_frame for i in ids}

    seen = set(per_frame[0])
    new_after_first = 0
    for ids in per_frame[1:]:
        new_after_first += len(set(ids) - seen)
        seen |= set(ids)

    counts = [len(ids) for ids in per_frame]

    print(name)
    print(f"  total IDs created     : {len(all_ids)}")
    print(f"  IDs in frame 0        : {len(per_frame[0])}")
    print(f"  new IDs after frame 0 : {new_after_first}")
    print(f"  detections per frame  : mean {np.mean(counts):.2f}  min {min(counts)}  max {max(counts)}")
    print()


# ---------------------------------------------------------------------------
# Plotting and video output
# ---------------------------------------------------------------------------

def draw_box(ax, bbox, grid_size, image_size, color="red", label=None):
    x_min, y_min, x_max, y_max = patch_bbox_to_image_bbox(bbox, grid_size, image_size)
    ax.add_patch(patches.Rectangle(
        (x_min, y_min), x_max - x_min, y_max - y_min,
        linewidth=2, edgecolor=color, facecolor="none",
    ))
    if label is not None:
        ax.text(x_min, y_min - 5, label, color=color, fontsize=10, weight="bold")


def plot_patch_grid(image_or_features, grid_size, title="Patch grid", step=5):
    """Show a PCA image (or any grid-sized array) with tick marks to read off patch coordinates."""
    plt.figure(figsize=(8, 8))
    plt.imshow(image_or_features)
    plt.xticks(range(0, grid_size, step))
    plt.yticks(range(0, grid_size, step))
    plt.grid(color="white", linewidth=0.5)
    plt.title(title)
    plt.show()


def show_tracking_results(results, image_size=518, every=10, map_key="constrained_similarity_map"):
    shown = results[::every]
    fig, axes = plt.subplots(len(shown), 2, figsize=(8, 3.5 * len(shown)), squeeze=False)

    for i, result in enumerate(shown):
        axes[i, 0].imshow(result["image"].resize((image_size, image_size)))
        axes[i, 0].set_title(result["image_path"].name)
        axes[i, 0].axis("off")

        if result["bbox"] is not None:
            draw_box(axes[i, 0], result["bbox"], result["grid_size"], image_size)

        axes[i, 1].imshow(result[map_key], cmap="hot")
        axes[i, 1].set_title("Motion-constrained similarity" if "constrained" in map_key else "Similarity")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.show()


def show_multi_tracking(tracked_results, image_size=518, every=10):
    shown = tracked_results[::every]
    fig, axes = plt.subplots(len(shown), 1, figsize=(6, 6 * len(shown)), squeeze=False)

    for i, result in enumerate(shown):
        ax = axes[i, 0]
        ax.imshow(Image.open(result["image_path"]).convert("RGB").resize((image_size, image_size)))
        ax.set_title(result["image_path"].name)
        ax.axis("off")

        for det in result["tracks"]:
            draw_box(ax, det["bbox"], result["grid_size"], image_size, label=f"ID {det['track_id']}")

    plt.tight_layout()
    plt.show()


def write_tracking_video(results, output_path, image_size=518, fps=10):
    """Write single-seal tracking results to an mp4 with the box drawn in red."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (image_size, image_size)
    )

    for result in results:
        frame = np.array(result["image"].resize((image_size, image_size)))

        if result["bbox"] is not None:
            x_min, y_min, x_max, y_max = patch_bbox_to_image_bbox(
                result["bbox"], result["grid_size"], image_size
            )
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    writer.release()
    print("Saved", output_path.relative_to(PROJECT_DIR))


def write_multi_tracking_video(tracked_results, output_path, image_size=518, fps=10):
    """Write multi-seal tracking results to an mp4 with an ID label on each box."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (image_size, image_size)
    )

    for frame_idx, result in enumerate(tracked_results):
        frame = np.array(
            Image.open(result["image_path"]).convert("RGB").resize((image_size, image_size))
        )

        for det in result["tracks"]:
            x_min, y_min, x_max, y_max = patch_bbox_to_image_bbox(
                det["bbox"], result["grid_size"], image_size
            )
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
            cv2.putText(
                frame, f"ID {det['track_id']}", (x_min, max(25, y_min - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2,
            )

        cv2.putText(
            frame, f"Frame {frame_idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    writer.release()
    print("Saved", output_path.relative_to(PROJECT_DIR))
