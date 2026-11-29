import argparse
from collections import deque
import os
import uuid
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
import psutil


def prepare_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    source_height, source_width = frame.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    resized = cv2.resize(frame, (resized_width, resized_height))
    left = (width - resized_width) // 2
    top = (height - resized_height) // 2
    padded = cv2.copyMakeBorder(
        resized,
        top,
        height - resized_height - top,
        left,
        width - resized_width - left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0
    return tensor


def detections(output: np.ndarray, candidate_threshold: float = 0.25):
    predictions = output[0].T
    scores = predictions[:, 4:].max(axis=1)
    indices = np.flatnonzero(scores >= candidate_threshold)
    if not len(indices):
        return []
    boxes = predictions[indices, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    classes = predictions[indices, 4:].argmax(axis=1)
    selected = []
    for class_id in np.unique(classes):
        members = np.flatnonzero(classes == class_id)
        kept = cv2.dnn.NMSBoxes(boxes[members].tolist(), scores[indices[members]].tolist(),
                                candidate_threshold, 0.45)
        selected.extend(float(scores[indices[members[i]]]) for i in np.asarray(kept).flatten())
    return selected


def main() -> None:
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Mede latencia e registra alertas na CPU.")
    parser.add_argument("--model", type=Path, default=project / "yolo11n.onnx")
    parser.add_argument("--video", type=Path, default=project / "traffic.mp4")
    parser.add_argument("--alerts", type=Path, default=project / "alerts")
    parser.add_argument("--no-alerts", action="store_true")
    args = parser.parse_args()
    process = psutil.Process(os.getpid())
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    _, _, height, width = model_input.shape
    if not isinstance(height, int) or not isinstance(width, int):
        parser.error("Use um modelo ONNX com dimensoes fixas.")
    video = cv2.VideoCapture(str(args.video))
    if not video.isOpened():
        parser.error(f"Nao foi possivel abrir o video {args.video}")
    fps = video.get(cv2.CAP_PROP_FPS)
    video_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0:
        parser.error("O video precisa informar FPS valido.")
    clip_frames = round(3 * fps)
    previous_frames = deque(maxlen=max(1, round(fps)))
    timings = []
    peak_rss = process.memory_info().rss
    previous_count = None
    object_counts = []
    writer = None
    written = 0
    clip_path = None
    alert_count = 0
    print(f"Provider {session.get_providers()[0]} | Video {video_width}x{video_height} @ {fps:.2f} FPS")
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            start = perf_counter()
            tensor = prepare_frame(frame, width, height)
            output = session.run(None, {model_input.name: tensor})[0]
            elapsed_ms = (perf_counter() - start) * 1000
            timings.append(elapsed_ms)
            peak_rss = max(peak_rss, process.memory_info().rss)
            print(f"Frame {len(timings):04d} | {elapsed_ms:.2f} ms", flush=True)
            scores = detections(output)
            count = sum(score >= 0.50 for score in scores)
            object_counts.append(count)
            low_confidence = any(score < 0.50 for score in scores)
            abrupt_change = previous_count is not None and abs(count - previous_count) >= 2 and abs(count - previous_count) >= 0.5 * max(count, previous_count)
            previous_count = count
            if not args.no_alerts and writer is None and (low_confidence or abrupt_change):
                args.alerts.mkdir(parents=True, exist_ok=True)
                clip_path = args.alerts / f"alert_{len(timings):06d}_{uuid.uuid4().hex[:8]}.mp4"
                writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (video_width, video_height))
                if not writer.isOpened():
                    raise RuntimeError(f"Nao foi possivel criar {clip_path}")
                for old_frame in previous_frames:
                    writer.write(old_frame)
                written = len(previous_frames)
            if writer is not None:
                writer.write(frame)
                written += 1
                if written >= clip_frames:
                    writer.release()
                    writer = None
                    clip_path = None
                    alert_count += 1
            if not args.no_alerts:
                previous_frames.append(frame)
    finally:
        video.release()
        if writer is not None:
            writer.release()
            if clip_path is not None:
                clip_path.unlink(missing_ok=True)
    if not timings:
        parser.error("O video nao retornou quadros.")
    mean = np.mean(timings)
    p95, p99 = np.percentile(timings, [95, 99])
    print(f"{len(timings)} frames | media {mean:.2f} ms | p95 {p95:.2f} ms | p99 {p99:.2f} ms | FPS {1000 / mean:.2f} | pico RSS amostrado {peak_rss / 1024**2:.2f} MiB | alertas {alert_count} | objetos por frame {np.mean(object_counts):.2f}")


if __name__ == "__main__":
    main()
