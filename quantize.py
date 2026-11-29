import argparse
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from infer_cpu import prepare_frame


class VideoCalibrationReader(CalibrationDataReader):
    def __init__(self, video_path, input_name, width, height, count=40):
        video = cv2.VideoCapture(str(video_path))
        if not video.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < count:
            raise RuntimeError(f"Video has only {total} frames, need {count}")
        self.samples = []
        try:
            for index in np.linspace(0, total - 1, count, dtype=int):
                video.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = video.read()
                if not ok:
                    raise RuntimeError(f"Cannot read calibration frame {index}")
                self.samples.append({input_name: prepare_frame(frame, width, height)})
        finally:
            video.release()
        self.iterator = iter(self.samples)

    def get_next(self):
        return next(self.iterator, None)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Calibrate an INT8 ONNX model using video frames")
    parser.add_argument("--model", type=Path, default=root / "yolo11n.onnx")
    parser.add_argument("--video", type=Path, default=root / "traffic.mp4")
    parser.add_argument("--output", type=Path, default=root / "yolo11n_int8.onnx")
    args = parser.parse_args()
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    _, _, height, width = model_input.shape
    reader = VideoCalibrationReader(args.video, model_input.name, width, height)
    quantize_static(str(args.model), str(args.output), reader, quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    print(f"Saved {args.output} ({args.output.stat().st_size / 1_000_000:.2f} MB), 40 calibration frames")
