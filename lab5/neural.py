"""Prompted segmentation with the published MobileSAM ONNX pair.

Weights default to models/mobile_sam (encoder input is dynamic HWC RGB).
Masker(weights=None) loads that pair. Pass a directory with the same two
ONNX files, or a pair of paths (encoder, decoder), to override it.
"""
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent
_DEFAULT_DIR = _ROOT / "models" / "mobile_sam"
_ENCODER_NAME = "mobile_sam.encoder.onnx"
_DECODER_NAME = "sam_vit_h_4b8939.decoder.onnx"
_TARGET = 1024


def _resize_hw(image, height, width):
    """Bilinear resize matching PIL's triangle filter closely enough for SAM."""
    source_h, source_w = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1
    values = image.reshape(source_h, source_w, channels).astype(np.float32, copy=False)
    if (source_h, source_w) == (height, width):
        result = values
    else:
        y = (np.arange(height) + 0.5) * source_h / height - 0.5
        x = (np.arange(width) + 0.5) * source_w / width - 0.5
        y0 = np.clip(np.floor(y).astype(np.int32), 0, source_h - 1)
        x0 = np.clip(np.floor(x).astype(np.int32), 0, source_w - 1)
        y1 = np.clip(y0 + 1, 0, source_h - 1)
        x1 = np.clip(x0 + 1, 0, source_w - 1)
        wy = (y - y0).astype(np.float32)[:, None, None]
        wx = (x - x0).astype(np.float32)[None, :, None]
        top = values[y0][:, x0] * (1 - wx) + values[y0][:, x1] * wx
        bottom = values[y1][:, x0] * (1 - wx) + values[y1][:, x1] * wx
        result = top * (1 - wy) + bottom * wy
    if image.ndim == 2:
        return result[..., 0]
    return result


def _longest_side(height, width, target=_TARGET):
    scale = target / max(height, width)
    return int(height * scale + 0.5), int(width * scale + 0.5)


class Masker:
    def __init__(self, weights=None):
        encoder, decoder = self._resolve(weights)
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self._encoder = ort.InferenceSession(
            str(encoder), options, providers=["CPUExecutionProvider"])
        self._decoder = ort.InferenceSession(
            str(decoder), options, providers=["CPUExecutionProvider"])
        self._encoder_input = self._encoder.get_inputs()[0].name
        self._cache_key = None
        self._embedding = None

    @staticmethod
    def _resolve(weights):
        if weights is None:
            directory = _DEFAULT_DIR
            pair = (directory / _ENCODER_NAME, directory / _DECODER_NAME)
        elif isinstance(weights, (str, Path)):
            directory = Path(weights)
            if directory.is_file():
                raise ValueError("weights must be a directory or an (encoder, decoder) pair")
            pair = (directory / _ENCODER_NAME, directory / _DECODER_NAME)
        else:
            try:
                encoder, decoder = weights
            except (TypeError, ValueError) as error:
                raise ValueError("weights must be None, a directory, or two paths") from error
            pair = (Path(encoder), Path(decoder))
        if not pair[0].is_file() or not pair[1].is_file():
            raise FileNotFoundError(
                f"MobileSAM ONNX weights not found: {pair[0]} and {pair[1]}")
        return pair

    def _encode(self, rgb):
        key = rgb.tobytes()
        if key == self._cache_key:
            return self._embedding
        height, width = rgb.shape[:2]
        resized_h, resized_w = _longest_side(height, width)
        resized = _resize_hw(rgb, resized_h, resized_w)
        embedding = self._encoder.run(
            None, {self._encoder_input: np.ascontiguousarray(resized)})[0]
        self._cache_key = key
        self._embedding = embedding, (resized_h, resized_w)
        return self._embedding

    def segment(self, rgb, point, box=None):
        image = self._check_image(rgb)
        height, width = image.shape[:2]
        x, y = self._check_point(point, width, height)
        coords = [[float(x), float(y)]]
        labels = [1.0]
        if box is not None:
            x0, y0, x1, y1 = self._check_box(box, width, height)
            coords = [[float(x0), float(y0)], [float(x1), float(y1)], coords[0]]
            labels = [2.0, 3.0, 1.0]
        embedding, resized = self._encode(image)
        resized_h, resized_w = resized
        scaled = np.array(coords, np.float32)
        scaled[:, 0] *= resized_w / width
        scaled[:, 1] *= resized_h / height
        scaled = np.concatenate([scaled, np.zeros((1, 2), np.float32)], axis=0)[None]
        point_labels = np.concatenate(
            [np.array(labels, np.float32), np.array([-1], np.float32)])[None]
        outputs = self._decoder.run(None, {
            "image_embeddings": embedding,
            "point_coords": scaled.astype(np.float32),
            "point_labels": point_labels,
            "mask_input": np.zeros((1, 1, 256, 256), np.float32),
            "has_mask_input": np.zeros(1, np.float32),
            "orig_im_size": np.array([height, width], np.float32),
        })
        names = [item.name for item in self._decoder.get_outputs()]
        logits = outputs[names.index("low_res_masks")]
        upscaled = _resize_hw(logits[0, 0], _TARGET, _TARGET)
        cropped = upscaled[:resized_h, :resized_w]
        full = _resize_hw(cropped, height, width)
        return full > 0.0

    @staticmethod
    def _check_image(rgb):
        array = np.asarray(rgb)
        if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
            raise ValueError("rgb must be a uint8 array of shape (H, W, 3)")
        if array.shape[0] < 1 or array.shape[1] < 1:
            raise ValueError("rgb must be non-empty")
        return array

    @staticmethod
    def _check_point(point, width, height):
        try:
            x, y = point
        except (TypeError, ValueError) as error:
            raise ValueError("point must be (x, y)") from error
        if not (0 <= int(x) < width and 0 <= int(y) < height):
            raise ValueError("point is outside the image")
        return int(x), int(y)

    @staticmethod
    def _check_box(box, width, height):
        try:
            x0, y0, x1, y1 = box
        except (TypeError, ValueError) as error:
            raise ValueError("box must be (x0, y0, x1, y1)") from error
        x0, y0, x1, y1 = (int(x0), int(y0), int(x1), int(y1))
        if not (0 <= x0 < x1 < width and 0 <= y0 < y1 < height):
            raise ValueError("box must be a positive area inside the image")
        return x0, y0, x1, y1
