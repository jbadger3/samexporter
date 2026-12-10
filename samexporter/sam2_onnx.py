import logging
import time
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np
import onnxruntime
from numpy import ndarray

logger = logging.getLogger(__name__)

EXECUTION_PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "cuda": "CUDAExecutionProvider",
}
# None marks a free-form value.
COREML_OPTION_VALUES = {
    "ModelFormat": ("MLProgram", "NeuralNetwork"),
    "MLComputeUnits": ("ALL", "CPUOnly", "CPUAndGPU", "CPUAndNeuralEngine"),
    "RequireStaticInputShapes": ("0", "1"),
    "EnableOnSubgraphs": ("0", "1"),
    "SpecializationStrategy": ("Default", "FastPrediction"),
    "AllowLowPrecisionAccumulationOnGPU": ("0", "1"),
    "ProfileComputePlan": ("0", "1"),
    "ModelCacheDirectory": None,
}
# Measured fastest exact configuration for the encoder (SAM2_COREML_OPTIMIZATION.md).
DEFAULT_COREML_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}


def default_placement(
    encoder_device: str | None,
    decoder_device: str | None,
    encoder_coreml_options: Mapping[str, str] | None = None,
    decoder_coreml_options: Mapping[str, str] | None = None,
) -> dict[str, tuple[str | None, dict[str, str] | None]]:
    """Fill in default SAM2 component placement.

    When CoreML is available, an unspecified encoder runs on CoreML and an
    unspecified decoder on CPU: the decoder's dynamic point count cannot be
    compiled by MLProgram. Components on CoreML get ``DEFAULT_COREML_OPTIONS``
    for any option not given explicitly. Without CoreML, unspecified devices
    keep requesting every available provider.
    """
    coreml = EXECUTION_PROVIDERS["coreml"] in onnxruntime.get_available_providers()
    placement = {}
    for component, device, options, fallback in (
        ("encoder", encoder_device, encoder_coreml_options, "coreml"),
        ("decoder", decoder_device, decoder_coreml_options, "cpu"),
    ):
        if device is None and coreml and not options:
            device = fallback
        if device == "coreml":
            options = {**DEFAULT_COREML_OPTIONS, **(options or {})}
        placement[component] = (device, options)
    return placement


def resolve_providers(
    device: str | None = None, coreml_options: Mapping[str, str] | None = None
) -> list:
    """Return ONNX Runtime providers for a device.

    ``device=None`` keeps the historical behaviour of requesting every available
    provider. An explicit device must be available; accelerators keep CPU as a
    per-node fallback for operators they do not support.
    """
    available = onnxruntime.get_available_providers()
    if coreml_options and device != "coreml":
        raise ValueError("CoreML options require device='coreml'")
    if device is None:
        return available
    if device not in EXECUTION_PROVIDERS:
        raise ValueError(
            f"Unknown device {device!r}; expected one of {sorted(EXECUTION_PROVIDERS)}"
        )
    required = EXECUTION_PROVIDERS[device]
    if required not in available:
        raise RuntimeError(
            f"Device {device!r} requires {required}; available providers: {available}"
        )
    if device == "cpu":
        return [required]
    provider = required
    if coreml_options:
        options = dict(coreml_options)
        for key, value in options.items():
            if key not in COREML_OPTION_VALUES:
                raise ValueError(f"Unsupported CoreML option {key!r}")
            allowed = COREML_OPTION_VALUES[key]
            if allowed is None:
                if not isinstance(value, str) or not value:
                    raise ValueError(f"CoreML {key} must be a non-empty string")
            elif value not in allowed:
                raise ValueError(
                    f"Invalid CoreML {key} {value!r}; expected one of {allowed}"
                )
        provider = (required, options)
    return [provider, EXECUTION_PROVIDERS["cpu"]]


def create_session(
    path,
    device: str | None = None,
    coreml_options: Mapping[str, str] | None = None,
    session_options: onnxruntime.SessionOptions | None = None,
) -> onnxruntime.InferenceSession:
    """Create a session; with an explicit device, fail rather than letting ONNX
    Runtime silently retry the whole session on CPU."""
    providers = resolve_providers(device, coreml_options)
    kwargs = {}
    if session_options is not None:
        kwargs["sess_options"] = session_options
    if device is not None:
        kwargs["enable_fallback"] = 0
    session = onnxruntime.InferenceSession(path, providers=providers, **kwargs)
    active = session.get_providers()
    if device is not None and EXECUTION_PROVIDERS[device] not in active:
        raise RuntimeError(
            f"{path}: requested {EXECUTION_PROVIDERS[device]} is not active; "
            f"active providers: {active}"
        )
    logger.info(
        "%s: requested device=%s providers=%s; active providers=%s",
        path,
        device or "auto",
        providers,
        active,
    )
    return session


def prompt_to_points(prompt):
    points = []
    labels = []
    for mark in prompt:
        if mark["type"] == "point":
            points.append(mark["data"])
            labels.append(mark["label"])
        elif mark["type"] == "rectangle":
            points.append([mark["data"][0], mark["data"][1]])
            points.append([mark["data"][2], mark["data"][3]])
            labels.append(2)
            labels.append(3)
    return np.array(points), np.array(labels)


class SegmentAnything2ONNX:
    """Segmentation model using Segment Anything 2 (SAM2)"""

    def __init__(
        self,
        encoder_model_path,
        decoder_model_path,
        *,
        encoder_device: str | None = None,
        decoder_device: str | None = None,
        encoder_coreml_options: Mapping[str, str] | None = None,
        decoder_coreml_options: Mapping[str, str] | None = None,
        session_options: onnxruntime.SessionOptions | None = None,
    ) -> None:
        placement = default_placement(
            encoder_device,
            decoder_device,
            encoder_coreml_options,
            decoder_coreml_options,
        )
        self.encoder = SAM2ImageEncoder(
            encoder_model_path,
            device=placement["encoder"][0],
            coreml_options=placement["encoder"][1],
            session_options=session_options,
        )
        self.decoder = SAM2ImageDecoder(
            decoder_model_path,
            self.encoder.input_shape[2:],
            device=placement["decoder"][0],
            coreml_options=placement["decoder"][1],
            session_options=session_options,
        )

    def encode(self, cv_image: np.ndarray) -> list[np.ndarray]:
        original_size = cv_image.shape[:2]
        high_res_feats_0, high_res_feats_1, image_embed = self.encoder(cv_image)
        return {
            "high_res_feats_0": high_res_feats_0,
            "high_res_feats_1": high_res_feats_1,
            "image_embedding": image_embed,
            "original_size": original_size,
        }

    def predict_masks(self, embedding, prompt) -> list[np.ndarray]:
        points, labels = prompt_to_points(prompt)

        image_embedding = embedding["image_embedding"]
        high_res_feats_0 = embedding["high_res_feats_0"]
        high_res_feats_1 = embedding["high_res_feats_1"]
        original_size = embedding["original_size"]
        self.decoder.set_image_size(original_size)
        masks, _ = self.decoder(
            image_embedding,
            high_res_feats_0,
            high_res_feats_1,
            points,
            labels,
        )

        return masks

    def transform_masks(self, masks, original_size, transform_matrix):
        """Transform the masks back to the original image size."""
        output_masks = []
        for batch in range(masks.shape[0]):
            batch_masks = []
            for mask_id in range(masks.shape[1]):
                mask = masks[batch, mask_id]
                mask = cv2.warpAffine(
                    mask,
                    transform_matrix[:2],
                    (original_size[1], original_size[0]),
                    flags=cv2.INTER_LINEAR,
                )
                batch_masks.append(mask)
            output_masks.append(batch_masks)
        return np.array(output_masks)


class SAM2ImageEncoder:
    def __init__(
        self,
        path: str,
        *,
        device: str | None = None,
        coreml_options: Mapping[str, str] | None = None,
        session_options: onnxruntime.SessionOptions | None = None,
    ) -> None:
        self.session = create_session(path, device, coreml_options, session_options)

        # Get model info
        self.get_input_details()
        self.get_output_details()

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.encode_image(image)

    def encode_image(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        input_tensor = self.prepare_input(image)

        outputs = self.infer(input_tensor)

        return self.process_output(outputs)

    def prepare_input(self, image: np.ndarray) -> np.ndarray:
        self.img_height, self.img_width = image.shape[:2]

        input_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        input_img = cv2.resize(input_img, (self.input_width, self.input_height))

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        input_img = (input_img / 255.0 - mean) / std
        input_img = input_img.transpose(2, 0, 1)
        input_tensor = input_img[np.newaxis, :, :, :].astype(np.float32)

        return input_tensor

    def infer(self, input_tensor: np.ndarray) -> list[np.ndarray]:
        start = time.perf_counter()
        outputs = self.session.run(
            self.output_names, {self.input_names[0]: input_tensor}
        )

        print(f"infer time: {(time.perf_counter() - start) * 1000:.2f} ms")
        return outputs

    def process_output(
        self, outputs: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return outputs[0], outputs[1], outputs[2]

    def get_input_details(self) -> None:
        model_inputs = self.session.get_inputs()
        self.input_names = [model_inputs[i].name for i in range(len(model_inputs))]

        self.input_shape = model_inputs[0].shape
        self.input_height = self.input_shape[2]
        self.input_width = self.input_shape[3]

    def get_output_details(self) -> None:
        model_outputs = self.session.get_outputs()
        self.output_names = [model_outputs[i].name for i in range(len(model_outputs))]


class SAM2ImageDecoder:
    def __init__(
        self,
        path: str,
        encoder_input_size: tuple[int, int],
        orig_im_size: tuple[int, int] = None,
        mask_threshold: float = 0.0,
        *,
        device: str | None = None,
        coreml_options: Mapping[str, str] | None = None,
        session_options: onnxruntime.SessionOptions | None = None,
    ) -> None:
        self.session = create_session(path, device, coreml_options, session_options)

        self.orig_im_size = (
            orig_im_size if orig_im_size is not None else encoder_input_size
        )
        self.encoder_input_size = encoder_input_size
        self.mask_threshold = mask_threshold
        self.scale_factor = 4

        # Get model info
        self.get_input_details()
        self.get_output_details()

    def __call__(
        self,
        image_embed: np.ndarray,
        high_res_feats_0: np.ndarray,
        high_res_feats_1: np.ndarray,
        point_coords: list[np.ndarray] | np.ndarray,
        point_labels: list[np.ndarray] | np.ndarray,
    ) -> tuple[list[np.ndarray], ndarray]:

        return self.predict(
            image_embed,
            high_res_feats_0,
            high_res_feats_1,
            point_coords,
            point_labels,
        )

    def predict(
        self,
        image_embed: np.ndarray,
        high_res_feats_0: np.ndarray,
        high_res_feats_1: np.ndarray,
        point_coords: list[np.ndarray] | np.ndarray,
        point_labels: list[np.ndarray] | np.ndarray,
    ) -> tuple[list[np.ndarray], ndarray]:

        inputs = self.prepare_inputs(
            image_embed,
            high_res_feats_0,
            high_res_feats_1,
            point_coords,
            point_labels,
        )

        outputs = self.infer(inputs)

        return self.process_output(outputs)

    def prepare_inputs(
        self,
        image_embed: np.ndarray,
        high_res_feats_0: np.ndarray,
        high_res_feats_1: np.ndarray,
        point_coords: list[np.ndarray] | np.ndarray,
        point_labels: list[np.ndarray] | np.ndarray,
    ):

        input_point_coords, input_point_labels = self.prepare_points(
            point_coords, point_labels
        )

        num_labels = input_point_labels.shape[0]
        mask_input = np.zeros(
            (
                num_labels,
                1,
                self.encoder_input_size[0] // self.scale_factor,
                self.encoder_input_size[1] // self.scale_factor,
            ),
            dtype=np.float32,
        )
        has_mask_input = np.array([0], dtype=np.float32)

        return (
            image_embed,
            high_res_feats_0,
            high_res_feats_1,
            input_point_coords,
            input_point_labels,
            mask_input,
            has_mask_input,
        )

    def prepare_points(
        self,
        point_coords: list[np.ndarray] | np.ndarray,
        point_labels: list[np.ndarray] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:

        if isinstance(point_coords, np.ndarray):
            input_point_coords = point_coords[np.newaxis, ...]
            input_point_labels = point_labels[np.newaxis, ...]
        else:
            max_num_points = max([coords.shape[0] for coords in point_coords])
            # We need to make sure that all inputs have the same number of points
            # Add invalid points to pad the input (0, 0) with -1 value for labels
            input_point_coords = np.zeros(
                (len(point_coords), max_num_points, 2), dtype=np.float32
            )
            input_point_labels = (
                np.ones((len(point_coords), max_num_points), dtype=np.float32) * -1
            )

            for i, (coords, labels) in enumerate(zip(point_coords, point_labels)):
                input_point_coords[i, : coords.shape[0], :] = coords
                input_point_labels[i, : labels.shape[0]] = labels

        input_point_coords[..., 0] = (
            input_point_coords[..., 0]
            / self.orig_im_size[1]
            * self.encoder_input_size[1]
        )  # Normalize x
        input_point_coords[..., 1] = (
            input_point_coords[..., 1]
            / self.orig_im_size[0]
            * self.encoder_input_size[0]
        )  # Normalize y

        return input_point_coords.astype(np.float32), input_point_labels.astype(
            np.float32
        )

    def infer(self, inputs) -> list[np.ndarray]:
        start = time.perf_counter()

        outputs = self.session.run(
            self.output_names,
            {self.input_names[i]: inputs[i] for i in range(len(self.input_names))},
        )

        print(f"infer time: {(time.perf_counter() - start) * 1000:.2f} ms")
        return outputs

    def process_output(
        self, outputs: list[np.ndarray]
    ) -> tuple[list[ndarray | Any], ndarray[Any, Any]]:

        scores = outputs[1].squeeze()
        masks = outputs[0][0]

        # Select the best masks based on the scores
        best_mask = masks[np.argmax(scores)]
        best_mask = cv2.resize(best_mask, (self.orig_im_size[1], self.orig_im_size[0]))
        return (
            np.array([[best_mask]]),
            scores,
        )

    def set_image_size(self, orig_im_size: tuple[int, int]) -> None:
        self.orig_im_size = orig_im_size

    def get_input_details(self) -> None:
        model_inputs = self.session.get_inputs()
        self.input_names = [model_inputs[i].name for i in range(len(model_inputs))]

    def get_output_details(self) -> None:
        model_outputs = self.session.get_outputs()
        self.output_names = [model_outputs[i].name for i in range(len(model_outputs))]
