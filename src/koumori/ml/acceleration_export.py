"""Export a hardware-specific encoder from a verified, frozen Koumori package."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model
from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel

from .export import file_hash
from .initialization import _json_object, _read_regular_file


def _check_encoder_contract(model: onnx.ModelProto, manifest: dict) -> None:
    def tensor(value: onnx.ValueInfoProto) -> tuple[str, int, tuple[int, ...]]:
        shape = value.type.tensor_type.shape
        return (value.name, value.type.tensor_type.elem_type, tuple(dim.dim_value for dim in shape.dim))

    inputs = [tensor(value) for value in model.graph.input]
    outputs = [tensor(value) for value in model.graph.output]
    expected_input = (manifest["encoderInputName"], onnx.TensorProto.FLOAT, (1, 80, 3000))
    expected_output = (manifest["encoderOutputName"], onnx.TensorProto.FLOAT, (1, 1500, 768))
    if inputs != [expected_input] or outputs != [expected_output]:
        raise ValueError("Encoder variants must preserve the Float32 Koumori input and output contract.")


class TrainingCalibrationReader(CalibrationDataReader):
    """Read immutable log-mel fixtures from an explicitly identified training-only index."""

    def __init__(self, index: Path, input_name: str):
        definition = _json_object(_read_regular_file(index), "calibration index")
        if definition.get("split") != "train" or not definition.get("samples"):
            raise ValueError("QNN calibration requires a non-empty training-only sample index.")
        self.input_name = input_name
        self.paths: list[Path] = []
        for item in definition["samples"]:
            root = index.parent.resolve()
            source = (root / item["file"]).resolve()
            if not source.is_relative_to(root) or source.suffix != ".npy" or not source.is_file():
                raise ValueError("Calibration samples must be NPY files within the index directory.")
            if file_hash(source) != item["sha256"].lower():
                raise ValueError(f"Calibration sample checksum mismatch: {source.name}")
            self.paths.append(source)
        self.rewind()

    def get_next(self) -> dict[str, np.ndarray] | None:
        source = next(self.remaining, None)
        if source is None:
            return None
        samples = np.load(source, allow_pickle=False)
        if samples.shape != (1, 80, 3000) or samples.dtype != np.float32 or not np.isfinite(samples).all():
            raise ValueError(f"Invalid encoder log-mel sample: {source.name}")
        return {self.input_name: samples}

    def rewind(self) -> None:
        self.remaining = iter(self.paths)


def export_encoder_variant(
    package: Path,
    output: Path,
    *,
    backend: str,
    precision: str = "fp16",
    preserve_ops: tuple[str, ...] = (),
    calibration_index: Path | None = None,
) -> dict:
    if package.is_symlink() or output.is_symlink():
        raise ValueError("Encoder package directories must not be symbolic links.")
    package, output = package.resolve(), output.resolve()
    if (output.exists() or output.is_relative_to(package) or package.is_relative_to(output)):
        raise ValueError("Encoder export requires a new output separate from its original package.")
    if backend not in {"coreml", "qnn"}:
        raise ValueError(f"Unsupported encoder variant backend: {backend}")
    if precision not in {"fp16", "int8", "mixed-int8-int16"}:
        raise ValueError(f"Unsupported encoder variant precision: {precision}")
    if precision != "fp16" and (backend != "qnn" or calibration_index is None):
        raise ValueError("Quantized variants require QNN and a training calibration index.")
    if precision != "fp16" and preserve_ops:
        raise ValueError("Use the QNN quantizer's mixed-precision configuration for quantized graphs.")

    base_manifest_path = package / "manifest.json"
    base_manifest_bytes = _read_regular_file(base_manifest_path)
    base = _json_object(base_manifest_bytes, "base manifest")
    encoder_file = base["encoderFile"]
    if Path(encoder_file).name != encoder_file:
        raise ValueError("Invalid encoder file name in the base manifest.")
    original = package / encoder_file
    if original.is_symlink() or not original.is_file() or file_hash(original) != base["encoderSha256"].lower():
        raise ValueError("Original encoder checksum mismatch.")
    model = onnx.load(original)
    _check_encoder_contract(model, base)
    ops = {node.op_type for node in model.graph.node}
    if any(op not in ops for op in preserve_ops):
        raise ValueError("Requested mixed-precision operator is absent from the encoder.")

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(f".{output.name}.encoder-{uuid4().hex}")
    stage.mkdir()
    try:
        destination = stage / "encoder.onnx"
        calibration_hash = None
        if precision == "fp16":
            blocked = sorted(set(DEFAULT_OP_BLOCK_LIST).union(preserve_ops))
            result = convert_float_to_float16(model, keep_io_types=True, op_block_list=blocked)
            OnnxModel(result).topological_sort(is_deterministic=True)
            onnx.save(result, destination)
            actual_precision = "mixed-fp16" if preserve_ops else "fp16"
        else:
            reader = TrainingCalibrationReader(calibration_index, base["encoderInputName"])
            calibration_hash = file_hash(calibration_index)
            preprocessed = stage / "preprocessed.onnx"
            qnn_preprocess_model(original, preprocessed, fuse_layernorm=True)
            prepared = preprocessed if preprocessed.exists() else original
            activation = QuantType.QUInt16 if precision == "mixed-int8-int16" else QuantType.QUInt8
            config = get_qnn_qdq_config(prepared, reader, activation_type=activation,
                                        weight_type=QuantType.QUInt8, calibration_providers=["CPUExecutionProvider"])
            quantize(prepared, destination, config)
            if preprocessed.exists():
                preprocessed.unlink()
            actual_precision = precision

        onnx.checker.check_model(str(destination))
        _check_encoder_contract(onnx.load(destination), base)
        if (_read_regular_file(base_manifest_path) != base_manifest_bytes
                or file_hash(original) != base["encoderSha256"].lower()):
            raise ValueError("Base package changed during the encoder export.")
        digest = file_hash(destination)
        variant = {
            "schemaVersion": 1,
            "baseModelId": base["modelId"],
            "baseEncoderSha256": base["encoderSha256"],
            "encoderFile": destination.name,
            "encoderSha256": digest,
            "backend": backend,
            "precision": actual_precision,
            "artifactId": f"{base['modelId']}-{backend}-{actual_precision}-{digest[:12]}",
            "preservedOperatorTypes": list(preserve_ops),
            "toolchain": {"onnx": onnx.__version__, "onnxruntime": ort.__version__},
            "validationStatus": "candidate",
        }
        if calibration_hash is not None:
            variant["calibrationSha256"] = calibration_hash
        (stage / "variant.json").write_text(json.dumps(variant, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise ValueError("Encoder output appeared during export.")
        stage.rename(output)
        return variant
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("coreml", "qnn"), required=True)
    parser.add_argument("--precision", choices=("fp16", "int8", "mixed-int8-int16"), default="fp16")
    parser.add_argument("--preserve-op", action="append", default=[])
    parser.add_argument("--calibration-index", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_encoder_variant(args.package, args.output, backend=args.backend,
                                            precision=args.precision, preserve_ops=tuple(args.preserve_op),
                                            calibration_index=args.calibration_index), indent=2))


if __name__ == "__main__":
    main()
