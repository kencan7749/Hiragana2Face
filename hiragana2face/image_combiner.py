from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable, Mapping, MutableMapping, Sequence, Tuple

from PIL import Image
from PIL.Image import Resampling, Transform

AffineParams = Sequence[float]
AffineTuple = Tuple[float, float, float, float, float, float]


def combine_images_with_affine(
    *,
    input_dir: Path | str,
    output_image_path: Path | str,
    transform_data_path: Path | str,
    affine_params: Mapping[str, AffineParams] | None = None,
    seed: int | None = None,
    image_extensions: Iterable[str] = (".png", ".jpg", ".jpeg", ".bmp"),
) -> None:
    """Apply affine transforms to images and superimpose the results.

    The function saves the superimposed image and stores the 6-parameter affine
    coefficients used for every source image in JSON format.
    """

    source_dir = Path(input_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {source_dir}")

    image_paths = _gather_image_paths(source_dir, image_extensions)
    if not image_paths:
        raise ValueError(f"No images found in {source_dir}")

    rng = random.Random(seed)
    transforms: MutableMapping[str, AffineTuple] = {}

    for path in image_paths:
        key = path.name
        if affine_params and key in affine_params:
            params = _to_affine_tuple(affine_params[key])
        else:
            params = _generate_affine_params(rng)

        transforms[key] = params

    with Image.open(image_paths[0]) as reference:
        reference_rgba = reference.convert("RGBA")
        tile_width, tile_height = reference_rgba.size

    combined = Image.new("RGBA", (tile_width, tile_height), (0, 0, 0, 0))

    for path in image_paths:
        with Image.open(path) as image:
            image_rgba = image.convert("RGBA")
            if image_rgba.size != (tile_width, tile_height):
                raise ValueError(
                    "All images must share the same dimensions;"
                    f" {path.name} differs from the first image"
                )
            transformed = image_rgba.transform(
                image_rgba.size,
                Transform.AFFINE,
                transforms[path.name],
                resample=Resampling.BICUBIC,
            )

        combined = Image.alpha_composite(combined, transformed)

    output_image = Path(output_image_path)
    output_image.parent.mkdir(parents=True, exist_ok=True)
    combined.save(output_image)

    transform_file = Path(transform_data_path)
    transform_file.parent.mkdir(parents=True, exist_ok=True)
    transform_json = {key: list(params) for key, params in transforms.items()}
    with transform_file.open("w", encoding="utf-8") as handle:
        json.dump(transform_json, handle, indent=2)


def _gather_image_paths(source_dir: Path, extensions: Iterable[str]) -> list[Path]:
    normalized_exts = {ext.lower() for ext in extensions}
    return sorted(
        path
        for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in normalized_exts
    )


def _generate_affine_params(rng: random.Random) -> AffineTuple:
    scale_x = rng.uniform(0.85, 1.15)
    shear_x = rng.uniform(-0.2, 0.2)
    translate_x = rng.uniform(-10.0, 10.0)
    shear_y = rng.uniform(-0.2, 0.2)
    scale_y = rng.uniform(0.85, 1.15)
    translate_y = rng.uniform(-10.0, 10.0)
    return (scale_x, shear_x, translate_x, shear_y, scale_y, translate_y)


def _to_affine_tuple(params: Sequence[float]) -> AffineTuple:
    _validate_affine_params("provided parameters", params)
    return (
        float(params[0]),
        float(params[1]),
        float(params[2]),
        float(params[3]),
        float(params[4]),
        float(params[5]),
    )


def _validate_affine_params(label: str, params: Sequence[float]) -> None:
    if len(params) != 6:
        raise ValueError(f"Affine params for {label} must contain exactly 6 values")
