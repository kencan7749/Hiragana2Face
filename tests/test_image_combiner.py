import json
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from hiragana2face.image_combiner import combine_images_with_affine  # noqa: E402


@pytest.fixture()
def sample_images(tmp_path: Path) -> Path:
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()

    colors = [
        (255, 0, 0, 255),
        (0, 255, 0, 255),
        (0, 0, 255, 255),
        (255, 255, 0, 255),
    ]

    for index, color in enumerate(colors):
        image_path = input_dir / f"{index}.png"
        image = Image.new("RGBA", (32, 32), color=color)
        image.save(image_path)

    return input_dir


def test_combine_images_with_known_affine(sample_images: Path, tmp_path: Path) -> None:
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()

    output_image = output_dir / "combined.png"
    transform_file = output_dir / "transforms.json"

    affine_params: Dict[str, List[float]] = {
        "0.png": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "1.png": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "2.png": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "3.png": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    }

    combine_images_with_affine(
        input_dir=sample_images,
        output_image_path=output_image,
        transform_data_path=transform_file,
        affine_params=affine_params,
    )

    assert output_image.exists()
    assert transform_file.exists()

    with Image.open(output_image) as combined:
        assert combined.size == (32, 32)
        assert combined.getpixel((16, 16)) == (255, 255, 0, 255)

    with transform_file.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    assert set(data.keys()) == set(affine_params.keys())
    for key, params in data.items():
        assert params == pytest.approx(affine_params[key])
        assert len(params) == 6


def test_combine_requires_six_params(sample_images: Path, tmp_path: Path) -> None:
    output_image = tmp_path / "combined.png"
    transform_file = tmp_path / "transforms.json"

    bad_params = {"0.png": [1.0, 0.0]}

    with pytest.raises(ValueError):
        combine_images_with_affine(
            input_dir=sample_images,
            output_image_path=output_image,
            transform_data_path=transform_file,
            affine_params=bad_params,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([str(Path(__file__))]))
