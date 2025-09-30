from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping

from PIL import Image

from hiragana2face.demo import run_demo

DownloadFunc = Callable[[str, Path], Mapping[str, Path]]


def test_run_demo_creates_results(tmp_path: Path) -> None:
    characters = "ああい"

    def fake_download(text: str, output_dir: Path) -> Mapping[str, Path]:
        assert text == characters
        output_dir.mkdir(parents=True, exist_ok=True)
        image_paths: dict[str, Path] = {}
        unique_chars: list[str] = []
        colors = [(255, 0, 0, 255), (0, 0, 255, 255)]
        sizes = [(40, 30), (30, 50)]
        for glyph in text:
            if glyph in unique_chars:
                continue
            unique_chars.append(glyph)

        for glyph, size, color in zip(unique_chars, sizes, colors, strict=True):
            image_path = output_dir / f"{glyph}.png"
            Image.new("RGBA", size, color).save(image_path)
            image_paths[glyph] = image_path
        return image_paths

    results_dir = tmp_path / "results"

    combined_path, params_path = run_demo(
        characters,
        results_dir=results_dir,
        download_func=fake_download,
    )

    assert combined_path == results_dir / "combined.png"
    assert params_path == results_dir / "transforms.json"

    assert combined_path.exists()
    assert params_path.exists()

    with Image.open(combined_path) as combined:
        assert combined.size == (256, 256)
        assert combined.getpixel((128, 128)) == (0, 0, 255, 255)

    with params_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    assert len(data) == len(characters)
