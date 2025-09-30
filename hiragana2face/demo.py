from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Mapping, Sequence, Tuple

from PIL import Image, ImageOps

from .image_combiner import combine_images_with_affine

DownloadFunc = Callable[[str, Path], Mapping[str, Path]]
ResultPaths = Tuple[Path, Path]

_DEFAULT_TILE_SIZE = (256, 256)


def run_demo(
    text: str,
    *,
    results_dir: Path | str = Path("results"),
    download_func: DownloadFunc | None = None,
    tile_size: tuple[int, int] = _DEFAULT_TILE_SIZE,
    seed: int | None = None,
) -> ResultPaths:
    """Download Hiragana glyphs, normalize them, and build a combined image."""

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory() as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        download_dir = tmp_dir / "downloads"
        download_impl = download_func or _resolve_default_downloader()
        glyph_to_path = download_impl(text, download_dir)

        ordered_chars = [char for char in text if not char.isspace()]
        if not ordered_chars:
            raise ValueError("No Hiragana glyphs were downloaded; check input text.")

        missing = [char for char in ordered_chars if char not in glyph_to_path]
        if missing:
            raise ValueError(
                "Downloaded glyphs did not include all characters from the input text: "
                + ", ".join(sorted(set(missing)))
            )

        normalized_dir = tmp_dir / "normalized"
        normalized_dir.mkdir(parents=True, exist_ok=True)

        for index, glyph in enumerate(ordered_chars):
            source_path = Path(glyph_to_path[glyph])
            normalized_path = normalized_dir / f"{index:03d}_{glyph}.png"
            _normalize_image(source_path, normalized_path, tile_size)

        combined_path = results_path / "combined.png"
        transform_path = results_path / "transforms.json"

        combine_images_with_affine(
            input_dir=normalized_dir,
            output_image_path=combined_path,
            transform_data_path=transform_path,
            seed=seed,
        )

    return combined_path, transform_path


def _normalize_image(
    source: Path, destination: Path, tile_size: tuple[int, int]
) -> None:
    with Image.open(source) as image:
        rgba = image.convert("RGBA")
        padded = ImageOps.pad(
            rgba,
            tile_size,
            method=Image.Resampling.BICUBIC,
            color=(0, 0, 0, 0),
            centering=(0.5, 0.5),
        )
        padded.save(destination)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hiragana glyph collage demo")
    parser.add_argument("text", help="Hiragana text to fetch from Wiktionary")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory where combined image and parameters are stored.",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=_DEFAULT_TILE_SIZE,
        help="Width and height to normalize each glyph image to (default: 256 256)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed for deterministic affine transforms.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    combined, params = run_demo(
        args.text,
        results_dir=args.results_dir,
        tile_size=tuple(args.tile_size),
        seed=args.seed,
    )
    print(f"Combined image saved to {combined}")
    print(f"Affine parameters saved to {params}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def _resolve_default_downloader() -> DownloadFunc:
    try:
        return _import_downloader()
    except ModuleNotFoundError as original_error:
        project_root = Path(__file__).resolve().parents[1]
        candidate_repo = project_root.parent / "get_hiragana_from_Wikionary"
        package_dir = candidate_repo / "get_hiragana_from_wikionary"

        if package_dir.exists():
            candidate_str = str(candidate_repo)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            try:
                return _import_downloader()
            except ModuleNotFoundError:
                pass

        raise ModuleNotFoundError(
            "Could not import 'get_hiragana_from_wikionary'. Install the package "
            "(e.g. `uv pip install -e ../get_hiragana_from_Wikionary`) or ensure "
            "the repository is available."
        ) from original_error


def _import_downloader() -> DownloadFunc:
    from get_hiragana_from_wikionary.downloader import (  # type: ignore[import-not-found]
        download_hiragana_images,
    )

    return download_hiragana_images
