"""Generate a synthetic UAV thermal frame so the demo works out of the box.

Run from the project root:  python scripts/generate_sample.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 960, 720


def main() -> None:
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)

    # Cool terrain with rolling hills and sensor noise.
    base = 38 + 26 * (yy / HEIGHT) + 10 * np.sin(xx / 90.0) * np.cos(yy / 130.0)
    base = base + rng.normal(0, 3.0, (HEIGHT, WIDTH))
    image = base.clip(0, 255)

    # Warm dry ridge.
    ridge = 255 * np.exp(-(((xx - 620) / 230.0) ** 2 + ((yy - 470) / 80.0) ** 2))
    image += 0.55 * ridge

    def blob(cx: float, cy: float, sx: float, sy: float, peak: float) -> np.ndarray:
        gaussian = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        gaussian *= 1 + 0.12 * np.sin(xx / 13.0 + cy) * np.cos(yy / 17.0 + cx)
        return peak * gaussian

    # Three heat signatures of different sizes/intensities.
    image += blob(330, 300, 26, 34, 210)
    image += blob(560, 250, 44, 30, 175)
    image += blob(690, 430, 70, 52, 160)

    # Scattered embers / sparks.
    for _ in range(140):
        cx, cy = rng.uniform(250, 800), rng.uniform(180, 520)
        distance = ((xx - cx) / 6.0) ** 2 + ((yy - cy) / 6.0) ** 2
        if rng.random() < 0.4:
            image += np.exp(-distance) * rng.uniform(80, 180)

    image = np.clip(image, 0, 255).astype(np.uint8)
    image = cv2.GaussianBlur(image, (3, 3), 0)
    noisy = image.astype(np.int16) + rng.integers(-3, 4, (HEIGHT, WIDTH))
    image = np.clip(noisy, 0, 255).astype(np.uint8)

    output = Path(__file__).resolve().parent.parent / "static" / "samples" / "demo_thermal.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise SystemExit("Failed to encode the sample image.")
    buffer.tofile(str(output))
    print(f"Wrote demo frame -> {output}")


if __name__ == "__main__":
    main()
