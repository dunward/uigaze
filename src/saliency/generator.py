"""UEyes-compatible weighted saliency maps (revision protocol v2)."""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

SCREEN_WIDTH, SCREEN_HEIGHT = 1920, 1200
PROTOCOL_VERSION = 'ueyes-display40-uint8-v2'


def image_sigma(width: int, height: int, sigma_screen: float = 40.0) -> float:
    """Convert display pixels to original-image pixels under letterboxing."""
    return sigma_screen / min(SCREEN_WIDTH / width, SCREEN_HEIGHT / height)


def _sparse_filter(px, py, weights, width, height, sigma):
    """Exact separable Gaussian sum, with scipy's reflect boundary/truncation.

    Apply the first (x) axis to occupied columns only, then sum their second-axis
    responses. This avoids convolving empty columns in sparse predicted maps;
    no kernel approximation or resized evaluation grid is introduced.
    """
    out = np.zeros((width, height), dtype=np.float64)
    for y in np.unique(py):
        take = py == y
        col = np.bincount(px[take], weights=weights[take], minlength=width)
        vx = gaussian_filter1d(col, sigma, mode='reflect', truncate=4.0)
        impulse = np.zeros(height)
        impulse[y] = 1.
        vy = gaussian_filter1d(impulse, sigma, mode='reflect', truncate=4.0)
        ix, iy = np.flatnonzero(vx), np.flatnonzero(vy)
        if ix.size and iy.size:
            xs, ys = slice(ix[0], ix[-1]+1), slice(iy[0], iy[-1]+1)
            out[xs, ys] += vx[xs, None] * vy[None, ys]
    return out


def map_from_pixels(px, py, weights, width, height, *, sigma_image=None,
                    sigma_screen=40.0, quantize=True, backend='scipy'):
    """Splat integer pixels, blur in UEyes x/y order, normalize, then quantize.

    UEyes saves uint8 maps after truncation. Return the same levels as float64
    in [0,1], without applying a lossy JPEG encoding. Use quantize=False only
    for implementation verification. Coordinates must already be valid pixels.
    """
    px, py = np.asarray(px, dtype=int), np.asarray(py, dtype=int)
    weights = np.asarray(weights, dtype=np.float64)
    if width <= 0 or height <= 0 or not (px.shape == py.shape == weights.shape):
        raise ValueError('Invalid image dimensions or point arrays')
    if (not np.isfinite(weights).all() or (weights < 0).any()
            or (px < 0).any() or (px >= width).any()
            or (py < 0).any() or (py >= height).any()):
        raise ValueError('Invalid weighted pixel coordinates')
    sigma = image_sigma(width, height, sigma_screen) if sigma_image is None else sigma_image
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('sigma must be positive and finite')
    if backend == 'sparse':
        sal = _sparse_filter(px, py, weights, width, height, sigma)
    elif backend == 'scipy':
        canvas = np.zeros((width, height), dtype=np.float64)
        np.add.at(canvas, (px, py), weights)
        sal = gaussian_filter(canvas, sigma=[sigma, sigma], mode='reflect', truncate=4.0)
    else:
        raise ValueError(f'Unknown backend: {backend}')
    peak = sal.max()
    if peak > 0:
        sal /= peak
    if quantize:
        sal = (255 * sal).astype(np.uint8).astype(np.float64) / 255.
    return sal.T


def generate_saliency_map(gaze_points: list, width: int = 1920,
                          height: int = 1200, sigma: float | None = None,
                          *, backend='scipy') -> np.ndarray:
    """Build a map using a 40-display-pixel kernel and UEyes quantization.

    An explicit sigma overrides the kernel in IMAGE pixels for sensitivity
    analysis. Normalized model coordinates include both edges: floor(x*width),
    with x=1 mapped to the final pixel. Off-screen human observations are instead
    rejected before they reach map_from_pixels; valid model endpoints are kept.
    """
    points = np.array([(p.x, p.y, p.intensity) for p in gaze_points], dtype=float).reshape(-1, 3)
    if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
        raise ValueError('Model coordinates and intensities must be finite in [0,1]')
    px = np.minimum((points[:, 0] * width).astype(int), width-1)
    py = np.minimum((points[:, 1] * height).astype(int), height-1)
    return map_from_pixels(px, py, points[:, 2], width, height,
                           sigma_image=sigma, backend=backend)
