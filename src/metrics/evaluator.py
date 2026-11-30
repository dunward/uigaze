import numpy as np
from scipy.stats import pearsonr


def compute_cc(pred: np.ndarray, gt: np.ndarray) -> float:
    """Correlation Coefficient between predicted and ground truth saliency maps."""
    pred_flat = pred.flatten()
    gt_flat = gt.flatten()

    if pred_flat.std() == 0 or gt_flat.std() == 0:
        return 0.0

    cc, _ = pearsonr(pred_flat, gt_flat)
    return float(cc)


def compute_sim(pred: np.ndarray, gt: np.ndarray) -> float:
    """Similarity metric (histogram intersection of normalized distributions)."""
    # Normalize to probability distributions
    pred_norm = pred / (pred.sum() + 1e-10)
    gt_norm = gt / (gt.sum() + 1e-10)

    return float(np.minimum(pred_norm, gt_norm).sum())


def compute_kl(pred: np.ndarray, gt: np.ndarray) -> float:
    """KL Divergence from ground truth to predicted saliency map.

    KL(gt || pred) - measures how much information is lost when pred
    is used to approximate gt.
    """
    eps = 1e-10
    pred_norm = pred / (pred.sum() + eps) + eps
    gt_norm = gt / (gt.sum() + eps) + eps

    return float(np.sum(gt_norm * np.log(gt_norm / pred_norm)))


def compute_nss(pred: np.ndarray, fixation_map: np.ndarray) -> float:
    """Normalized Scanpath Saliency.

    Args:
        pred: Predicted saliency map.
        fixation_map: Binary fixation map (1 at fixation locations, 0 elsewhere).
    """
    if pred.std() == 0:
        return 0.0

    pred_normalized = (pred - pred.mean()) / pred.std()
    fixation_locations = fixation_map > 0

    if not fixation_locations.any():
        return 0.0

    return float(pred_normalized[fixation_locations].mean())


def compute_auc(pred: np.ndarray, fixation_map: np.ndarray) -> float:
    """Exact ROC AUC: P(fixated > nonfixated) + 0.5 * P(equal).

    Retains nonfixated-pixel negatives and one observation per marked pixel.
    Ties receive half credit, so a constant map has AUC 0.5. This integrates
    the full ROC, replacing the legacy positive-threshold Judd approximation.
    The uint8 histogram path is algebraically identical to the rank path.
    """
    values = pred.ravel()
    mask = fixation_map.ravel() > 0
    if pred.shape != fixation_map.shape:
        raise ValueError("Prediction and fixation map shapes must match")
    n_pos, n_neg = int(mask.sum()), int((~mask).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    if pred.dtype == np.uint8:
        pos = np.bincount(values[mask], minlength=256).astype(np.float64)
        neg = np.bincount(values[~mask], minlength=256).astype(np.float64)
        below = np.cumsum(neg) - neg
        return float(np.dot(pos, below + 0.5 * neg) / (n_pos * n_neg))
    pos, neg = values[mask], np.sort(values[~mask])
    left = np.searchsorted(neg, pos, side="left")
    right = np.searchsorted(neg, pos, side="right")
    return float(np.mean((left + right) / (2.0 * n_neg)))


def compute_cc_partial(pred: np.ndarray, gt: np.ndarray, prior: np.ndarray) -> float:
    """Partial correlation between pred and gt, controlling for a prior map.

    Measures the image-specific alignment that remains after removing the
    component both maps share with a generic prior (e.g. the dataset mean map).
    """
    p, g, c = pred.flatten(), gt.flatten(), prior.flatten()
    if p.std() == 0 or g.std() == 0 or c.std() == 0:
        return 0.0

    rpg = np.corrcoef(p, g)[0, 1]
    rpc = np.corrcoef(p, c)[0, 1]
    rgc = np.corrcoef(g, c)[0, 1]
    den = np.sqrt((1 - rpc**2) * (1 - rgc**2))
    if not np.isfinite(den) or den == 0:
        return 0.0

    return float((rpg - rpc * rgc) / den)


def evaluate_all(
    pred: np.ndarray,
    gt: np.ndarray,
    fixation_map: np.ndarray | None = None,
    prior: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute all saliency metrics.

    Args:
        pred: Predicted saliency map.
        gt: Ground truth saliency map (continuous).
        fixation_map: Binary fixation map. If None, NSS and AUC are skipped.
        prior: Generic prior map (e.g. leave-one-out dataset mean). If given,
            CC_partial (prior-controlled correlation) is included.

    Returns:
        Dict with metric names as keys and scores as values.
    """
    results = {
        "CC": compute_cc(pred, gt),
        "SIM": compute_sim(pred, gt),
        "KL": compute_kl(pred, gt),
    }

    if fixation_map is not None:
        results["NSS"] = compute_nss(pred, fixation_map)
        results["AUC"] = compute_auc(pred, fixation_map)

    if prior is not None:
        results["CC_partial"] = compute_cc_partial(pred, gt, prior)

    return results
