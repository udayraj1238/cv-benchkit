"""Unit tests for compute_map."""

from __future__ import annotations

import numpy as np
import pytest

from cv_benchkit import compute_map


def test_perfect_detector_map_is_one() -> None:
    result = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.array([0.9])],
        num_classes=1,
    )
    assert result["map"] == pytest.approx(1.0)
    assert result["per_class_ap"] == {0: 1.0}
    assert result["iou_thresholds"] == [0.5]


def test_duplicate_detection_counts_one_tp() -> None:
    # Two ground-truth boxes, three predictions: the second prediction is an
    # exact duplicate of the first, so it is a false positive. Scores in
    # confidence order are [0.9 TP, 0.8 FP, 0.7 TP] with 2 ground truths,
    # giving precision [1, 1/2, 2/3] and recall [1/2, 1/2, 1].
    # all_points AP = 1/2 * 1 + 1/2 * 2/3 = 5/6; interp_11 AP = 28/33.
    gt_boxes = [np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])]
    gt_labels = [np.array([0, 0])]
    pred_boxes = [
        np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [0.0, 0.0, 10.0, 10.0],
                [20.0, 20.0, 30.0, 30.0],
            ]
        )
    ]
    pred_labels = [np.array([0, 0, 0])]
    pred_scores = [np.array([0.9, 0.8, 0.7])]

    result_all = compute_map(
        gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, num_classes=1
    )
    assert result_all["map"] == pytest.approx(5 / 6)

    result_11 = compute_map(
        gt_boxes,
        gt_labels,
        pred_boxes,
        pred_labels,
        pred_scores,
        num_classes=1,
        method="interp_11",
    )
    assert result_11["map"] == pytest.approx(28 / 33)


def test_second_best_unmatched_ground_truth_still_matches() -> None:
    # Regression test for the PR #114 review: two overlapping GT boxes of
    # the same class. Pred 1 (0.8) overlaps already-matched GT 0 most
    # (IoU 0.95), but unmatched GT 1 is still above threshold (IoU ~0.947),
    # so it is a true positive and mAP is 1.0, not 0.5.
    result = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 9.0, 10.0]])],
        [np.array([0, 0])],
        [np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 9.5, 10.0]])],
        [np.array([0, 0])],
        [np.array([0.9, 0.8])],
        num_classes=1,
    )
    assert result["map"] == pytest.approx(1.0)
    assert result["per_class_ap"] == {0: 1.0}
    assert result["iou_thresholds"] == [0.5]


def test_multi_threshold_map_050_095() -> None:
    # The prediction overlaps the ground truth with IoU 0.81: it passes the
    # thresholds 0.50-0.80 (7 of 10) and fails 0.85-0.95, so AP is 7/10.
    result = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.array([[1.0, 1.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.array([0.9])],
        num_classes=1,
        iou_thresholds=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
    )
    assert result["map"] == pytest.approx(0.7)
    assert result["per_class_ap"][0] == pytest.approx(0.7)
    assert set(result["per_class_ap"]) == {0}
    assert result["iou_thresholds"] == [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


def test_iou_exactly_at_threshold_counts_as_tp() -> None:
    # Pred [0, 0, 10, 5] against GT [0, 0, 10, 10]: intersection 50, union
    # 100, IoU exactly 0.5. The match is inclusive (>= threshold).
    result = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.array([[0.0, 0.0, 10.0, 5.0]])],
        [np.array([0])],
        [np.array([0.9])],
        num_classes=1,
        iou_thresholds=0.5,
    )
    assert result["map"] == pytest.approx(1.0)


def test_unsorted_predictions_sorted_by_score() -> None:
    # The duplicate is listed first with the lower score; the higher-score
    # copy must still win the ground-truth match.
    result = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [
            np.array(
                [
                    [0.0, 0.0, 10.0, 10.0],
                    [0.0, 0.0, 10.0, 10.0],
                ]
            )
        ],
        [np.array([0, 0])],
        [np.array([0.8, 0.9])],
        num_classes=1,
    )
    assert result["map"] == pytest.approx(1.0)


def test_multi_image_scores_aggregate_before_ap() -> None:
    # The high-score false positive comes from image 2, before the true
    # positive from image 1. Aggregating first gives AP 0.25; averaging
    # per-image APs would give (1.0 + 0.0) / 2 = 0.5 instead.
    result = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0]), np.array([0])],
        [np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([[50.0, 50.0, 60.0, 60.0]])],
        [np.array([0]), np.array([0])],
        [np.array([0.9]), np.array([0.95])],
        num_classes=1,
    )
    assert result["map"] == pytest.approx(0.25)


def test_wrong_class_prediction_does_not_match() -> None:
    # Same box, wrong class: class 0 keeps its ground truth unmatched (AP 0)
    # and class 1, with no ground truth, is omitted from the result.
    result = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([1])],
        [np.array([0.9])],
        num_classes=2,
    )
    assert result["map"] == pytest.approx(0.0)
    assert result["per_class_ap"] == {0: 0.0}


def test_absent_class_omitted_from_map() -> None:
    # Classes 0 and 2 are detected perfectly; class 1 has no ground truth,
    # so even its high-score prediction must not enter the average.
    result = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])],
        [np.array([0, 2])],
        [
            np.array(
                [
                    [0.0, 0.0, 10.0, 10.0],
                    [20.0, 20.0, 30.0, 30.0],
                    [40.0, 40.0, 50.0, 50.0],
                ]
            )
        ],
        [np.array([0, 2, 1])],
        [np.array([0.9, 0.8, 0.99])],
        num_classes=3,
    )
    assert result["map"] == pytest.approx(1.0)
    assert set(result["per_class_ap"]) == {0, 2}


def test_empty_predictions_yield_zero() -> None:
    result = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.empty((0, 4))],
        [np.array([], dtype=np.int64)],
        [np.array([])],
        num_classes=1,
    )
    assert result["map"] == pytest.approx(0.0)
    assert result["per_class_ap"] == {0: 0.0}


def test_empty_ground_truth_yield_zero() -> None:
    result = compute_map(
        [np.empty((0, 4))],
        [np.array([], dtype=np.int64)],
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.array([0.9])],
        num_classes=1,
    )
    assert result["map"] == pytest.approx(0.0)
    assert result["per_class_ap"] == {}

    # No images at all is the same clean zero.
    result_empty = compute_map([], [], [], [], [], num_classes=2)
    assert result_empty["map"] == pytest.approx(0.0)
    assert result_empty["per_class_ap"] == {}
    assert result_empty["iou_thresholds"] == [0.5]


def test_scalar_threshold_normalized_and_return_shape() -> None:
    result = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.array([0.9])],
        num_classes=1,
    )
    assert set(result.keys()) == {"map", "per_class_ap", "iou_thresholds"}
    assert result["iou_thresholds"] == [0.5]
    assert isinstance(result["map"], float)
    assert list(result["per_class_ap"].keys()) == [0]

    result_list = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.array([[0.0, 0.0, 10.0, 10.0]])],
        [np.array([0])],
        [np.array([0.9])],
        num_classes=1,
        iou_thresholds=[0.5, 0.75],
    )
    assert result_list["iou_thresholds"] == [0.5, 0.75]


def test_invalid_inputs_raise_value_error() -> None:
    gt_boxes = [np.array([[0.0, 0.0, 10.0, 10.0]])]
    gt_labels = [np.array([0])]
    pred_boxes = [np.array([[0.0, 0.0, 10.0, 10.0]])]
    pred_labels = [np.array([0])]
    pred_scores = [np.array([0.9])]

    with pytest.raises(ValueError, match="same length"):
        compute_map(
            gt_boxes,
            [np.array([0]), np.array([0])],
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
        )

    with pytest.raises(ValueError, match="sequence of per-image arrays"):
        compute_map(
            np.array([[0.0, 0.0, 10.0, 10.0]]),
            gt_labels,
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
        )

    with pytest.raises(ValueError, match="4 coordinates"):
        compute_map(
            [np.array([[0.0, 0.0, 10.0]])],
            gt_labels,
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
        )

    with pytest.raises(ValueError, match="finite"):
        compute_map(
            [np.array([[np.nan, 0.0, 10.0, 10.0]])],
            gt_labels,
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
        )

    with pytest.raises(ValueError, match="finite"):
        compute_map(
            gt_boxes,
            gt_labels,
            pred_boxes,
            pred_labels,
            [np.array([np.nan])],
            num_classes=1,
        )

    with pytest.raises(ValueError, match="in range"):
        compute_map(
            gt_boxes,
            [np.array([2])],
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=2,
        )

    with pytest.raises(ValueError, match="in range"):
        compute_map(
            gt_boxes,
            gt_labels,
            pred_boxes,
            [np.array([-1])],
            pred_scores,
            num_classes=2,
        )

    with pytest.raises(ValueError, match="positive integer"):
        compute_map(gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, num_classes=0)

    with pytest.raises(ValueError, match="positive integer"):
        compute_map(gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, num_classes=-1)

    with pytest.raises(ValueError, match="must not be empty"):
        compute_map(
            gt_boxes,
            gt_labels,
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
            iou_thresholds=[],
        )

    with pytest.raises(ValueError, match="must be in"):
        compute_map(
            gt_boxes,
            gt_labels,
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
            iou_thresholds=0.0,
        )

    with pytest.raises(ValueError, match="must be in"):
        compute_map(
            gt_boxes,
            gt_labels,
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
            iou_thresholds=1.5,
        )

    with pytest.raises(ValueError, match="Unsupported AP method"):
        compute_map(
            gt_boxes,
            gt_labels,
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
            method="invalid",
        )

    with pytest.raises(ValueError, match="must match"):
        compute_map(
            gt_boxes,
            [np.array([0, 0])],
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
        )

    with pytest.raises(ValueError, match="must match"):
        compute_map(
            gt_boxes,
            gt_labels,
            pred_boxes,
            pred_labels,
            [np.array([0.9, 0.8])],
            num_classes=1,
        )

    with pytest.raises(ValueError, match="float or a sequence of floats"):
        compute_map(
            gt_boxes,
            gt_labels,
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
            iou_thresholds="abc",
        )

    with pytest.raises(ValueError, match="1D sequence"):
        compute_map(
            gt_boxes,
            gt_labels,
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
            iou_thresholds=[[0.5]],
        )

    with pytest.raises(ValueError, match="must be a 1D array"):
        compute_map(
            gt_boxes,
            [np.array([[0]])],
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
        )

    with pytest.raises(ValueError, match="must be a 1D array"):
        compute_map(
            gt_boxes,
            gt_labels,
            pred_boxes,
            pred_labels,
            [np.array([[0.9]])],
            num_classes=1,
        )

    with pytest.raises(ValueError, match="sequences of per-image arrays"):
        compute_map(
            5,
            gt_labels,
            pred_boxes,
            pred_labels,
            pred_scores,
            num_classes=1,
        )


def test_prediction_in_image_without_ground_truth() -> None:
    # Class 0 has ground truth in image 1 and only a prediction in image 2.
    # The image-2 prediction is a false positive, but the class still
    # reaches AP 1.0 because the true positive outscores it.
    result = compute_map(
        [np.array([[0.0, 0.0, 10.0, 10.0]]), np.empty((0, 4))],
        [np.array([0]), np.array([], dtype=np.int64)],
        [np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([[50.0, 50.0, 60.0, 60.0]])],
        [np.array([0]), np.array([0])],
        [np.array([0.9]), np.array([0.8])],
        num_classes=1,
    )
    assert result["map"] == pytest.approx(1.0)
    assert result["per_class_ap"] == {0: 1.0}
