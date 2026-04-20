#!/usr/bin/env python3

import argparse
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from detector import DetectorWrapper, create_detector
from pc.pc_geometry import depth_to_points_and_colors, transform_points


@dataclass
class LeftEdgeGraspConfig:
    class_whitelist: Optional[Tuple[str, ...]] = ("bowl",)
    depth_scale: float = 0.001
    depth_z_min: float = 0.05
    depth_z_max: float = 2.0
    point_stride: int = 1
    z_band_min: Optional[float] = 0.8
    z_band_max: Optional[float] = 0.88
    left_percentile: float = 1.0
    y_band_width: float = 0.008
    y_inner_offset: float = 0
    fixed_grasp_z: Optional[float] = None
    min_points: int = 20


def _clamp_bbox(
    bbox: Dict[str, int],
    width: int,
    height: int,
) -> Optional[Tuple[int, int, int, int]]:
    x1 = int(np.clip(int(bbox["x1"]), 0, width - 1))
    y1 = int(np.clip(int(bbox["y1"]), 0, height - 1))
    x2 = int(np.clip(int(bbox["x2"]), 0, width))
    y2 = int(np.clip(int(bbox["y2"]), 0, height))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def _build_cropped_intrinsic(camera_intrinsic: np.ndarray, x1: int, y1: int) -> np.ndarray:
    k_crop = np.array(camera_intrinsic, dtype=np.float64, copy=True)
    k_crop[0, 2] -= float(x1)
    k_crop[1, 2] -= float(y1)
    return k_crop


def _project_base_point_to_pixel(
    point_base_xyz: np.ndarray,
    tmat_base_cam: np.ndarray,
    camera_intrinsic: np.ndarray,
) -> Optional[Tuple[int, int]]:
    point_h = np.array([point_base_xyz[0], point_base_xyz[1], point_base_xyz[2], 1.0], dtype=np.float64)
    tmat_cam_base = np.linalg.inv(tmat_base_cam)
    point_cam = tmat_cam_base @ point_h
    z = float(point_cam[2])
    if z <= 1e-6:
        return None

    fx = float(camera_intrinsic[0, 0])
    fy = float(camera_intrinsic[1, 1])
    cx = float(camera_intrinsic[0, 2])
    cy = float(camera_intrinsic[1, 2])
    u = int(round(fx * point_cam[0] / z + cx))
    v = int(round(fy * point_cam[1] / z + cy))
    return u, v


class BowlLeftEdgeGraspEstimator:
    def __init__(
        self,
        detector,
        camera_intrinsic: np.ndarray,
        controller,
        config: Optional[LeftEdgeGraspConfig] = None,
        classifier=None,
    ):
        self.detector = detector
        self.classifier = classifier
        self.controller = controller
        self.camera_intrinsic = np.array(camera_intrinsic, dtype=np.float64)
        self.cfg = config or LeftEdgeGraspConfig()
        self.class_whitelist = set(self.cfg.class_whitelist) if self.cfg.class_whitelist else None

    def _bbox_to_base_points(
        self,
        rgb_bgr: np.ndarray,
        depth_mm: np.ndarray,
        bbox: Dict[str, int],
        tmat_base_cam: np.ndarray,
    ) -> np.ndarray:
        h, w = depth_mm.shape[:2]
        clamped = _clamp_bbox(bbox, w, h)
        if clamped is None:
            return np.empty((0, 3), dtype=np.float32)

        x1, y1, x2, y2 = clamped
        rgb_crop = rgb_bgr[y1:y2, x1:x2]
        depth_crop = depth_mm[y1:y2, x1:x2]
        if depth_crop.size == 0:
            return np.empty((0, 3), dtype=np.float32)

        k_crop = _build_cropped_intrinsic(self.camera_intrinsic, x1, y1)
        points_cam, _ = depth_to_points_and_colors(
            depth_mm=depth_crop,
            rgb_bgr=rgb_crop,
            camera_intrinsic=k_crop,
            stride=max(1, int(self.cfg.point_stride)),
            depth_scale=float(self.cfg.depth_scale),
            z_min=float(self.cfg.depth_z_min),
            z_max=float(self.cfg.depth_z_max),
            return_scores=False,
        )
        if points_cam.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float32)

        points_base = transform_points(tmat_base_cam, points_cam)
        return points_base

    def _select_left_band(
        self,
        points_xyz: np.ndarray,
    ) -> Tuple[Optional[float], np.ndarray]:
        if points_xyz.shape[0] < self.cfg.min_points:
            return None, np.empty((0, 3), dtype=np.float32)

        # print("x_min : ", np.min(points_xyz[:, 0]), "x_max :", np.max(points_xyz[:, 0]), "z_min: ", np.min(points_xyz[:, 2]), "z_max: ", np.max(points_xyz[:, 2]))
        points = points_xyz
        if self.cfg.z_band_min is not None:
            points = points[points[:, 2] >= float(self.cfg.z_band_min)]
        if self.cfg.z_band_max is not None:
            points = points[points[:, 2] <= float(self.cfg.z_band_max)]
        if points.shape[0] < self.cfg.min_points:
            return None, np.empty((0, 3), dtype=np.float32)

        y_vals = points[:, 1]
        edge_percentile = float(np.clip(float(self.cfg.left_percentile), 0.0, 100.0))
        # Left side is +Y: use high-percentile Y as edge.
        y_edge = float(np.percentile(y_vals, 100.0 - edge_percentile))
        band_min = y_edge - float(self.cfg.y_band_width)
        band = points[(points[:, 1] >= band_min) & (points[:, 1] <= y_edge)]

        if band.shape[0] == 0:
            keep_k = min(30, points.shape[0])
            sort_idx = np.argsort(points[:, 1])
            band = points[sort_idx[-keep_k:]]

        return y_edge, band

    def estimate_from_detections(
        self,
        rgb_bgr: np.ndarray,
        depth_mm: np.ndarray,
        detections: Sequence[Dict],
        tmat_base_cam: np.ndarray,
        class_whitelist: Optional[Sequence[str]] = None,
    ) -> List[Dict]:
        if class_whitelist is None:
            active_whitelist = self.class_whitelist
        else:
            active_whitelist = set(class_whitelist) if class_whitelist else None

        results: List[Dict] = []
        for det in detections:
            obj_cls = str(det.get("class", ""))
            if active_whitelist is not None and obj_cls not in active_whitelist:
                continue

            bbox = det.get("bbox")
            if not isinstance(bbox, dict) or not all(k in bbox for k in ("x1", "y1", "x2", "y2")):
                continue

            points_base = self._bbox_to_base_points(rgb_bgr, depth_mm, bbox, tmat_base_cam)
            y_edge, left_band = self._select_left_band(points_base)
            if y_edge is None or left_band.shape[0] == 0:
                continue

            grasp_x = float(np.median(left_band[:, 0]))
            # Inward from +Y edge means moving toward -Y.
            grasp_y = float(y_edge - float(self.cfg.y_inner_offset))
            grasp_z = float(np.median(left_band[:, 2]))
            if self.cfg.fixed_grasp_z is not None:
                grasp_z = float(self.cfg.fixed_grasp_z)

            results.append(
                {
                    "class": obj_cls,
                    "confidence": float(det.get("confidence", 0.0)),
                    "bbox": {
                        "x1": int(bbox["x1"]),
                        "y1": int(bbox["y1"]),
                        "x2": int(bbox["x2"]),
                        "y2": int(bbox["y2"]),
                    },
                    "grasp_point_base": {
                        "X": grasp_x,
                        "Y": grasp_y,
                        "Z": grasp_z,
                    },
                    "debug": {
                        "points_in_bbox": int(points_base.shape[0]),
                        "points_in_left_band": int(left_band.shape[0]),
                        "y_edge": float(y_edge),
                    },
                }
            )

        results.sort(key=lambda item: item["bbox"]["x1"])
        return results

    def detect_and_estimate(
        self,
        rgb_bgr: np.ndarray,
        depth_mm: np.ndarray,
        tmat_base_cam: np.ndarray,
        class_whitelist: Optional[Sequence[str]] = None,
    ) -> Tuple[List[Dict], List[Dict]]:
        detections = self.detector.detect_and_postprocess(rgb_bgr)
        results = self.estimate_from_detections(
            rgb_bgr=rgb_bgr,
            depth_mm=depth_mm,
            detections=detections,
            tmat_base_cam=tmat_base_cam,
            class_whitelist=class_whitelist,
        )
        return detections, results

    @classmethod
    def from_controller(
        cls,
        controller,
        detector=None,
        classifier=None,
        config: Optional[LeftEdgeGraspConfig] = None,
        detector_name: str = "yolo",
        model_path: Optional[str] = None,
        conf_thres: float = 0.55,
        class_names: Optional[Sequence[str]] = None,
        classifier_name: str = "ultralytics",
        classifier_model_path: Optional[str] = None,
        classifier_post_kwargs: Optional[Dict[str, Any]] = None,
    ) -> "BowlLeftEdgeGraspEstimator":
        if detector is None:
            if detector_name == "yolo":
                detector = create_detector(
                    "yolo",
                    model_path=model_path,
                    post_kwargs={
                        "conf_threshold": float(conf_thres),
                        "class_whitelist": None,
                        "top_k": None,
                        "add_center": True,
                    },
                )
            else:
                detector = create_detector(detector_name)

        if config is None and class_names is not None:
            config = LeftEdgeGraspConfig(
                class_whitelist=tuple(class_names) if class_names else None,
            )

        if classifier is None and classifier_model_path:
            classifier = cls.create_classifier(
                classifier_pt_path=classifier_model_path,
                classifier_name=classifier_name,
                post_kwargs=classifier_post_kwargs,
            )

        return cls(
            detector=detector,
            camera_intrinsic=controller.camera_intrinsic,
            config=config,
            classifier=classifier,
            controller=controller,
        )

    def average_points_in_n_frames(
        self,
        n_frames: int = 5,
        iou_thres: float = 0.1,
    ) -> List[List[Dict[str, float]]]:
        controller = self.controller
        frame_count = max(1, int(n_frames))
        n_frames_results: List[List[Dict]] = []
        last_tf_warn_ts = 0.0
        last_tmat_base_cam = None

        for _ in range(frame_count):
            img_head, img_depth, _, _ = next(controller.mmk2.camera)
            if img_head is None or img_depth is None:
                continue

            try:
                tmat_base_cam = controller.tmat_headcam2base
                last_tmat_base_cam = tmat_base_cam
            except Exception as e:
                if last_tmat_base_cam is None:
                    now = time.time()
                    if now - last_tf_warn_ts >= 1.0:
                        print(f"[WARN] TF query failed and no cached transform yet: {e}")
                        last_tf_warn_ts = now
                    continue
                tmat_base_cam = last_tmat_base_cam
                now = time.time()
                if now - last_tf_warn_ts >= 1.0:
                    print(f"[WARN] TF query failed, using last valid transform: {e}")
                    last_tf_warn_ts = now

            _, results = self.detect_and_estimate(
                rgb_bgr=img_head,
                depth_mm=img_depth,
                tmat_base_cam=tmat_base_cam,
            )
            if results:
                n_frames_results.append(results)

        if not n_frames_results:
            return []

        base_results = n_frames_results[0]
        final_points: List[List[Dict[str, float]]] = [[item["grasp_point_base"]] for item in base_results]
        for cur_frame_results in n_frames_results[1:]:
            for idxresult, result in enumerate(base_results):
                best_iou = 0.0
                best_match = None
                for candidate in cur_frame_results:
                    iou = _cal_iou(result["bbox"], candidate["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best_match = candidate

                if best_match is not None and best_iou > float(iou_thres):
                    final_points[idxresult].append(best_match["grasp_point_base"])

        return final_points

    def estimate_averaged_grasp_point(
        self,
        n_frames: int = 5,
        target_idx: int = 0,
        iou_thres: float = 0.1,
    ) -> Optional[Dict[str, float]]:
        final_points = self.average_points_in_n_frames(
            n_frames=n_frames,
            iou_thres=iou_thres,
        )
        if not final_points or target_idx < 0 or target_idx >= len(final_points) or not final_points[target_idx]:
            return None

        cur_point = np.mean(
            [np.array([p["X"], p["Y"], p["Z"]], dtype=np.float64) for p in final_points[target_idx]],
            axis=0,
        )
        return {
            "X": float(cur_point[0]),
            "Y": float(cur_point[1]),
            "Z": float(cur_point[2]),
        }

    def estimate_averaged_grasp_points_with_classifier(
        self,
        detector_class_name: str,
        classifier=None,
        classifier_pt_path: Optional[str] = None,
        classifier_target_class_name: Optional[str] = None,
        n_frames: int = 5,
        iou_thres: float = 0.1,
        select_top_k: Optional[int] = 1,
        classifier_name: str = "ultralytics",
    ) -> List[Dict[str, Any]]:
        controller = self.controller
        target_detector_class = str(detector_class_name).strip()
        if not target_detector_class:
            return []

        frame_count = max(1, int(n_frames))
        iou_threshold = float(iou_thres)
        target_detector_class_lower = target_detector_class.lower()
        target_classifier_class_lower = (
            str(classifier_target_class_name).strip().lower() if classifier_target_class_name else None
        )

        frame_bundles: List[Dict[str, Any]] = []
        last_tf_warn_ts = 0.0
        last_tmat_base_cam = None
        for _ in range(frame_count):
            print("Capturing frame for grasp estimation...")
            img_head, img_depth, _, _ = next(controller.mmk2.camera)
            if img_head is None or img_depth is None:
                continue

            try:
                tmat_base_cam = controller.tmat_headcam2base
                last_tmat_base_cam = tmat_base_cam
            except Exception as e:
                if last_tmat_base_cam is None:
                    now = time.time()
                    if now - last_tf_warn_ts >= 1.0:
                        print(f"[WARN] TF query failed and no cached transform yet: {e}")
                        last_tf_warn_ts = now
                    continue
                tmat_base_cam = last_tmat_base_cam
                now = time.time()
                if now - last_tf_warn_ts >= 1.0:
                    print(f"[WARN] TF query failed, using last valid transform: {e}")
                    last_tf_warn_ts = now

            _, results = self.detect_and_estimate(
                rgb_bgr=img_head,
                depth_mm=img_depth,
                tmat_base_cam=tmat_base_cam,
                class_whitelist=(target_detector_class,),
            )
            filtered_results = [r for r in results if str(r.get("class", "")).lower() == target_detector_class_lower]
            if filtered_results:
                frame_bundles.append({"rgb_bgr": img_head, "results": filtered_results})

        print("Finished capturing frames for grasp estimation.")
        if not frame_bundles:
            return []

        base_bundle = frame_bundles[0]
        base_results = base_bundle["results"]
        merged_items: List[Dict[str, Any]] = []
        for base_item in base_results:
            points = [base_item["grasp_point_base"]]
            base_bbox = base_item["bbox"]

            for cur_bundle in frame_bundles[1:]:
                best_iou = 0.0
                best_match = None
                for candidate in cur_bundle["results"]:
                    iou = _cal_iou(base_bbox, candidate["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best_match = candidate
                if best_match is not None and best_iou > iou_threshold:
                    points.append(best_match["grasp_point_base"])

            mean_xyz = np.mean(
                [np.array([p["X"], p["Y"], p["Z"]], dtype=np.float64) for p in points],
                axis=0,
            )
            merged_items.append(
                {
                    "class": str(base_item.get("class", "")),
                    "confidence": float(base_item.get("confidence", 0.0)),
                    "bbox": {
                        "x1": int(base_bbox["x1"]),
                        "y1": int(base_bbox["y1"]),
                        "x2": int(base_bbox["x2"]),
                        "y2": int(base_bbox["y2"]),
                    },
                    "grasp_point_base": {
                        "X": float(mean_xyz[0]),
                        "Y": float(mean_xyz[1]),
                        "Z": float(mean_xyz[2]),
                    },
                    "num_frames_merged": int(len(points)),
                }
            )
        print("[INFO] Finished Object Detection and Point Averaging. Starting Classification...")
        active_classifier = classifier or self.classifier
        if active_classifier is None and classifier_pt_path:
            active_classifier = self.create_classifier(
                classifier_pt_path=classifier_pt_path,
                classifier_name=classifier_name,
            )

        if active_classifier is not None:
            ref_rgb = base_bundle["rgb_bgr"]
            ref_h, ref_w = ref_rgb.shape[:2]
            per_item_preds: List[List[Dict[str, Any]]] = [[] for _ in merged_items]

            valid_indices: List[int] = []
            valid_crops: List[np.ndarray] = []
            for idx, item in enumerate(merged_items):
                clamped = _clamp_bbox(item["bbox"], ref_w, ref_h)
                if clamped is None:
                    continue
                x1, y1, x2, y2 = clamped
                crop = ref_rgb[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                valid_indices.append(idx)
                valid_crops.append(crop)

            if valid_crops:
                batch_done = False
                if hasattr(active_classifier, "classify_batch_and_postprocess"):
                    try:
                        batch_preds = active_classifier.classify_batch_and_postprocess(valid_crops)
                        for item_idx, preds in zip(valid_indices, batch_preds):
                            per_item_preds[item_idx] = preds if isinstance(preds, list) else []
                        batch_done = True
                    except Exception as e:
                        print(f"[WARN] classify_batch_and_postprocess failed, fallback to per-item classify: {e}")
                elif hasattr(active_classifier, "classify_batch"):
                    try:
                        batch_preds = active_classifier.classify_batch(valid_crops)
                        for item_idx, preds in zip(valid_indices, batch_preds):
                            per_item_preds[item_idx] = preds if isinstance(preds, list) else []
                        batch_done = True
                    except Exception as e:
                        print(f"[WARN] classify_batch failed, fallback to per-item classify: {e}")

                if not batch_done:
                    for item_idx, crop in zip(valid_indices, valid_crops):
                        if hasattr(active_classifier, "classify_and_postprocess"):
                            preds = active_classifier.classify_and_postprocess(crop)
                        elif hasattr(active_classifier, "detect_and_postprocess"):
                            preds = active_classifier.detect_and_postprocess(crop)
                        elif hasattr(active_classifier, "classify"):
                            preds = active_classifier.classify(crop)
                        else:
                            raise TypeError(
                                "classifier wrapper must provide classify_and_postprocess(...) "
                                "or detect_and_postprocess(...) or classify(...)"
                            )
                        per_item_preds[item_idx] = preds if isinstance(preds, list) else []

            for idx, item in enumerate(merged_items):
                preds = per_item_preds[idx]

                top1 = preds[0] if preds else None
                selector_score = 0.0
                if target_classifier_class_lower:
                    matched_pred = next(
                        (
                            p
                            for p in preds
                            if str(p.get("class", "")).strip().lower() == target_classifier_class_lower
                        ),
                        None,
                    )
                    selector_score = float(matched_pred.get("confidence", 0.0)) if matched_pred else 0.0
                elif top1 is not None:
                    selector_score = float(top1.get("confidence", 0.0))

                item["classifier"] = {
                    "target_class": classifier_target_class_name,
                    "selector_score": float(selector_score),
                    "top1_class": (str(top1.get("class", "")) if top1 is not None else None),
                    "top1_confidence": (float(top1.get("confidence", 0.0)) if top1 is not None else 0.0),
                    "predictions": preds,
                }
                item["_selector_score"] = float(selector_score)

            merged_items.sort(
                key=lambda x: (
                    float(x.get("_selector_score", 0.0)),
                    int(x.get("num_frames_merged", 0)),
                    float(x.get("confidence", 0.0)),
                ),
                reverse=True,
            )
        else:
            merged_items.sort(key=lambda x: x["bbox"]["x1"])

        if select_top_k is not None:
            select_top_k_int = int(select_top_k)
            if select_top_k_int > 0:
                merged_items = merged_items[:select_top_k_int]

        for item in merged_items:
            if "_selector_score" in item:
                del item["_selector_score"]
        print(f"Estimated {len(merged_items)} grasp points after merging and classification.")
        return merged_items

    @staticmethod
    def create_classifier(
        classifier_pt_path: str,
        classifier_name: str = "ultralytics",
        post_kwargs: Optional[Dict[str, Any]] = None,
    ):
        from classifier import create_classifier as _create_classifier

        return _create_classifier(
            classifier_name,
            model_path=classifier_pt_path,
            post_kwargs=post_kwargs
            if post_kwargs is not None
            else {
                "conf_threshold": 0.0,
                "class_whitelist": None,
                "top_k": None,
            },
        )

    @classmethod
    def estimate_averaged_grasp_point_once(
        cls,
        controller,
        n_frames: int = 5,
        target_idx: int = 0,
        iou_thres: float = 0.1,
        detector_name: str = "yolo",
        model_path: Optional[str] = None,
        conf_thres: float = 0.55,
        class_names: Optional[Sequence[str]] = None,
    ) -> Optional[Dict[str, float]]:
        estimator = cls.from_controller(
            controller=controller,
            detector=None,
            config=None,
            detector_name=detector_name,
            model_path=model_path,
            conf_thres=conf_thres,
            class_names=class_names,
        )
        return estimator.estimate_averaged_grasp_point(
            n_frames=n_frames,
            target_idx=target_idx,
            iou_thres=iou_thres,
        )

    @classmethod
    def estimate_averaged_grasp_points_with_classifier_once(
        cls,
        controller,
        detector_class_name: str,
        classifier=None,
        classifier_pt_path: Optional[str] = None,
        classifier_target_class_name: Optional[str] = None,
        n_frames: int = 5,
        iou_thres: float = 0.1,
        select_top_k: Optional[int] = 1,
        detector_name: str = "yolo",
        detector_model_path: Optional[str] = None,
        detector_conf_thres: float = 0.55,
        classifier_name: str = "ultralytics",
    ) -> List[Dict[str, Any]]:
        estimator = cls.from_controller(
            controller=controller,
            detector=None,
            classifier=classifier,
            config=None,
            detector_name=detector_name,
            model_path=detector_model_path,
            conf_thres=detector_conf_thres,
            class_names=None,
            classifier_name=classifier_name,
            classifier_model_path=classifier_pt_path,
        )
        return estimator.estimate_averaged_grasp_points_with_classifier(
            detector_class_name=detector_class_name,
            classifier=None,
            classifier_pt_path=None,
            classifier_target_class_name=classifier_target_class_name,
            n_frames=n_frames,
            iou_thres=iou_thres,
            select_top_k=select_top_k,
            classifier_name=classifier_name,
        )


def _draw_results(
    frame_bgr: np.ndarray,
    results: Sequence[Dict],
    tmat_base_cam: np.ndarray,
    camera_intrinsic: np.ndarray,
) -> np.ndarray:
    vis = frame_bgr.copy()
    for idx, item in enumerate(results):
        p = item["grasp_point_base"]
        point_base = np.array([p["X"], p["Y"], p["Z"]], dtype=np.float64)
        uv = _project_base_point_to_pixel(point_base, tmat_base_cam, camera_intrinsic)
        if uv is None:
            continue

        u, v = uv
        if 0 <= u < vis.shape[1] and 0 <= v < vis.shape[0]:
            cv2.circle(vis, (u, v), 6, (0, 0, 255), -1)
            cv2.putText(
                vis,
                f"#{idx} ({p['X']:.3f},{p['Y']:.3f},{p['Z']:.3f})",
                (u + 8, max(20, v - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (20, 220, 255),
                1,
                cv2.LINE_AA,
            )
    return vis


def _print_results(results: Sequence[Dict]) -> None:
    if not results:
        print("No valid grasp points.")
        return

    print(f"Detected {len(results)} grasp points:")
    for idx, item in enumerate(results):
        p = item["grasp_point_base"]
        bbox = item["bbox"]
        print(
            f"  [{idx}] class={item['class']:<12s} conf={item['confidence']:.2f} "
            f"bbox=({bbox['x1']},{bbox['y1']},{bbox['x2']},{bbox['y2']}) "
            f"base=({p['X']:.4f}, {p['Y']:.4f}, {p['Z']:.4f}) "
            f"band_n={item['debug']['points_in_left_band']}"
        )



def build_argparser() -> argparse.ArgumentParser:
    registry = getattr(DetectorWrapper, "_REGISTRY", {}) or {}
    detector_choices = tuple(sorted(registry.keys())) if registry else ("yolo",)
    default_detector = "yolo" if "yolo" in detector_choices else detector_choices[0]

    parser = argparse.ArgumentParser(description="Bowl left-edge grasp point estimator from bbox + point cloud")
    parser.add_argument("--detector", type=str, default=default_detector, choices=detector_choices)

    parser.add_argument("--model-path", type=str, default=None, help="YOLO model path")
    parser.add_argument("--conf-thres", type=float, default=0.55, help="YOLO confidence threshold")
    parser.add_argument(
        "--class-name",
        type=str,
        action="append",
        default=None,
        help="Target class whitelist. Can be repeated. Example: --class-name bowl --class-name wan",
    )
    parser.add_argument("--point-stride", type=int, default=1)
    parser.add_argument("--depth-z-min", type=float, default=0.05)
    parser.add_argument("--depth-z-max", type=float, default=2.0)
    parser.add_argument("--z-band-min", type=float, default=0.8, help="Filter z min in base frame")
    parser.add_argument("--z-band-max", type=float, default=0.88, help="Filter z max in base frame")
    parser.add_argument(
        "--left-percentile",
        type=float,
        default=1.0,
        help="Edge percentile from +Y side (left side). 5 means near y_max edge.",
    )
    parser.add_argument("--y-band-width", type=float, default=0.008, help="Y narrow-band width in meters")
    parser.add_argument("--y-inner-offset", type=float, default=0, help="Offset from Y-edge inward")
    parser.add_argument("--x-band-width", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--x-inner-offset", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--fixed-grasp-z", type=float, default=None, help="Override z if provided")
    parser.add_argument("--show", action="store_true", help="Show visualization window")
    parser.add_argument("--print-interval", type=float, default=0.5, help="Print interval in seconds")
    return parser

def _cal_iou(boxA: Dict[str, int], boxB: Dict[str, int]) -> float:
    xA = max(boxA["x1"], boxB["x1"])
    yA = max(boxA["y1"], boxB["y1"])
    xB = min(boxA["x2"], boxB["x2"])
    yB = min(boxA["y2"], boxB["y2"])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA["x2"] - boxA["x1"]) * (boxA["y2"] - boxA["y1"])
    boxBArea = (boxB["x2"] - boxB["x1"]) * (boxB["y2"] - boxB["y1"])
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def average_points_in_n_frames(estimator, n_frames: int = 1) -> List[List[Dict[str, float]]]:
    return estimator.average_points_in_n_frames(n_frames=n_frames)


def _cal_cluster_distances(points: List[Dict[str, float]]) -> np.ndarray:
    coords = np.array([[p["X"], p["Y"], p["Z"]] for p in points], dtype=np.float64)
    centers = np.mean(coords, axis=0)
    dists = np.mean(np.linalg.norm(coords - centers, axis=1))

    return dists

def main() -> None:
    args = build_argparser().parse_args()
    from robot.mmk2_controller import MMK2Controller

    controller = MMK2Controller()

    if args.detector == "yolo":
        detector = create_detector(
            "yolo",
            model_path=args.model_path,
            post_kwargs={
                "conf_threshold": float(args.conf_thres),
                "class_whitelist": None,
                "top_k": None,
                "add_center": True,
            },
        )
    else:
        detector = create_detector(args.detector)

    if args.class_name:
        class_names = args.class_name
    else:
        class_names = ["bowl"]

    y_band_width = float(args.y_band_width if args.x_band_width is None else args.x_band_width)
    y_inner_offset = float(args.y_inner_offset if args.x_inner_offset is None else args.x_inner_offset)

    cfg = LeftEdgeGraspConfig(
        class_whitelist=tuple(class_names) if class_names else None,
        point_stride=max(1, int(args.point_stride)),
        depth_z_min=float(args.depth_z_min),
        depth_z_max=float(args.depth_z_max),
        z_band_min=args.z_band_min,
        z_band_max=args.z_band_max,
        left_percentile=float(args.left_percentile),
        y_band_width=y_band_width,
        y_inner_offset=y_inner_offset,
        fixed_grasp_z=args.fixed_grasp_z,
    )
    estimator = BowlLeftEdgeGraspEstimator(
        detector=detector,
        camera_intrinsic=controller.camera_intrinsic,
        config=cfg,
        controller=controller,
    )

    last_print_ts = 0.0
    if args.show:
        cv2.namedWindow("Bowl Grasp Points", cv2.WINDOW_NORMAL)


    print("Running bowl left-edge grasp estimation. Press 'q' to exit.")
    while True:
        cur_target_pose = estimator.estimate_averaged_grasp_point(n_frames=5, target_idx=0)
        if cur_target_pose is None:
            now = time.time()
            if now - last_print_ts >= max(0.05, float(args.print_interval)):
                print("No valid averaged grasp point.")
                last_print_ts = now
            continue
        print(
            f"Final averaged grasp point: X={cur_target_pose['X']:.4f}, "
            f"Y={cur_target_pose['Y']:.4f}, Z={cur_target_pose['Z']:.4f}"
        )
        final_result = [{"grasp_point_base": cur_target_pose}]

        img_head, img_depth, _, _ = next(controller.mmk2.camera)
        vis = _draw_results(img_head, final_result, controller.tmat_headcam2base, controller.camera_intrinsic)
        if args.show:
            cv2.imshow("Bowl Grasp Points", vis)
            while True:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

                if key == ord("g"):
                    print("Recalculating grasp point...")
                    angle_x = 0.0
                    angle_y = 90.0
                    angle_z = 0.0
                    angle_deg_dict = {"x": angle_x, "y": angle_y, "z": angle_z}
                    controller.grasp_single_target(cur_target_pose, "left_arm",angle_deg_dict=angle_deg_dict, gripper_val=0)
                


if __name__ == "__main__":
    main()
