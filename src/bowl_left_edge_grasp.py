#!/usr/bin/env python3

import argparse
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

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
    z_band_min: Optional[float] = None
    z_band_max: Optional[float] = None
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
        config: Optional[LeftEdgeGraspConfig] = None,
    ):
        self.detector = detector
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
    ) -> List[Dict]:
        results: List[Dict] = []
        for det in detections:
            obj_cls = str(det.get("class", ""))
            if self.class_whitelist is not None and obj_cls not in self.class_whitelist:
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
    ) -> Tuple[List[Dict], List[Dict]]:
        detections = self.detector.detect_and_postprocess(rgb_bgr)
        results = self.estimate_from_detections(
            rgb_bgr=rgb_bgr,
            depth_mm=depth_mm,
            detections=detections,
            tmat_base_cam=tmat_base_cam,
        )
        return detections, results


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


def _parse_manual_bbox_arg(raw: str) -> Dict[str, int]:
    text = str(raw).strip()
    parts = [x.strip() for x in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("manual bbox format must be: x1,y1,x2,y2")
    try:
        x1, y1, x2, y2 = [int(float(x)) for x in parts]
    except Exception as exc:
        raise argparse.ArgumentTypeError(f"manual bbox parse failed: {exc}") from exc
    if x2 <= x1 or y2 <= y1:
        raise argparse.ArgumentTypeError("manual bbox requires x2>x1 and y2>y1")
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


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
    parser.add_argument("--manual-class-name", type=str, default="bowl", help="Class name for manual_bbox detector")
    parser.add_argument("--manual-confidence", type=float, default=1.0, help="Confidence for manual_bbox detector")
    parser.add_argument(
        "--manual-bbox",
        type=_parse_manual_bbox_arg,
        default=None,
        help="Preset bbox for manual_bbox detector: x1,y1,x2,y2",
    )
    parser.add_argument(
        "--manual-no-persist",
        action="store_true",
        help="manual_bbox only: do not persist selection (select every frame)",
    )
    parser.add_argument(
        "--manual-single-select",
        action="store_true",
        help="manual_bbox only: select a single ROI instead of multiple ROIs",
    )
    parser.add_argument(
        "--manual-window-name",
        type=str,
        default="Manual BBox Selector",
        help="manual_bbox only: OpenCV ROI selection window title",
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
    elif args.detector == "manual_bbox":
        detector = create_detector(
            "manual_bbox",
            class_name=str(args.manual_class_name),
            confidence=float(args.manual_confidence),
            default_bbox=args.manual_bbox,
            persist_selection=not bool(args.manual_no_persist),
            multi_select_enabled=not bool(args.manual_single_select),
            window_name=str(args.manual_window_name),
            post_kwargs={
                "conf_threshold": 0.0,
                "class_whitelist": None,
                "top_k": None,
                "add_center": True,
            },
        )
    else:
        detector = create_detector(args.detector)

    if args.class_name:
        class_names = args.class_name
    elif args.detector == "manual_bbox":
        class_names = [str(args.manual_class_name)]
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
    )

    last_print_ts = 0.0
    last_tf_warn_ts = 0.0
    last_tmat_base_cam = None
    if args.show:
        cv2.namedWindow("Bowl Grasp Points", cv2.WINDOW_NORMAL)

    if args.detector == "manual_bbox":
        print("manual_bbox enabled: draw ROI(s) on RGB (ENTER/SPACE confirm, ESC cancel).")
        if not bool(args.manual_single_select):
            print("Tip: you can draw multiple boxes in one round.")
        if args.show:
            print("Tip: press 'r' in visualization window to reselect bbox(es).")

    print("Running bowl left-edge grasp estimation. Press 'q' to exit.")
    while True:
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

        detections, results = estimator.detect_and_estimate(
            rgb_bgr=img_head,
            depth_mm=img_depth,
            tmat_base_cam=tmat_base_cam,
        )

        now = time.time()
        if now - last_print_ts >= max(0.05, float(args.print_interval)):
            _print_results(results)
            last_print_ts = now

        if args.show:
            vis = detector.visualize(img_head, detections)
            vis = _draw_results(
                frame_bgr=vis,
                results=results,
                tmat_base_cam=tmat_base_cam,
                camera_intrinsic=controller.camera_intrinsic,
            )
            cv2.imshow("Bowl Grasp Points", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r") and args.detector == "manual_bbox":
                raw_detector = getattr(detector, "detector", None)
                if raw_detector is not None and hasattr(raw_detector, "clear_bbox"):
                    raw_detector.clear_bbox()
                    print("manual_bbox cleared. Please draw new ROI(s).")

    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
