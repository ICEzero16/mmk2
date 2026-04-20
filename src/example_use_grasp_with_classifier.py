#!/usr/bin/env python3

import argparse
import json
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from auto_cook_0413 import detect_target_positions_once
from classifier import create_classifier
from detector import create_detector
from grasp_bowl_left_edge import BowlLeftEdgeGraspEstimator, _project_base_point_to_pixel
from robot.mmk2_controller import MMK2Controller


def build_estimator(
    controller: MMK2Controller,
    detector_model_path: Optional[str],
    detector_conf_thres: float,
    classifier_name: str,
    classifier_model_path: Optional[str],
    classifier_candidate_labels: Optional[List[str]] = None,
) -> BowlLeftEdgeGraspEstimator:
    detector = create_detector(
        "yolo",
        model_path=detector_model_path,
        post_kwargs={
            "conf_threshold": float(detector_conf_thres),
            "class_whitelist": None,
            "top_k": None,
            "add_center": True,
        },
    )

    classifier = None
    if classifier_model_path:
        classifier_kwargs = {
            "model_path": classifier_model_path,
        }
        if classifier_name == "siglip2":
            classifier_kwargs["candidate_labels"] = classifier_candidate_labels or []

        classifier = create_classifier(
            classifier_name,
            **classifier_kwargs,
            post_kwargs={
                "conf_threshold": 0.0,
                "class_whitelist": None,
                "top_k": None,
            },
        )

    return BowlLeftEdgeGraspEstimator.from_controller(
        controller=controller,
        detector=detector,
        classifier=classifier,
        class_names=None,
    )


def _parse_str_list(text: str) -> List[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def draw_target_positions_on_frame(
    frame_bgr,
    target_positions: Dict[str, Dict[str, float]],
    tmat_base_cam,
    camera_intrinsic,
):
    vis = frame_bgr.copy()
    for idx, (name, p) in enumerate(target_positions.items()):
        if not all(k in p for k in ("X", "Y", "Z")):
            continue
        point_base = np.array([p["X"], p["Y"], p["Z"]], dtype=np.float64)
        uv = _project_base_point_to_pixel(point_base, tmat_base_cam, camera_intrinsic)
        if uv is None:
            continue
        u, v = uv
        if not (0 <= u < vis.shape[1] and 0 <= v < vis.shape[0]):
            continue

        cv2.circle(vis, (u, v), 7, (0, 0, 255), -1)
        cv2.putText(
            vis,
            f"{idx}: {name}",
            (u + 8, max(20, v - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return vis


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Example: test detect_target_positions_once from auto_cook_0413")
    parser.add_argument("--detector-model-path", type=str, default=None)
    parser.add_argument("--detector-conf-thres", type=float, default=0.55)
    parser.add_argument("--classifier-name", type=str, default="ultralytics", choices=("ultralytics", "siglip2"))
    parser.add_argument("--classifier-model-path", type=str, default=None)
    parser.add_argument(
        "--classifier-candidate-labels",
        type=str,
        default="potato,lotus root,green pepper,yellow pepper,red pepper,garlic,ginger",
        help="Comma-separated labels for zero-shot classifier (siglip2).",
    )
    parser.add_argument("--detector-class-name", type=str, required=True, help="Detector class, e.g. bowl")
    parser.add_argument(
        "--ingredients",
        type=str,
        default="",
        help="Comma-separated ingredient names. Empty means detect all (item_0,item_1...).",
    )
    parser.add_argument("--n-frames", type=int, default=5)
    parser.add_argument("--show", action="store_true", help="Show one-frame visualization and enable key control")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    controller = MMK2Controller()
    if args.classifier_name == "siglip2":
        classifier_model_path = args.classifier_model_path or "models/siglip2"
    else:
        classifier_model_path = args.classifier_model_path or "models/best_cls.pt"
    estimator = build_estimator(
        controller=controller,
        detector_model_path=args.detector_model_path,
        detector_conf_thres=args.detector_conf_thres,
        classifier_name=args.classifier_name,
        classifier_model_path=classifier_model_path,
        classifier_candidate_labels=_parse_str_list(args.classifier_candidate_labels),
    )

    ingredient_names = _parse_str_list(args.ingredients)

    target_positions = detect_target_positions_once(
        controller=controller,
        estimator=estimator,
        detector_class_name=args.detector_class_name,
        ingredient_names=(ingredient_names if ingredient_names else None),
        n_frames=args.n_frames,
        display=False,
    )

    print(json.dumps(target_positions, ensure_ascii=False, indent=2))

    if args.show:
        if not target_positions:
            print("[WARN] No valid grasp result, cannot show/grasp.")
            return

        img_head, _, _, _ = next(controller.mmk2.camera)
        if img_head is None:
            print("[WARN] Cannot visualize: camera frame is None.")
            return
        try:
            tmat_base_cam = controller.tmat_headcam2base
        except Exception as exc:
            print(f"[WARN] Cannot visualize: TF unavailable: {exc}")
            return

        vis = draw_target_positions_on_frame(
            frame_bgr=img_head,
            target_positions=target_positions,
            tmat_base_cam=tmat_base_cam,
            camera_intrinsic=controller.camera_intrinsic,
        )
        cv2.namedWindow("Grasp With Classifier", cv2.WINDOW_NORMAL)
        cv2.imshow("Grasp With Classifier", vis)
        print("Press 'g' to grasp first target, 'q' to quit.")
        preferred_order = ingredient_names if ingredient_names else list(target_positions.keys())
        first_name = None
        target_pose = None
        for name in preferred_order:
            pose = target_positions.get(name)
            if pose is not None:
                first_name = name
                target_pose = pose
                break
        if target_pose is None:
            first_name = next(iter(target_positions.keys()))
            target_pose = target_positions[first_name]
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            if key == ord("g"):
                if not isinstance(target_pose, dict) or not all(k in target_pose for k in ("X", "Y", "Z")):
                    print("[WARN] Invalid grasp point, skip grasp.")
                    continue
                arm_type = "left_arm" if float(target_pose["Y"]) > 0 else "right_arm"
                angle_deg_dict = {"x": 0.0, "y": 90.0, "z": 0.0}
                print(
                    f"[INFO] Grasping {first_name} with {arm_type}: "
                    f"X={float(target_pose['X']):.4f}, "
                    f"Y={float(target_pose['Y']):.4f}, "
                    f"Z={float(target_pose['Z']):.4f}"
                )
                controller.grasp_single_target(
                    target_pose=target_pose,
                    arm_type=arm_type,
                    angle_deg_dict=angle_deg_dict,
                    gripper_val=0.0,
                )
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
