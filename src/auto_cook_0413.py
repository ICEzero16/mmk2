import argparse
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from classifier import create_classifier
from detector import create_detector
from cook.select_recipe.rule import select_recipe_from_ingredients
from grasp_bowl_left_edge import BowlLeftEdgeGraspEstimator, _project_base_point_to_pixel
from robot.mmk2_controller import MMK2Controller


INGREDIENT_EN2ZH = {
    "potato": "土豆",
    "lotus root": "藕",
    "green pepper": "青椒",
    "yellow pepper": "黄椒",
    "red pepper": "红椒",
    "garlic": "大蒜",
    "ginger": "姜",
    "empty bowl": "空碗",
    "greenpepper": "青椒",
}
INGREDIENT_ZH2EN = {
    "土豆": "potato",
    "藕": "lotus root",
    "青椒": "green pepper",
    "黄椒": "yellow pepper",
    "红椒": "red pepper",
    "大蒜": "garlic",
    "姜": "ginger",
    "空碗": "empty bowl",
}


def _parse_str_list(text: str) -> List[str]:
    parts = [x.strip() for x in str(text).split(",") if x.strip()]
    return parts


def _parse_point3(text: str) -> List[float]:
    vals = [x.strip() for x in str(text).split(",") if x.strip()]
    if len(vals) != 3:
        raise ValueError("point must be in format: x,y,theta")
    return [float(vals[0]), float(vals[1]), float(vals[2])]


def _to_ingredient_zh(name: str) -> str:
    key = str(name).strip()
    if not key:
        return ""
    key_lower = key.lower()
    return INGREDIENT_EN2ZH.get(key_lower, key)


def _to_ingredient_en(name: str) -> str:
    key = str(name).strip()
    if not key:
        return ""
    key_lower = key.lower()
    if key in INGREDIENT_ZH2EN:
        return INGREDIENT_ZH2EN[key]
    return INGREDIENT_ZH2EN.get(key_lower, key_lower)


def _unique_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _save_steps_txt(
    output_path: str,
    detected_count: int,
    classified_items_zh: List[str],
    selected_items_zh: List[str],
    weight_results: List[Dict[str, Any]],
) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("[目标检测]\n")
        f.write(f"{int(detected_count)}\n")

        f.write("[图片分类]\n")
        f.write(", ".join(classified_items_zh) + "\n")

        f.write("[选择菜品]\n")
        f.write(", ".join(selected_items_zh) + "\n")

        f.write("[重量]\n")
        for item in weight_results:
            name = str(item.get("name", ""))
            weight = item.get("weight", 0)
            f.write(f"{name}, {weight}\n")


def _draw_detect_results_once(
    controller,
    selected_results_by_name: Dict[str, Dict[str, Any]],
) -> None:
    camera_data = next(controller.mmk2.camera)
    if camera_data is None:
        return
    img_head, _, _, _ = camera_data
    if img_head is None:
        return

    vis = img_head.copy()
    try:
        tmat_base_cam = controller.tmat_headcam2base
    except Exception:
        tmat_base_cam = None

    for ingredient_name, item in selected_results_by_name.items():
        bbox = item.get("bbox", {})
        x1 = int(bbox.get("x1", 0))
        y1 = int(bbox.get("y1", 0))
        x2 = int(bbox.get("x2", 0))
        y2 = int(bbox.get("y2", 0))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)

        label = str(item.get("class", ""))
        cls_info = item.get("classifier", {})
        top1_cls = cls_info.get("top1_class")
        top1_conf = cls_info.get("top1_confidence")
        if top1_cls is not None:
            label = str(top1_cls)
            if top1_conf is not None:
                label = f"{label} {float(top1_conf):.2f}"

        cv2.putText(
            vis,
            f"name={ingredient_name} {label}",
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        if tmat_base_cam is not None:
            p = item.get("grasp_point_base", {})
            if all(k in p for k in ("X", "Y", "Z")):
                point_base = np.array([p["X"], p["Y"], p["Z"]], dtype=np.float64)
                uv = _project_base_point_to_pixel(point_base, tmat_base_cam, controller.camera_intrinsic)
                if uv is not None:
                    u, v = uv
                    if 0 <= u < vis.shape[1] and 0 <= v < vis.shape[0]:
                        cv2.circle(vis, (u, v), 6, (0, 0, 255), -1)

    cv2.imshow("Detect Once (0413)", vis)
    cv2.waitKey(1)


def detect_target_positions_once(
    controller,
    estimator: BowlLeftEdgeGraspEstimator,
    detector_class_name: str,
    ingredient_names: Optional[List[str]] = None,
    n_frames: int = 5,
    display: bool = False,
) -> Dict[str, Dict[str, float]]:
    """
    使用 BowlLeftEdgeGraspEstimator + classifier 检测单次目标并返回 base 坐标:
    {ingredient_name: {"X": x, "Y": y, "Z": z}}
    """
    target_positions: Dict[str, Dict[str, float]] = {}
    selected_results_by_name: Dict[str, Dict[str, Any]] = {}

    if ingredient_names is None:
        raw_results = estimator.estimate_averaged_grasp_points_with_classifier(
            detector_class_name=detector_class_name,
            classifier_target_class_name=None,
            n_frames=n_frames,
            select_top_k=5,
        )
        for idx, item in enumerate(raw_results):
            p = item.get("grasp_point_base", {})
            if all(k in p for k in ("X", "Y", "Z")):
                key_name = f"item_{idx}"
                target_positions[key_name] = {
                    "X": float(p["X"]),
                    "Y": float(p["Y"]),
                    "Z": float(p["Z"]),
                }
                selected_results_by_name[key_name] = item
        if display and selected_results_by_name:
            _draw_detect_results_once(controller, selected_results_by_name)
        return target_positions

    # 按食材名逐个检测（每个食材一个碗）
    for ingredient_name in ingredient_names:
        target_cls = str(ingredient_name)
        if not target_cls:
            continue

        results = estimator.estimate_averaged_grasp_points_with_classifier(
            detector_class_name=detector_class_name,
            classifier_target_class_name=target_cls,
            n_frames=n_frames,
            select_top_k=1,
        )
        if not results:
            continue

        item = results[0]
        p = item.get("grasp_point_base", {})
        if not all(k in p for k in ("X", "Y", "Z")):
            continue

        target_positions[str(ingredient_name)] = {
            "X": float(p["X"]),
            "Y": float(p["Y"]),
            "Z": float(p["Z"]),
        }
        selected_results_by_name[str(ingredient_name)] = item

    if display and selected_results_by_name:
        _draw_detect_results_once(controller, selected_results_by_name)

    return target_positions


def bowl_to_cooker_and_back(
    controller,
    estimator: BowlLeftEdgeGraspEstimator,
    bowl_world_pose,
    ingredient_name: str,
    detector_class_name: str,
    detect_n_frames: int,
):
    arm_type = "left_arm"
    grasp_angle = {"x": 0.0, "y": 90.0, "z": 0.0}

    bowl_medium_world_y = bowl_world_pose[1] - 0.13
    bowl_medium_world_x = grasp_x

    print("BOWL WORLD POSE:", bowl_world_pose, "INGREDIENT:", ingredient_name)
    print(bowl_medium_world_x, bowl_medium_world_y)

    controller.move_to([bowl_medium_world_x, bowl_medium_world_y, 0])
    time.sleep(2)

    current_detected = detect_target_positions_once(
        controller=controller,
        estimator=estimator,
        detector_class_name=detector_class_name,
        ingredient_names=[ingredient_name],
        n_frames=detect_n_frames,
        display=False,
    )
    if ingredient_name not in current_detected:
        print(f"[WARN] 未找到食材 {ingredient_name} 的位置，跳过该食材。")
        return False
    current_bowl_pose = current_detected[ingredient_name]

    controller.grasp_single_target(
        target_pose=current_bowl_pose,
        arm_type="left_arm",
        angle_deg_dict=grasp_angle,
        gripper_val=0.01,
    )

    print("[INFO] GRASP DONE")
    controller.mmk2.set_robot_spine(-0.13)
    controller.set_head_pose(0.0, 0.0)
    controller.mmk2.back_arm(arm_type="left_arm")
    controller.move_by_base("backward", duration=1000)
    time.sleep(1)

    controller.move_to(cooker_point)

    controller.mmk2.set_robot_spine(0.08)
    controller.mmk2.pour_low()
    time.sleep(1)
    controller.mmk2.pour_rotate()
    time.sleep(3)
    controller.mmk2.back_arm(arm_type="left_arm")

    controller.move_to([bowl_medium_world_x, bowl_medium_world_y, 0])
    controller.set_head_pose(0, -1.08)

    place_pose = {
        "X": current_bowl_pose["X"] + 0.03,
        "Y": current_bowl_pose["Y"] - 0.03,
        "Z": current_bowl_pose["Z"] - 0.08,
    }
    controller.place_single_target(place_pose, arm_type, grasp_angle, gripper_val=1.0)
    controller.move_by_base("backward", duration=1000)
    time.sleep(1)
    return True


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Auto cook flow with new bowl detector/classifier pipeline.")
    parser.add_argument("--detector-model-path", type=str, default="models/best.pt")
    parser.add_argument("--detector-conf-thres", type=float, default=0.8)
    parser.add_argument("--detector-class-name", type=str, default="bowl")
    parser.add_argument("--classifier-name", type=str, default="ultralytics", choices=("ultralytics", "siglip2"))
    parser.add_argument("--classifier-model-path", type=str, default=None)
    parser.add_argument(
        "--classifier-candidate-labels",
        type=str,
        default="potato,lotus root,green pepper,yellow pepper,red pepper,garlic,ginger,empty bowl",
        help="Comma-separated labels for zero-shot classifier (siglip2).",
    )
    parser.add_argument(
        "--ingredients",
        type=str,
        default="garlic, potato, greenPepper",
        help="Comma separated ingredient list. Example: potato,garlic,pepper",
    )
    parser.add_argument(
        "--detect-n-frames", type=int, default=5
    )
    parser.add_argument("--display-detect", action="store_true")
    parser.add_argument("--table-point", type=str, default="1.2119938117168298,0.4697417770343299,0.0")
    parser.add_argument("--cooker-point", type=str, default="0.659216330943435,3.345175121951315,3.101628228026731")
    parser.add_argument("--grasp-x", type=float, default=1.2119)
    parser.add_argument("--target-dish", type=str, default="", help="Optional target dish for rule selector")
    parser.add_argument("--save-txt-dir", type=str, default="weights", help="Directory to save step summary txt")
    return parser


if __name__ == "__main__":
    args = build_argparser().parse_args()

    table_point = _parse_point3(args.table_point)
    cooker_point = _parse_point3(args.cooker_point)
    grasp_x = float(args.grasp_x)
    ingredient_names = _parse_str_list(args.ingredients)

    controller = MMK2Controller()

    detector = create_detector(
        "yolo",
        model_path=args.detector_model_path,
        post_kwargs={
            "conf_threshold": float(args.detector_conf_thres),
            "class_whitelist": None,
            "top_k": None,
            "add_center": True,
        },
    )
    classifier = None
    if args.classifier_name == "siglip2":
        classifier_model_path = args.classifier_model_path or "models/siglip2"
    else:
        classifier_model_path = args.classifier_model_path or "models/best_cls.pt"

    if classifier_model_path:
        classifier_kwargs = {
            "model_path": classifier_model_path,
        }
        if args.classifier_name == "siglip2":
            classifier_kwargs["candidate_labels"] = _parse_str_list(args.classifier_candidate_labels)

        classifier = create_classifier(
            args.classifier_name,
            **classifier_kwargs,
            post_kwargs={
                "conf_threshold": 0.0,
                "class_whitelist": None,
                "top_k": None,
            },
        )
    estimator = BowlLeftEdgeGraspEstimator.from_controller(
        controller=controller,
        detector=detector,
        classifier=classifier,
        class_names=None,
    )

    controller.mmk2.reset_start("all_arm")
    controller.set_head_pose(0, -1.08)
    controller.mmk2.set_robot_spine(0)
    time.sleep(1)

    from cook.app import PhoneController
    from cook.cook_process import run_cook_process_third

    phonectl = PhoneController()
    phonectl.start_free_cook()
    phonectl.open_lid()
    phonectl.open_weight_popup()

    controller.move_to(table_point)
    time.sleep(1)

    all_detected_results = estimator.estimate_averaged_grasp_points_with_classifier(
        detector_class_name=args.detector_class_name,
        classifier_target_class_name=None,
        n_frames=max(1, int(args.detect_n_frames)),
        select_top_k=None,
    )
    classified_items_en: List[str] = []
    for item in all_detected_results:
        cls_info = item.get("classifier", {})
        top1_class = str(cls_info.get("top1_class", "")).strip()
        if top1_class:
            classified_items_en.append(top1_class)
        else:
            classified_items_en.append("unknown")
    classified_items_zh = [_to_ingredient_zh(x) for x in classified_items_en]
    detected_count = len(classified_items_zh)

    target_dish = args.target_dish.strip() or None
    rule_result = select_recipe_from_ingredients(classified_items_zh, target_dish=target_dish)
    selected_items_zh = list(rule_result.get("selected_ingredients", []) or [])

    if not selected_items_zh:
        selected_items_zh = [_to_ingredient_zh(x) for x in ingredient_names]
    selected_items_zh = _unique_keep_order(selected_items_zh)
    selected_items_en = [_to_ingredient_en(x) for x in selected_items_zh]

    done_status_list = [0] * len(selected_items_en)
    filted_target_positions = detect_target_positions_once(
        controller=controller,
        estimator=estimator,
        detector_class_name=args.detector_class_name,
        ingredient_names=selected_items_en,
        n_frames=max(1, int(args.detect_n_frames)),
        display=bool(args.display_detect),
    )
    tmat_base2world = controller.tmat_base2world
    weight_results: List[Dict[str, Any]] = []

    for idx in range(len(selected_items_en)):
        ingredient_name_en = selected_items_en[idx]
        ingredient_name_zh = selected_items_zh[idx] if idx < len(selected_items_zh) else _to_ingredient_zh(ingredient_name_en)
        current_target_position = filted_target_positions.get(ingredient_name_en, None)

        if current_target_position is None:
            print(f"[WARN] 初次检测未找到食材 {ingredient_name_zh}，跳过该食材。")
            continue

        current_target_world_position = (
            tmat_base2world
            @ np.array(
                [
                    current_target_position["X"],
                    current_target_position["Y"],
                    current_target_position["Z"],
                    1.0,
                ]
            )
        )[:3]

        print(f"找到食材 {ingredient_name_zh} 的碗")

        success = bowl_to_cooker_and_back(
            controller=controller,
            estimator=estimator,
            bowl_world_pose=current_target_world_position,
            ingredient_name=ingredient_name_en,
            detector_class_name=args.detector_class_name,
            detect_n_frames=max(1, int(args.detect_n_frames)),
        )
        if not success:
            continue

        done_status_list[idx] = 1
        try:
            weight = float(phonectl.read_weight())
            print(f"{ingredient_name_zh} 重量: {weight} g")
        except Exception as e:
            print(f"读取 {ingredient_name_zh} 重量失败: {e}")
            weight = 0.0

        weight_results.append({"name": ingredient_name_zh, "weight": weight})

        try:
            phonectl.zero_weight()
        except Exception as e:
            print(f"归零失败: {e}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = args.save_txt_dir
    if not os.path.isabs(save_dir):
        save_dir = os.path.join(base_dir, save_dir)
    os.makedirs(save_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_txt_path = os.path.join(save_dir, f"cook_steps_{timestamp}.txt")
    _save_steps_txt(
        output_path=save_txt_path,
        detected_count=detected_count,
        classified_items_zh=classified_items_zh,
        selected_items_zh=selected_items_zh,
        weight_results=weight_results,
    )
    print(f"[INFO] 流程记录已保存到: {save_txt_path}")


    # controller.move_by_base("backward", duration=2000)
    # time.sleep(2)
    # controller.mmk2.reset_stop()
    phonectl.close_weight_popup()
