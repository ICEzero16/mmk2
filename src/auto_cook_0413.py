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


def _parse_str_list(text: str) -> List[str]:
    parts = [x.strip() for x in str(text).split(",") if x.strip()]
    return parts


def _parse_point3(text: str) -> List[float]:
    vals = [x.strip() for x in str(text).split(",") if x.strip()]
    if len(vals) != 3:
        raise ValueError("point must be in format: x,y,theta")
    return [float(vals[0]), float(vals[1]), float(vals[2])]


def _unique_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _normalize_ingredient_name(name: str) -> str:
    # 统一名称用于匹配：去掉所有空白并转小写
    return "".join(str(name).split()).lower()


def _has_prototype_feature_files(dir_path: str, base_dir: str) -> bool:
    candidates: List[str] = []
    if dir_path:
        candidates.append(dir_path)
        if not os.path.isabs(dir_path):
            candidates.append(os.path.join(base_dir, dir_path))

    seen = set()
    for path in candidates:
        abs_path = os.path.abspath(path)
        if abs_path in seen:
            continue
        seen.add(abs_path)
        if not os.path.isdir(abs_path):
            continue
        for name in os.listdir(abs_path):
            if name.lower().endswith(".npz"):
                return True
    return False


def _save_steps_txt(
    output_path: str,
    detected_count: int,
    classified_items_en: List[str],
    selected_items_en: List[str],
    weight_results: List[Dict[str, Any]],
    unable_to_make: bool = False,
) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("[目标检测]\n")
        f.write(f"{int(detected_count)}\n")

        f.write("[图片分类]\n")
        f.write(", ".join(classified_items_en) + "\n")
        if unable_to_make:
            f.write("无法制作, 1\n")

        f.write("[选择菜品]\n")
        f.write(", ".join(selected_items_en) + "\n")

        f.write("[重量]\n")
        weight_map: Dict[str, Any] = {}
        for item in weight_results:
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            weight_map[name] = item.get("weight", 0)

        # 如果 weights 为空，按选中食材全部补 0；如果部分缺失，也补 0。
        for name in selected_items_en:
            weight = weight_map.get(str(name).strip(), 0)
            f.write(f"{name}, {weight}\n")


def _append_steps_txt(
    output_path: str,
    section: str,
    lines: List[str],
) -> None:
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(f"[{section}]\n")
        for line in lines:
            f.write(f"{line}\n")
        f.write("\n")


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
        target_cls_norm = _normalize_ingredient_name(str(ingredient_name))
        if not target_cls_norm:
            continue

        # 不在 estimator 内按类名过滤，避免 "greenPepper/green pepper" 这种命名差异导致漏检。
        results = estimator.estimate_averaged_grasp_points_with_classifier(
            detector_class_name=detector_class_name,
            classifier_target_class_name=None,
            n_frames=n_frames,
            select_top_k=None,
        )
        if not results:
            continue

        matched_results: List[Dict[str, Any]] = []
        for cur_item in results:
            cls_info = cur_item.get("classifier", {}) or {}
            top1_class = _normalize_ingredient_name(str(cls_info.get("top1_class", "")))
            if top1_class == target_cls_norm:
                matched_results.append(cur_item)
        if not matched_results:
            continue

        item = max(
            matched_results,
            key=lambda x: (
                float((x.get("classifier", {}) or {}).get("selector_score", 0.0)),
                float((x.get("classifier", {}) or {}).get("top1_confidence", 0.0)),
                float(x.get("confidence", 0.0)),
            ),
        )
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


def select_target_positions_from_detected_results(
    controller,
    detected_results: List[Dict[str, Any]],
    ingredient_names: List[str],
    display: bool = False,
) -> Dict[str, Dict[str, float]]:
    """
    从已检测结果中按食材名筛选目标 base 坐标，避免重复检测。
    若同名候选有多个，优先选择 classifier.selector_score 更高的。
    """
    target_positions: Dict[str, Dict[str, float]] = {}
    selected_results_by_name: Dict[str, Dict[str, Any]] = {}

    if not detected_results or not ingredient_names:
        return target_positions

    for ingredient_name in ingredient_names:
        target_cls = _normalize_ingredient_name(str(ingredient_name))
        if not target_cls:
            continue

        candidates: List[Dict[str, Any]] = []
        for item in detected_results:
            cls_info = item.get("classifier", {}) or {}
            top1_class = _normalize_ingredient_name(str(cls_info.get("top1_class", "")))
            if top1_class == target_cls:
                candidates.append(item)

        if not candidates:
            continue

        best_item = max(
            candidates,
            key=lambda x: (
                float((x.get("classifier", {}) or {}).get("selector_score", 0.0)),
                float((x.get("classifier", {}) or {}).get("top1_confidence", 0.0)),
                float(x.get("confidence", 0.0)),
            ),
        )

        p = best_item.get("grasp_point_base", {})
        if not all(k in p for k in ("X", "Y", "Z")):
            continue

        target_positions[str(ingredient_name)] = {
            "X": float(p["X"]),
            "Y": float(p["Y"]),
            "Z": float(p["Z"]),
        }
        selected_results_by_name[str(ingredient_name)] = best_item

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

    bowl_medium_world_y = bowl_world_pose[1] - 0.4
    # bowl_medium_world_x = grasp_x
    bowl_medium_world_x = bowl_world_pose[0]

    print("BOWL WORLD POSE:", bowl_world_pose, "INGREDIENT:", ingredient_name)
    print(bowl_medium_world_x, bowl_medium_world_y)

    controller.move_to([bowl_medium_world_x, bowl_medium_world_y, 1.57])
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
    controller.mmk2.set_robot_spine(-0.1)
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
    controller.move_by_base("backward", duration=1000)
    time.sleep(1)

    controller.move_to([bowl_medium_world_x, bowl_medium_world_y, 1.57]) ## 必须基于抓取的实际角度来调整（暂时是面朝桌子的角度）
    controller.set_head_pose(0, -1.08)

    place_pose = {
        "X": current_bowl_pose["X"] + 0.03,
        "Y": current_bowl_pose["Y"] - 0.00,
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
        default="potatostrips,lotusroot,greenpepper,yellowpepper,garlic,redpepper",
        help="Comma-separated labels for zero-shot classifier (siglip2).",
    )
    parser.add_argument(
        "--siglip-prototype",
        action="store_true",
        help="Enable SigLIP prototype few-shot mode using features from --siglip-prototype-dir.",
    )
    parser.add_argument(
        "--siglip-prototype-dir",
        type=str,
        default="models/siglip_features",
        help="Directory of prototype npz features (one file per class).",
    )
    parser.add_argument(
        "--ingredients",
        type=str,
        default="garlic, potatostrips, greenpepper",
        help="Comma separated ingredient list. Example: potatostrips,garlic,pepper",
    )
    parser.add_argument(
        "--detect-n-frames", type=int, default=3
    )
    parser.add_argument("--display-detect", action="store_true")
    parser.add_argument("--table-point", type=str, default="0.42801621936358913, 0.11383477869753995, 1.5735453152802443")
    parser.add_argument("--cooker-point", type=str, default="0.3546550511792646, -0.16139907866465208, -1.6362800603738403")
    parser.add_argument("--grasp-x", type=float, default=0.0)
    parser.add_argument("--target-dish", type=str, default="", help="Optional target dish for rule selector")
    parser.add_argument("--save-txt-dir", type=str, default="weights", help="Directory to save step summary txt")
    return parser


if __name__ == "__main__":
    args = build_argparser().parse_args()

    table_point = _parse_point3(args.table_point)
    cooker_point = _parse_point3(args.cooker_point)
    grasp_x = float(args.grasp_x)
    ingredient_names = [_normalize_ingredient_name(x) for x in _parse_str_list(args.ingredients)]

    base_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = args.save_txt_dir
    if not os.path.isabs(save_dir):
        save_dir = os.path.join(base_dir, save_dir)
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_txt_path = os.path.join(save_dir, f"cook_steps_{timestamp}.txt")
    with open(save_txt_path, "w", encoding="utf-8") as f:
        f.write(f"[开始时间]\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    _append_steps_txt(
        save_txt_path,
        "参数",
        [
            f"detector_model_path={args.detector_model_path}",
            f"classifier_name={args.classifier_name}",
            f"classifier_model_path={args.classifier_model_path}",
            f"target_dish={args.target_dish}",
            f"detect_n_frames={args.detect_n_frames}",
            f"ingredients={', '.join(ingredient_names)}",
        ],
    )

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
            has_proto_features = _has_prototype_feature_files(args.siglip_prototype_dir, base_dir=base_dir)
            use_prototype = bool(has_proto_features)
            classifier_kwargs["prototype"] = use_prototype
            classifier_kwargs["prototype_dir"] = args.siglip_prototype_dir
            mode_name = "fewshot_prototype" if use_prototype else "zeroshot"
            print(f"[INFO] SigLIP mode: {mode_name} (prototype_dir={args.siglip_prototype_dir})")
            _append_steps_txt(
                save_txt_path,
                "分类模式",
                [
                    f"siglip_mode={mode_name}",
                    f"prototype_dir={args.siglip_prototype_dir}",
                    f"prototype_npz_found={int(has_proto_features)}",
                ],
            )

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

    # from cook.app import PhoneController
    # from cook.cook_process import run_cook_process_three

    # phonectl = PhoneController()
    # phonectl.start_free_cook()
    # phonectl.open_lid()
    # phonectl.open_weight_popup()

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
            classified_items_en.append(_normalize_ingredient_name(top1_class))
        else:
            classified_items_en.append("unknown")
    detected_count = len(classified_items_en)
    _append_steps_txt(
        save_txt_path,
        "目标检测与分类",
        [
            f"detected_count={detected_count}",
            f"classified_items={', '.join(classified_items_en) if classified_items_en else '(empty)'}",
        ],
    )

    target_dish = args.target_dish.strip() or None
    rule_result = select_recipe_from_ingredients(classified_items_en, target_dish=target_dish)
    selected_items_en = list(rule_result.get("selected_ingredients", []) or [])
    required_roles_filled = int(rule_result.get("required_roles_filled", 0))
    required_roles_total = int(rule_result.get("required_roles_total", 0))
    unable_to_make = bool(required_roles_total > required_roles_filled)

    selected_items_en = _unique_keep_order([_normalize_ingredient_name(x) for x in selected_items_en])
    _append_steps_txt(
        save_txt_path,
        "菜品选择",
        [
            f"selected_items={', '.join(selected_items_en) if selected_items_en else '(empty)'}",
            f"required_roles_filled={required_roles_filled}",
            f"required_roles_total={required_roles_total}",
            f"unable_to_make={int(unable_to_make)}",
        ],
    )
    if unable_to_make:
        _append_steps_txt(
            save_txt_path,
            "流程结束",
            [
                "exit_reason=insufficient_ingredients",
                f"required_roles_filled={required_roles_filled}",
                f"required_roles_total={required_roles_total}",
                f"end_time={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            ],
        )
        print("[WARN] 食材数量/类型不满足菜谱要求，流程直接退出。")
        print(f"[INFO] 流程记录已保存到: {save_txt_path}")
        raise SystemExit(1)

    done_status_list = [0] * len(selected_items_en)
    filted_target_positions = select_target_positions_from_detected_results(
        controller=controller,
        detected_results=all_detected_results,
        ingredient_names=selected_items_en,
        display=bool(args.display_detect),
    )
    found_items = [name for name in selected_items_en if name in filted_target_positions]
    missing_items = [name for name in selected_items_en if name not in filted_target_positions]
    _append_steps_txt(
        save_txt_path,
        "初次目标筛选",
        [
            f"found={', '.join(found_items) if found_items else '(none)'}",
            f"missing={', '.join(missing_items) if missing_items else '(none)'}",
        ],
    )
    tmat_base2world = controller.tmat_base2world
    weight_results: List[Dict[str, Any]] = []

    for idx in range(len(selected_items_en)):
        ingredient_name_en = selected_items_en[idx]
        current_target_position = filted_target_positions.get(ingredient_name_en, None)

        if current_target_position is None:
            print(f"[WARN] 初次检测未找到食材 {ingredient_name_en}，跳过该食材。")
            _append_steps_txt(
                save_txt_path,
                f"食材步骤-{ingredient_name_en}",
                ["status=skip_no_target"],
            )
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

        print(f"找到食材 {ingredient_name_en} 的碗")

        success = bowl_to_cooker_and_back(
            controller=controller,
            estimator=estimator,
            bowl_world_pose=current_target_world_position,
            ingredient_name=ingredient_name_en,
            detector_class_name=args.detector_class_name,
            detect_n_frames=max(1, int(args.detect_n_frames)),
        )
        if not success:
            _append_steps_txt(
                save_txt_path,
                f"食材步骤-{ingredient_name_en}",
                ["status=grasp_or_place_failed"],
            )
            continue

        done_status_list[idx] = 1
        weight_results.append({"name": ingredient_name_en, "weight": 0})
        weight = -1
        # try:
        #     time.sleep(3)
        #     weight = float(phonectl.read_weight())
        #     print(f"{ingredient_name_en} 重量: {weight} g")
        # except Exception as e:
        #     print(f"读取 {ingredient_name_en} 重量失败: {e}")
        #     weight = 0.0

        # weight_results[-1]["weight"] = weight
        # print("Weight result updated:", weight_results[-1])

        _append_steps_txt(
            save_txt_path,
            f"食材步骤-{ingredient_name_en}",
            [
                "status=done",
                f"target_base=({current_target_position['X']:.4f}, {current_target_position['Y']:.4f}, {current_target_position['Z']:.4f})",
                f"weight={weight}",
            ],
        )
        # try:
        #     phonectl.zero_weight()
        # except Exception as e:
        #     print(f"归零失败: {e}")

    print("NAMES: ", [x.get("name") for x in weight_results], "WEIGHTS: ", [x.get("weight") for x in weight_results])
    _append_steps_txt(
        save_txt_path,
        "重量",
        [f"{name}, {next((x.get('weight', 0) for x in weight_results if x.get('name') == name), 0)}" for name in selected_items_en],
    )
    _append_steps_txt(
        save_txt_path,
        "流程结束",
        [
            f"done_count={sum(done_status_list)}",
            f"total_selected={len(selected_items_en)}",
            f"end_time={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        ],
    )
    print(f"[INFO] 流程记录已保存到: {save_txt_path}")


    # controller.move_by_base("backward", duration=1000)
    # time.sleep(1)
    # controller.mmk2.reset_stop()
    # phonectl.close_weight_popup()
    # run_cook_process_three(phonectl)
