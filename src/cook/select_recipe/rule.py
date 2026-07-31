from __future__ import annotations

from typing import Dict, List, Optional


class DishIngredientSelector:
    def __init__(self) -> None:
        self.recipe_templates: Dict[str, Dict[str, List[str]]] = {
            "PepperPotato": {
                "main": ["potato"],
                "pepper": ["yellowpepper", "greenpepper", "redpepper"],
                "aromatic": ["scallion", "garlic", "ginger"], #!
            },
            "PepperLotus": {
                "main": ["lotusroot"],
                "pepper": ["redpepper", "yellowpepper", "greenpepper"],
                "aromatic": ["garlic", "ginger"],
            },
            "GreenGarlicCarrot": {
                "main": ["carrot"],
                "aromatic": ["greengarlic"],
            },
            "ThreeDelicacies": {
                "main": ["potato"],
                "pepper" : ["greenpepper"],
                "eggplant" : ["eggplant"],
                "aromatic": ["garlic", "ginger"],
            },
            "Salad": {
                "broccoli": ["broccoli"],
                "purplecabbage": ["purplecabbage"],
                "cucumber": ["cucumber"],
                "lettuce": ["lettuce"],

            },
            "Broccoli" : {
                "main": ["broccoli"],
                "aromatic": ["garlic", "ginger"],
            },
            "MushroomGreens" : {
                "main" : ["mushroom"],
                "greens" : ["shanghaiqing", "lettuce"],
                "aromatic": ["driedchili", "garlic", "ginger"],
            },
            "GarlicGreens": {
                "greens": ["lettuce", "cabbage", "spinach"],
                "aromatic": ["garlic", "ginger"],
            },
            "MushroomsYam": {
                "mushroom" : ["muer"],
                "yam" : ["yam"],
                "pepper" : ["redpepper", "yellowpepper", "greenpepper"],
                "aromatic" : ["garlic", "ginger"],
            },
            "CeleryTofu": {
                "celery" : ["celery"],
                "tofu" : ["tofu"],
                "aromatic" : ["ginger"]
            },
            "CucumberHam": {
                "cucumber" : ["cucumber"],
                "ham" : ["hamsausage"],
                "aromatic" : ["driedchili", "garlic"]
            }
        }
        self.required_roles: Dict[str, List[str]] = {
            "PepperPotato": ["main", "pepper"],
            "PepperLotus": ["main", "pepper"],
            "GreenGarlicCarrot": ["main", "aromatic"],
            "ThreeDelicacies": ["main", "pepper", "eggplant"],
            "Salad": ["broccoli", "purplecabbage", "cucumber", "lettuce"],
            "Broccoli": ["main"],
            "MushroomGreens": ["main", "greens"],
            "GarlicGreens": ["greens", "aromatic"],
            "MushroomsYam" : ["mushroom", "yam", "pepper"],
            "CeleryTofu": ["celery", "tofu"],
            "CucumberHam":["cucumber", "ham"]
        }
        self.optional_roles: Dict[str, List[str]] = {
            "PepperPotato": ["aromatic"],
            "PepperLotus": ["aromatic"],
            "ThreeDelicacies": ["aromatic"],
            "Broccoli": ["aromatic"],
            "MushroomGreens": ["aromatic"],
            "MushroomsYam" : ["aromatic"],
            "CeleryTofu": ["aromatic"],
            "CucumberHam":["aromatic"]     
        }

    def select(self, observed: List[str], target_dish: str) -> List[str]:
        if target_dish not in self.recipe_templates:
            raise ValueError(f"暂不支持菜品: {target_dish}")

        observed_unique = self._unique_keep_order(observed)
        template = self.recipe_templates[target_dish]
        result: List[str] = []

        for role in self.required_roles.get(target_dish, []):
            chosen = self._pick_first_available(observed_unique, template.get(role, []))
            if chosen is None:
                return result
            result.append(chosen)

        for role in self.optional_roles.get(target_dish, []):
            chosen = self._pick_first_available(observed_unique, template.get(role, []))
            if chosen is not None and chosen not in result:
                result.append(chosen)

        return result

    def recommend(self, observed: List[str]) -> Dict:
        observed_unique = self._unique_keep_order(observed)
        best: Optional[Dict] = None

        for dish in self.recipe_templates.keys():
            selected = self.select(observed_unique, dish)
            required_total = len(self.required_roles.get(dish, []))
            required_filled = self._count_required_filled(dish, selected)

            candidate = {
                "selected_dish": dish if required_filled == required_total and required_total > 0 else None,
                "selected_ingredients": selected,
                "required_roles_filled": required_filled,
                "required_roles_total": required_total,
                "can_make": bool(required_filled == required_total and required_total > 0),
                "observed": observed_unique,
            }

            if best is None:
                best = candidate
                continue
            if candidate["required_roles_filled"] > best["required_roles_filled"]:
                best = candidate
            elif (
                candidate["required_roles_filled"] == best["required_roles_filled"]
                and len(candidate["selected_ingredients"]) > len(best["selected_ingredients"])
            ):
                best = candidate

        if best is None:
            return {
                "selected_dish": None,
                "selected_ingredients": [],
                "required_roles_filled": 0,
                "required_roles_total": 0,
                "can_make": False,
                "observed": observed_unique,
            }
        return best

    def run(self, observed: List[str], target_dish: Optional[str] = None) -> Dict:
        if target_dish:
            selected = self.select(observed, target_dish)
            required_total = len(self.required_roles.get(target_dish, []))
            required_filled = self._count_required_filled(target_dish, selected)
            return {
                "selected_dish": target_dish,
                "selected_ingredients": selected,
                "required_roles_filled": required_filled,
                "required_roles_total": required_total,
                "can_make": bool(required_filled == required_total and required_total > 0),
                "observed": self._unique_keep_order(observed),
            }
        return self.recommend(observed)

    def _count_required_filled(self, dish: str, selected: List[str]) -> int:
        template = self.recipe_templates[dish]
        selected_set = set(selected)
        cnt = 0
        for role in self.required_roles.get(dish, []):
            role_candidates = template.get(role, [])
            if any(x in selected_set for x in role_candidates):
                cnt += 1
        return cnt

    @staticmethod
    def _unique_keep_order(items: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for x in items:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    @staticmethod
    def _pick_first_available(observed: List[str], candidates: List[str]) -> Optional[str]:
        for item in candidates:
            if item in observed:
                return item
        return None


def select_recipe_from_ingredients(observed: List[str], target_dish: Optional[str] = None) -> Dict:
    selector = DishIngredientSelector()
    return selector.run(observed, target_dish=target_dish)
