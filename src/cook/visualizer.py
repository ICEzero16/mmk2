class Visualizer:
    def __init__(self, controller: PhoneController):
        self.ctrl = controller

    def show(self):
        d = self.ctrl.d

        print("\n" + "=" * 40)

        # ① 加料窗口
        if d(resourceId="com.tek.merry.kitchen:id/tv_title", text="料盒加料").exists:
            print("[STEP] 加料窗口")

            material = self.ctrl.get_current_material()
            if material:
                print(f"[STATE] 当前原料: {material}")

            if d(resourceId="com.tek.merry.kitchen:id/tv_state").exists:
                state = d(resourceId="com.tek.merry.kitchen:id/tv_state").get_text()
                print(f"[STATE] 加料状态: {state}")

            print("=" * 40)
            return

        # ② 称重窗口
        if self.ctrl.is_weight_popup():
            print("[STEP] 称重窗口")
            try:
                weight = self.ctrl.read_weight()
                print(f"[STATE] 当前重量: {weight} g")
            except Exception as e:
                print(f"[WARN] 重量读取失败: {e}")

            print("=" * 40)
            return

        # ③ 开盖提示（中间态）
        if d(text="已开盖，请投料").exists:
            print("[STEP] 等待投料（开盖状态）")
            print("=" * 40)
            return

        # ④ 兜底
        print("[STEP] 空闲 / 主界面")
        print("=" * 40)