import uiautomator2 as u2
import time
import json

d = u2.connect()     # USB 连接

# print(d.info)       # 打印设备信息

class PhoneController():
    def __init__(self):
        self.d = u2.connect()
        self.power_level = 0
        self.stir_level = 0

    # def get_cur_
    def home(self):
        self.d.press("home")

    def start_app(self, app_name="com.tek.merry.kitchen"):
        self.d.app_start(app_name)

    def stop_app(self, app_name="com.tek.merry.kitchen"):
        self.d.app_stop(app_name)

    def back(self):
        self.d.press("back")
    
    def start_free_cook(self):
        self.d.press("home")
        self.stop_app()
        self.start_app()
        time.sleep(5)
        self.d.xpath('//*[@text="设备"]/..').click()
        self.d(text="自由烹饪").click()
        print("Started Free Cook Mode")
        time.sleep(2)

    def open_lid(self):
        state = self.get_lid_open_state()
        if state:
            print("[INFO] Lid is already open")
        else:
            print("[INFO] Opening Lid...")
            self.d(resourceId="com.tek.merry.kitchen:id/bl_cover").click()
            self.lid_is_open = True
            time.sleep(5)
            print("[INFO] Lid Opened")

    def close_lid(self):
        state = self.get_lid_open_state()
        if not state:
            print("[INFO] Lid is already closed")
        else:
            print("[INFO] Closing Lid...")
            self.d(resourceId="com.tek.merry.kitchen:id/bl_cover").click()
            self.lid_is_open = False
            time.sleep(5)
            print("[INFO] Lid Closed")

    def is_weight_popup(self) -> bool:
        """
        判断当前是否处于称重拟态窗口
        """
        return (
            self.d(resourceId="com.tek.merry.kitchen:id/bottomPopupContainer").exists
            and self.d(resourceId="com.tek.merry.kitchen:id/tv_weight").exists
        and self.d(text="归零").exists
    )

    def read_weight(self) -> float:
        """
        读取当前重量（g）
        """
        if not self.is_weight_popup():
            raise RuntimeError("当前不在称重窗口")

        text = self.d(resourceId="com.tek.merry.kitchen:id/tv_weight").get_text()
        try:
            return float(text)
        except ValueError:
            raise RuntimeError(f"重量解析失败: {text}")
        
    def zero_weight(self):
        """
        点击归零并确认成功
        """
        # if not self.is_weight_popup():
        #     raise RuntimeError("当前不在称重窗口，无法归零")

        print("[ACTION] 点击归零")
        self.d.xpath('//*[@text="归零"]/..').click()

        time.sleep(5)

        weight = self.read_weight()
        if weight != 0:
            print(f"归零失败，当前重量: {weight}")

        print("[OK] 已归零")
    
    def open_weight_popup(self):
        """
        打开称重拟态窗口
        """
        def has_open_lid_hint(d) -> bool:
            return d(text="已开盖，请投料").exists
        
        "先开盖"
        self.open_lid()

        if self.is_weight_popup():
            print("[INFO] 当前已在称重窗口")
            return

        print("[ACTION] 打开称重窗口")
        self.d(resourceId="com.tek.merry.kitchen:id/tv_weight", text="称重").click()

        time.sleep(3)

        if not has_open_lid_hint(self.d) and not self.is_weight_popup():
            raise RuntimeError("打开称重窗口失败")

        print("[OK] 已打开称重窗口")
    
    def close_weight_popup(self):
        """
        关闭称重拟态窗口
        """
        if not self.is_weight_popup():
            print("[INFO] 当前不在称重窗口，无需关闭")
            return

        print("[ACTION] 关闭称重窗口")
        self.d(resourceId="com.tek.merry.kitchen:id/iv_close").click()

        time.sleep(0.5)

        if self.is_weight_popup():
            raise RuntimeError("关闭称重窗口失败")

        print("[OK] 已关闭称重窗口")

    def open_feed_popup(self):
        """
        打开加料弹窗
        """

        def is_feed_popup(d) -> bool:
            return (
                d(resourceId="com.tek.merry.kitchen:id/tv_title", text="料盒加料").exists
                or d(resourceId="com.tek.merry.kitchen:id/tv_state").exists
                or d(resourceId="com.tek.merry.kitchen:id/bottomPopupContainer").exists
            )

        # 1️⃣ 先确保关盖（设备前置条件）
        self.close_lid()

        # 2️⃣ 如果已经在加料窗口，直接返回
        if is_feed_popup(self.d):
            print("[INFO] 当前已在加料窗口")
            return

        # 3️⃣ 点击“加料”入口（⚠️ 如果是点击料盒/按钮，按你真实 ID 改）
        print("[ACTION] 打开加料窗口")
        self.d(resourceId="com.tek.merry.kitchen:id/tv_material_box", text="料盒").click()
        time.sleep(1)

        # 4️⃣ 二次确认
        if not is_feed_popup(self.d):
            raise RuntimeError("打开加料窗口失败")

        print("[OK] 已打开加料窗口")

    def clear_keypad(self, max_times=10):
        """
        清空自定义数字键盘输入
        max_times: 最大删除次数，防止死循环
        """
        delete_btn = self.d(resourceId="com.tek.merry.kitchen:id/delete")
        edit = self.d(resourceId="com.tek.merry.kitchen:id/bl_edit")

        for _ in range(max_times):
            if not delete_btn.exists:
                break

            text = edit.info.get("text", "")
            if not text:
                break

            delete_btn.click()
    
    def input_by_keypad(self, number: int):
        for ch in str(number):
            self.d(resourceId=f"com.tek.merry.kitchen:id/tv_num{ch}").click()
        
        time.sleep(0.5)

    def get_current_material(self):
        rv = self.d(resourceId="com.tek.merry.kitchen:id/rv_material_box")
        items = rv.child(resourceId="com.tek.merry.kitchen:id/item")

        for item in items:
            if item.info.get("selected", False):
                # 读它里面的 TextView 文本
                name = item.child(className="android.widget.TextView").info["text"]
                return name

        return None
    

    def select_material(self, name: str):
        assert name in [
            "油", "生抽", "老抽", "盐水", "净水" 
            ], f"不支持的原料: {name}"
        rv = self.d(resourceId="com.tek.merry.kitchen:id/rv_material_box")
        items = rv.child(resourceId="com.tek.merry.kitchen:id/item")

        for item in items:
            tv = item.child(className="android.widget.TextView")
            if not tv.exists:
                continue

            if tv.info["text"] == name:
                if not item.info.get("selected", False):
                    item.click()
                    time.sleep(1)
                return True

        raise RuntimeError(f"未找到原料: {name}")
    
    def confirm_feed(self):
        print(f"[INFO] 确认投料 {self.get_current_material()}")
        
        confirm_btn = self.d(resourceId="com.tek.merry.kitchen:id/tv_sure")
        if confirm_btn.exists(timeout=3):
            confirm_btn.click()
            time.sleep(2)
        else:
            raise RuntimeError("未找到[确认]按钮")
        
        def wait_feed_finish(d, timeout=30, interval=0.5):
            """
            等待加料完成
            """
            start = time.time()

            while True:
                # 超时保护
                if time.time() - start > timeout:
                    print("❌ 加料超时")
                    return False

                # 判断“加料中...”是否还存在
                feeding = d(resourceId="com.tek.merry.kitchen:id/tv_state",
                            textContains="加料").exists

                if not feeding:
                    print("✅ 加料完成")
                    time.sleep(0.5)
                    return True

                time.sleep(interval)
            
        wait_feed_finish(self.d)

    def get_lid_open_state(self):
        # 如果按钮状态是开盖，说明盖子是关闭的
        lid = self.d(resourceId="com.tek.merry.kitchen:id/bl_cover")
        text = lid.child(className="android.widget.TextView").get_text()
        state = True if text == "关盖" else False
        return state
    
    def get_stir_state(self):
        stir = self.d(resourceId="com.tek.merry.kitchen:id/bl_stir")
        text = stir.child(className="android.widget.TextView").get_text()
        selected = stir.info.get("selected", False)
        return text, selected
        
    def get_power_state(self):
        stir = self.d(resourceId="com.tek.merry.kitchen:id/bl_power")
        text = stir.child(className="android.widget.TextView").get_text()
        selected = stir.info.get("selected", False)
        return text, selected

    def select_power_level(self, level):
        text, state = self.get_power_state()
        if not state:
            self.d(resourceId="com.tek.merry.kitchen:id/bl_power").click()
            time.sleep(0.5)
        level_map = {
            0: (50, 1657),
            1: (270, 1657),
            2: (540, 1657),
            3: (810, 1657),
            4: (1000, 1657)
        }
        if level in level_map:
            print(f"[INFO] Setting power Level to {level}...")
            x, y = level_map[level]
            self.d.click(x, y)
            self.power_level = level
            time.sleep(1)
            print(f"[INFO] Power Level set to {level}")
        else:
            raise ValueError("Level must be between 0 and 4")
    
    def select_stir_level(self, level):
        text, state = self.get_stir_state()
        if not state:
            self.d(resourceId="com.tek.merry.kitchen:id/bl_stir").click()
            time.sleep(0.5)
        level_map = {
            0: (50, 1657),
            1: (360, 1657),
            2: (810, 1657),
            3: (1000, 1657),
        }
        if level in level_map:
            print(f"[INFO] Setting Stir Level to {level}...")
            x, y = level_map[level]
            self.d.click(x, y)
            self.stir_level = level
            time.sleep(1)
            print(f"[INFO] Stir Level set to {level}")
        else:
            raise ValueError("Level must be between 0 and 4")


# 启动系统设置
# d.xpath('//*[@text="菜篮子"]/..').click()
# d.xpath('//*[@text="设备"]/..').click()
# d(text="自由烹饪").click()

# d(text="关盖").click()

# d.press("back")

# d.xpath('//*[@text="关火"]/..').click()

# (270, 1657) 第一档
# (540, 1657) 第二档
# (810, 1657) 第三档
# (1000, 1657) 第四档

if __name__ == "__main__":
    d = u2.connect()
    # d.click(1000, 1657)
    phonectl = PhoneController()
    # phonectl.open_weight_popup()
    # print(phonectl.is_weight_popup())
    # print(phonectl.read_weight())
    # phonectl.zero_weight()
    # phonectl.close_weight_popup()
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("净水")
    print(phonectl.input_by_keypad(20))
    phonectl.confirm_feed()
    exit()
    
    phonectl.start_free_cook()
    phonectl.open_lid()
    phonectl.close_lid()
    state, is_active = phonectl.get_stir_state()
    print("搅拌状态:", state, "是否选中:", is_active)

    state, is_active = phonectl.get_power_state()
    print("开火状态:", state, "是否选中:", is_active)
    phonectl.select_stir_level(1)
    phonectl.select_power_level(1)
    state, is_active = phonectl.get_stir_state()
    print("搅拌状态:", state, "是否选中:", is_active)

    phonectl.select_stir_level(0)
    phonectl.select_power_level(0)
    phonectl.back()



