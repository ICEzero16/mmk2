# cook_process.py

import time

def run_cook_process(phonectl):
    """
    执行完整烹饪流程
    """

    # =========================
    # 投料阶段
    # =========================

    # 盐水 2g
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("盐水")
    phonectl.input_by_keypad(2)
    phonectl.confirm_feed()

    # 生抽 10g
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("生抽")
    phonectl.input_by_keypad(10)
    phonectl.confirm_feed()

    # 油 10g
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("油")
    phonectl.input_by_keypad(10)
    phonectl.confirm_feed()

    # =========================
    # 中火翻炒 2 min
    # =========================
    phonectl.select_power_level(3)
    phonectl.select_stir_level(2)
    time.sleep(120)
    phonectl.select_stir_level(0)

    # =========================
    # 大火翻炒 1 min
    # =========================
    phonectl.select_power_level(4)
    phonectl.select_stir_level(3)
    time.sleep(60)

    # =========================
    # 结束
    # =========================
    phonectl.select_stir_level(0)
    phonectl.select_power_level(0)
    phonectl.open_lid()
    phonectl.back()


def run_cook_process_second(phonectl):
    """
    执行完整烹饪流程
    """

    # =========================
    # 投料阶段
    # =========================

    # 盐水 2g
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("盐水")
    phonectl.input_by_keypad(2)
    phonectl.confirm_feed()


    # 油 10g
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("油")
    phonectl.input_by_keypad(15)
    phonectl.confirm_feed()

    # =========================
    # 中火翻炒 1.5 min
    # =========================
    phonectl.select_power_level(3)
    phonectl.select_stir_level(2)
    time.sleep(90)
    phonectl.select_stir_level(0)

    # =========================
    # 大火翻炒 30s
    # =========================
    phonectl.select_power_level(4)
    phonectl.select_stir_level(3)
    time.sleep(30)

    # =========================
    # 结束
    # =========================
    phonectl.select_stir_level(0)
    phonectl.select_power_level(0)
    phonectl.open_lid()
    phonectl.back()
  

def run_cook_process_carrot(phonectl):
    """
    执行完整烹饪流程
    """

    # =========================
    # 投料阶段
    # =========================

    # 盐水 2g
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("盐水")
    phonectl.input_by_keypad(1)
    phonectl.confirm_feed()


    # 油 10g
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("油")
    phonectl.input_by_keypad(5)
    phonectl.confirm_feed()

    # # 生抽 3g
    # phonectl.open_feed_popup()
    # phonectl.clear_keypad()
    # phonectl.select_material("生抽")
    # phonectl.input_by_keypad(3)
    # phonectl.confirm_feed()

    # 净水 5g
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("净水")
    phonectl.input_by_keypad(10)
    phonectl.confirm_feed()

    # =========================
    # 中火翻炒 1 min
    # =========================
    phonectl.select_power_level(3)
    phonectl.select_stir_level(2)
    time.sleep(60)

    phonectl.select_stir_level(0)
    
    # # 油 10g
    # phonectl.open_feed_popup()
    # phonectl.clear_keypad()
    # phonectl.select_material("油")
    # phonectl.input_by_keypad(10)
    # phonectl.confirm_feed()

    # =========================
    # 大火翻炒 30s
    # =========================
    phonectl.select_power_level(4)
    phonectl.select_stir_level(3)
    time.sleep(30)

    # =========================
    # 结束
    # =========================
    phonectl.select_stir_level(0)
    phonectl.select_power_level(0)
    phonectl.open_lid()
    phonectl.back()

def run_cook_process_test(phonectl):
    """
    执行完整烹饪流程
    """
    # 净水 5g
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("净水")
    phonectl.input_by_keypad(5)
    phonectl.confirm_feed()

    # =========================
    # 中火翻炒 1 min
    # =========================
    phonectl.select_power_level(3)
    phonectl.select_stir_level(2)
    time.sleep(2)

    phonectl.select_stir_level(0)
    
    # =========================
    # 大火翻炒 60s
    # =========================
    phonectl.select_power_level(4)
    phonectl.select_stir_level(3)
    time.sleep(2)

    # =========================
    # 结束
    # =========================
    phonectl.select_stir_level(0)
    phonectl.select_power_level(0)
    phonectl.open_lid()
    phonectl.back()

def run_cook_process_three(phonectl):
    """
    执行完整烹饪流程
    """

    # =========================
    # 投料阶段
    # =========================

    phonectl.close_lid()

    # 盐水 2g
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("盐水")
    phonectl.input_by_keypad(2)
    phonectl.confirm_feed()


    # 油 10g
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("油")
    phonectl.input_by_keypad(10)
    phonectl.confirm_feed()

    # # 生抽 3g
    # phonectl.open_feed_popup()
    # phonectl.clear_keypad()
    # phonectl.select_material("生抽")
    # phonectl.input_by_keypad(5)
    # phonectl.confirm_feed()

    # # 净水 5g
    # phonectl.open_feed_popup()
    # phonectl.clear_keypad()
    # phonectl.select_material("净水")
    # phonectl.input_by_keypad(30)
    # phonectl.confirm_feed()

    # # =========================
    # # 大火翻炒 30 s
    # # =========================
    phonectl.select_power_level(4)
    phonectl.select_stir_level(3)
    time.sleep(30)

    phonectl.select_stir_level(0)
    
    # # 油 10g
    # phonectl.open_feed_popup()
    # phonectl.clear_keypad()
    # phonectl.select_material("油")
    # phonectl.input_by_keypad(10)
    # phonectl.confirm_feed()

    # =========================
    # 中火翻炒 60s
    # =========================
    phonectl.select_power_level(3)
    phonectl.select_stir_level(2)
    
    time.sleep(30)

    # =========================
    # 结束
    # =========================
    phonectl.select_stir_level(0)
    phonectl.select_power_level(0)
    # phonectl.open_lid()
    phonectl.back()

  
    