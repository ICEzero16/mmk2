from app import PhoneController
import time

if __name__ == "__main__":
    phonectl = PhoneController()
    phonectl.start_free_cook()

    phonectl.open_weight_popup()
    time.sleep(10)
    phonectl.close_weight_popup()
    
    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("净水")
    phonectl.input_by_keypad(20)
    phonectl.confirm_feed()

    # 大火慢速翻炒 1 min
    phonectl.select_power_level(1)
    phonectl.select_stir_level(1)
    time.sleep(6)

    # 大火中速翻炒 1 min
    phonectl.select_stir_level(2)
    time.sleep(6)

    # 3g 盐, 5g 油
    phonectl.select_power_level(0)
    phonectl.select_stir_level(0)


    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("净水")
    phonectl.input_by_keypad(3)
    phonectl.confirm_feed()

    phonectl.open_feed_popup()
    phonectl.clear_keypad()
    phonectl.select_material("净水")
    phonectl.input_by_keypad(5)
    phonectl.confirm_feed()

    # 大火中速翻炒 1 min
    phonectl.select_power_level(1)
    phonectl.select_stir_level(2)
    time.sleep(6)

    # 结束
    phonectl.select_stir_level(0)
    phonectl.select_power_level(0)
    phonectl.open_lid()
    phonectl.back()