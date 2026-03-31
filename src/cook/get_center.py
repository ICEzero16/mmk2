def get_center_from_bounds(bounds_str):
    """
    输入 bounds 字符串 '[x1,y1][x2,y2]'，返回矩形中心坐标 (x_center, y_center)
    """
    try:
        # 去掉中括号并分割
        parts = bounds_str.replace('[','').split(']')
        x1, y1 = map(int, parts[0].split(','))
        x2, y2 = map(int, parts[1].split(','))
        # 计算中心坐标
        x_center = (x1 + x2) // 2
        y_center = (y1 + y2) // 2
        return x_center, y_center
    except Exception as e:
        print(f"解析 bounds 出错: {e}")
        return None

# 示例
bounds = "[407,1790][673,2043]"
center = get_center_from_bounds(bounds)
print("点击坐标:", center)  # 输出 (540, 1657)  [407,1790][673,2043]
