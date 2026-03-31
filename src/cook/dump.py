import uiautomator2 as u2

d = u2.connect()  # 连接设备

# 保存 UI 层级为 XML 文件
xml_str = d.dump_hierarchy()  # 返回 XML 字符串
with open(r"C:\Users\29148\Desktop\current.xml", "w", encoding="utf-8") as f:
    f.write(xml_str)