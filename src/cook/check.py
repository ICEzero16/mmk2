import xml.etree.ElementTree as ET

def parse_ui_xml(file_path):
    """
    解析 XML，返回每个节点的路径及属性字典
    """
    tree = ET.parse(file_path)
    root = tree.getroot()
    nodes = {}

    def traverse(node, path=""):
        node_class = node.attrib.get("class", "")
        node_id = node.attrib.get("resource-id", "")
        node_text = node.attrib.get("text", "")
        # 构造节点路径
        node_path = f"{path}/{node_class}[id={node_id}][text={node_text}]"
        nodes[node_path] = node.attrib
        for i, child in enumerate(node):
            traverse(child, node_path + f"/child{i}")

    traverse(root)
    return nodes

def compare_ui(pre_file, post_file):
    """
    返回点击前为 None、点击后出现的节点字典
    """
    pre_nodes = parse_ui_xml(pre_file)
    post_nodes = parse_ui_xml(post_file)

    new_nodes = {}
    for key, post_attr in post_nodes.items():
        if key not in pre_nodes:
            new_nodes[key] = post_attr  # 点击前不存在，点击后出现

    return new_nodes

if __name__ == "__main__":
    pre_dump = "pre_click.xml"    # 点击前 XML
    post_dump = "post_click.xml"  # 点击后 XML

    new_nodes = compare_ui(pre_dump, post_dump)

    print(f"发现 {len(new_nodes)} 个新出现的节点：\n")
    for path, attr in new_nodes.items():
        print(f"节点路径: {path}")
        print(f"属性: {attr}")
        print("-" * 50)
