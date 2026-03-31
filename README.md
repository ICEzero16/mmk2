# MMK2 仓库代码说明

> 本代码仓库
>  - 硬件上中科深谷 VSTC-JSZN-01 机器人
>  - 软件上基于 MMK2 机器人的 SDK，需要先安装 MMK2-SDK 环境，MMK2-SDK 软件版本为 v1.1.2

## 使用文档

使用前，需要进行以下准备
- 相机内参标定，具体步骤见 [相机内参标定](docs/相机标定.md)。
- SDK 环境安装，具体步骤见 [SDK 环境安装](docs/SDK环境安装.md)
- 环境依赖安装，使用 `requirements.txt`

特别的，本仓库大多数功能启用 GUI，只有在 mmk2_controller.py 下有一个基于命令行的基础演示功能不需要 GUI。一般情况下需要使用 XServer 以及转发。

其他资料可以参考
- Aruco 码下载：<https://chev.me/arucogen/>
- [深度标定文件.pdf](./docs/深度标定文件.pdf)


## 逻辑结构

按照底层到高层的逻辑结构，分为以下几个部分：

mmk2-sdk -> mmk2_robot -> mmk2_controller -> mmk2_gui

特别的，还有 Docker 来获取 ROS2 Topic 信息。

## 运行示例
