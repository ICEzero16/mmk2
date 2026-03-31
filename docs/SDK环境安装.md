# SDK 环境安装

1. 创建和安装MMK2-SDK环境, MMK2-SDK 软件版本：v1.1.2

```bash
推荐使用conda安装环境：

# 下载安装脚本
wget https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh

# 安装conda，按提示输入：“Enter” 或 “yes” 或 “no”
bash miniconda.sh

# 创建conda环境
conda create -n mmk2_sdk_1.1.2 python=3.12.8 && conda activate mmk2_sdk_1.1.2

# 下载mmk2_sdk_v1.1.2.tar.gz到上位机中，解压后执行，地址：https://w79rvfxw83.feishu.cn/docx/ZsmiduWmfoXJ6ixxIUNcyGTknhc#share-VqwvdDKhnoISx1xNWREcPQZ9nHe

sudo apt update
sudo apt install python3-pip
python3 -m pip install --upgrade pip -i https://mirrors.ustc.edu.cn/pypi/simple
python3 -m pip install --upgrade setuptools -i https://mirrors.ustc.edu.cn/pypi/simple
pip install matplotlib

cd airbot_py
pip install .

pushd src/airbot_py
bash grpc_generate.sh
popd

pushd src/third_party/airbot_grpc
bash generate_python.sh
pip install -e .
popd

pushd src/third_party/mmk2_types
pip install -e .
popd

pip install opencv-python -i https://pypi.tuna.tsinghua.edu.cn/simple
```

2. 下载和解压软件包并安装依赖

```bash
cd mmk2_demo
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```
