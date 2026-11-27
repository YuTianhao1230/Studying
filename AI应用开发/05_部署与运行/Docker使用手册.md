# Docker使用手册

## 知识点解析

### 概述

Docker 用镜像描述应用的文件系统和启动环境，用容器运行应用进程。宿主机先安装 Docker Engine；需要 GPU 时，再准备宿主机 NVIDIA 驱动和 NVIDIA Container Toolkit。镜像中的 Python、系统库和 CUDA runtime 需要与框架及宿主机驱动兼容，不能认为 Ubuntu 或 CUDA 版本不影响项目运行。

### 镜像、容器、数据与网络

镜像是可复用的运行环境，容器是基于镜像创建的进程实例。容器共享宿主机内核，不等同于完整虚拟机。可写层保存容器内的修改，删除容器会删除这一层；数据库和用户文件应放在命名卷或明确挂载的目录中。

```bash
docker pull python:3.12-slim
docker run --rm python:3.12-slim python --version
docker ps
docker ps -a
docker logs <容器名>
docker exec -it <容器名> sh
docker stop <容器名>
```

`docker pull` 下载镜像；`docker run` 创建并启动新容器；`docker start` 启动已有容器；`docker exec` 在运行中的容器执行额外命令。`--rm` 会在退出后删除容器，适合临时实验。应用部署应记录镜像版本，必要时固定 digest，不能仅用可变化的标签保证环境复现。

```bash
docker volume create app-data
docker run -d --name ai-app \
  -p 127.0.0.1:8000:8000 \
  -v app-data:/app/data \
  --env-file .env \
  <应用镜像>
```

这是参数形状示例：需用实际镜像及启动命令替换 `<应用镜像>`。`-p` 左侧是宿主机地址与端口，右侧是容器端口；服务在容器内通常监听 `0.0.0.0`，宿主机发布范围由 `-p` 决定。`-v` 保存应用数据；`.env` 提供运行配置，其内容不写入镜像或知识卡片。开发挂载代码、生产使用固定镜像，两者的复现方式不同。

以下 CUDA、Conda、PyTorch 和编辑器步骤属于可选环境配置，沿用旧笔记中的示例版本，不是运行 Docker 的必经步骤。

### 下载CUDA
旧示例采用 Ubuntu 20.04 与 CUDA 11.3。使用前按操作系统、驱动、框架和 GPU 支持矩阵检查兼容性：
https://developer.nvidia.com/cuda-11.3.0-download-archive?target_os=Linux&target_arch=x86_64&Distribution=Ubuntu&target_version=20.04&target_type=runfile_local
![image](https://github.com/user-attachments/assets/b3123201-44dd-404a-823d-c99fa3621596)

```bash
export PATH="$PATH:/usr/local/cuda-11.3/bin"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/local/cuda-11.3/lib64"
```

这些变量只在相应目录真实存在时使用。容器访问 GPU 依赖宿主机驱动与 Container Toolkit；通常不在容器里重新安装内核驱动。仅使用带 CUDA runtime 的框架时，也不一定需要在宿主机安装完整 CUDA 编译工具链。

### 下载anaconda
这里需要先把wget下载好\
超详细Ubuntu安装Anaconda步骤+Anconda常用命令    https://blog.csdn.net/KRISNAT/article/details/124041869

### 用conda创建虚拟环境，之后只需进入环境后cd到目标文件夹即可，无需配置解释器。
conda create --name <env_name> python=<version>

### 配置pytorch环境

下面是 PyTorch 1.11 / CUDA 11.3 的旧版本组合，不作为新项目默认配置。安装时使用所选 Python 解释器，并确认 Python、CUDA 与驱动兼容：

```bash
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### 创建项目的流程

#### 选择镜像并创建容器

```bash
docker run -it --gpus all --shm-size=16g --name gpu-study <兼容的基础镜像> bash
```

`--gpus all` 请求所有可用 GPU，前提是宿主机驱动和 Container Toolkit 已配置；`--shm-size` 设置容器共享内存大小，可用于支持多进程数据加载，具体大小按负载选择。普通 Ubuntu 镜像不自动包含 CUDA 或 PyTorch；`16g` 也是示例配置，不是通用要求。

#### 用 Dockerfile 固定环境

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "-m", "app"]
```

这是 Python 应用的构建示例，需要将 `app` 替换成真实可执行模块。先复制依赖清单再复制源码，便于代码变更时复用依赖层；`requirements.txt` 应使用经过验证的版本约束。构建上下文用 `.dockerignore` 排除虚拟环境、缓存、数据库和凭证。

```bash
docker build -t ai-app:dev .
docker run --rm ai-app:dev
```

### git需要下载，使用git命令从github抓取项目（例如git clone https://github.com/VITA-Group/TransGAN.git）
git下载执行以下两行代码：\
apt update\
apt install git

### 确保 Python 和 Pip 已安装（python3 --version、pip3 --version；如果没安装就sudo apt update、sudo apt install python3 python3-pip python3-venv）

这些包名适用于 Debian/Ubuntu 示例。先检查所选镜像是否已经提供 Python，避免在已有 Python 镜像中建立另一套解释器；其他发行版使用其对应包管理器。

### 创建虚拟环境
1.cd到项目路径（例如cd TransGAN）

2.在项目路径下创建虚拟环境 python3 -m venv 环境名（例如python3 -m venv TransGAN）

3.激活虚拟环境（例如source TransGAN/bin/activate）

### 配置解释器
1.确保项目文件夹已在 VS Code 中打开： 你的 VS Code 窗口应该已经连接到你的 Linux 服务器，并且打开了你的项目文件夹。

2.打开命令面板： 按 Ctrl+Shift+P (或者 F1)。

3.搜索命令： 输入 Python: Select Interpreter 并选择这个命令。

4.选择虚拟环境： VS Code 会显示一个列表，列出它在你的服务器上检测到的所有 Python 环境。（一般在虚拟环境文件夹的bin里面的一个python文件）

### 常用指令
nvidia-smi：查看显卡情况

watch -n 1 nvidia-smi：查看实时显卡情况

top：查看 CPU、内存和进程资源情况；GPU 使用情况由 nvidia-smi 等工具查看。

ps aux | grep python：查看运行中的python程序\
pkill -9 -f eval.py：强制结束所有命令行中包含 "eval.py" 的进程。

Ctrl + C：终止当前运行的程序

conda list：查看当前环境中已安装的包

conda env list：查看所有环境

pwd：输出你当前所在的完整绝对路径

ls：：查看目录内容

ls -l：更详细的目录内容

ls -a：查看所有文件，包括隐藏文件（.开头的文件）

conda remove --name ENV_NAME --all：删除环境ENV_NAME

#修改默认配置\
conda config --set auto_activate_base false	# 默认不进入base环境\
conda config --set auto_activate_base true	# 默认进入base环境

#安装requirements的环境\
pip install -r requirements.txt

#解压（数据集）\
unzip 压缩包 -d "解压路径"

#从宿主机往docker传输文件\
docker cp <宿主机源路径> <容器名或ID>:<容器内目标路径>\
#例如docker cp ./dataset.tar gpu-study:/app/data/

### 验证与常见失败

| 现象 | 先检查 | 原因与处理 |
| --- | --- | --- |
| 容器启动后立即退出 | `docker ps -a`、`docker logs`、入口命令 | 容器由主进程维持；入口错误或主进程结束会导致退出 |
| 宿主机访问不到服务 | 进程监听地址、容器端口与 `-p` 映射 | 容器内只监听回环地址、端口不一致或未发布端口 |
| 重建后数据丢失 | 卷名称、挂载路径、数据写入位置 | 数据写入了可写层，或新容器挂载了另一份卷 |
| `torch.cuda.is_available()` 为假 | 宿主机驱动、Toolkit、`--gpus` 和框架构建 | GPU 未透传、框架不含 CUDA 或版本不兼容 |
| 多进程加载失败 | 共享内存、worker 数量和报错 | `/dev/shm` 不足或进程异常；根据证据调整配置 |

复现环境至少记录镜像标签与 digest、依赖版本、配置来源、数据卷、端口、启动命令及验证结果。容器重启不等于数据库备份，应用健康还要检查真实请求与持久化恢复。

### 一些网址
Docker Engine 安装与兼容要求：https://docs.docker.com/engine/install/

NVIDIA Container Toolkit：https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

PyTorch 官方安装选择器：https://pytorch.org/get-started/locally/

Github 生成SSH秘钥（详细教程）  https://blog.csdn.net/qq_35495339/article/details/92847819

Docker命令大全        https://www.runoob.com/docker/docker-run-command.html

Docker使用教程        https://www.cnblogs.com/zha0gongz1/p/12227485.html

vscode通过ssh连接远程服务器+免密登录（图文）  https://blog.csdn.net/savet/article/details/131683156

如何在Ubuntu 20.04安装wget命令      https://www.myfreax.com/how-to-install-wget-command-on-ubuntu-20-04/

Ubuntu20.04系统配置Pytorch环境(GPU版)      https://blog.csdn.net/m0_55127902/article/details/135677560

（已解决）vscode终端的虚拟环境显示两个环境名    https://blog.csdn.net/weixin_57253447/article/details/145852724
