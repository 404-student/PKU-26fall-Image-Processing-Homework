<!-- ══════════════════════ 顶部横幅 ══════════════════════ -->

<div align="center">
  <img src="assets/banner.svg" alt="PKU 2026 Fall Image Processing Homework" width="100%" />
</div>

<div align="center">
  <p>
    <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" />
    <img alt="PyTorch 2.12" src="https://img.shields.io/badge/PyTorch-2.12-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
    <img alt="Gradio 6.30" src="https://img.shields.io/badge/Gradio-6.30-FF7C00?style=for-the-badge&logo=gradio&logoColor=white" />
    <img alt="CPU Ready" src="https://img.shields.io/badge/CPU-Ready-22c55e?style=for-the-badge&logo=intel&logoColor=white" />
    <img alt="Platform" src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-0078D6?style=for-the-badge&logo=linux&logoColor=white" />
  </p>
  <p>
    <a href="#-功能">✨ 功能</a> ·
    <a href="#-环境配置">⚙️ 环境配置</a> ·
    <a href="#-启动">🚀 启动</a> ·
    <a href="#-界面使用">🖥️ 界面使用</a> ·
    <a href="#-文件与权重">📁 文件与权重</a> ·
    <a href="#-参考实现与资料">📚 参考资料</a>
  </p>
</div>

> 本仓库来自北京大学 2026 年秋季《图像处理》课程的五次作业，实现了多种图像处理算法及交互演示。仓库包括核心代码和运行所需的已训练权重，开箱即用，无需重新训练模型。

## ✨ 功能

| 作业 | 功能 | 具体细节 |
| --- | --- | --- |
| HW1 | 色相、自然饱和度、明度、亮度和对比度调整 | 调整 RGB 图像的 HSL 值，获得调整后的各通道输出和总输出，并对比手写方式和 OpenCV 的差别 |
| HW2 | 人脸生成与编辑 | DCGAN 根据随机种子生成 64×64 图像，并且可以通过人工选择正负样本，实现属性编辑 |
| HW3 | 图像超分辨率 | 使用预训练 Real-CUGAN 与自行训练的 EDSR，支持 2 倍、3 倍放大 |
| HW4 | 图像去噪 | 使用自行训练的 IDF 模型实现任意噪声的图像去噪。附高斯噪声、椒盐噪声、均匀噪声和 JPEG 压缩工具 |
| HW5 | 低光照增强 | 使用基础卷积自编码器 BasicAE 和参考 Zero-DCE 设计的曲线增强模型，实现低光照图像增强 |

## ⚙️ 环境配置

推荐使用 **64 位 Python 3.11** 和独立环境。只需要 CPU 就可以运行全部五项功能。

### 📦 创建环境

使用 Conda 创建环境：

```bash
conda create -n image-processing python=3.11 -y
conda activate image-processing
```

### 🧩 安装依赖

克隆或下载仓库后，进入项目根目录并安装依赖：

```bash
cd PKU-26fall-Image-Processing-Homework
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

> [!IMPORTANT]
> `requirement.txt` 固定了已验证的直接依赖版本，我不保证使用其他版本的库不会导致版本不兼容。PyTorch 模型会自动使用可用的 CUDA，否则回退到 CPU。如需选择特定的 CUDA 或 CPU 构建，请参考 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)，先安装与清单版本匹配的 torch / torchvision，再安装其余依赖。

> [!NOTE]
> Real-CUGAN 通过 `realcugan-ncnn-py==2.0.0` 调用，该包自带模型文件，当前代码使用 CPU 模式。Linux 若遇到 OpenMP 或 Vulkan 动态库缺失，可按[包装库安装说明](https://pypi.org/project/realcugan-ncnn-py/)安装 `libomp5`、`libvulkan-dev`。

## 🚀 启动

在项目根目录运行：

```bash
python web_demo.py
```

随后在浏览器打开 **`http://127.0.0.1:8088/`** ，就能正式体验所有功能了！

> [!TIP]
> 如果启用了代理且本地页面无法连接，可先让本地地址绕过代理。

**Windows PowerShell**

```powershell
$env:NO_PROXY = "localhost,127.0.0.1,::1"
python web_demo.py
```

**Linux / macOS**

```bash
export NO_PROXY="localhost,127.0.0.1,::1"
python web_demo.py
```

> [!WARNING]
> 若 8088 端口被占用，可修改 `web_demo.py` 中的 `server_port`，并访问修改后的端口。

## 🖥️ 界面使用

1. **HW1**：上传图片，选择“色相/饱和度”或“亮度/对比度”，调整滑块，对比两种实现及差异图。
2. **HW2**：先输入随机种子生成原图；再生成候选图片、填写属性并选择符合属性的正样本，其余图片作为负样本。至少选择一张并保留一张未选图片，确认生成编辑向量后即可编辑原图。
3. **HW3**：上传图片，选择 Real-CUGAN 或 EDSR 的 2 倍 / 3 倍放大；噪声按钮用于查看不同退化效果。
4. **HW4**：上传带噪图片后点击“去噪”。也可以在下方工坊上传图片，生成不同类型的带噪或压缩图片。
5. **HW5**：上传低光照图片，点击“运行”，同时查看 BasicAE 和 Zero-DCE 两路结果。

> [!TIP]
> 大图在 CPU 上处理可能较慢，建议先用较小的图片体验。

## 📁 文件与权重

```text
.
├── README.md
├── requirement.txt
├── assets/
│   └── banner.svg            # README 顶部横幅
├── functions.py              # 算法、模型、训练及推理函数
├── UI.py                     # 五个作业的 Gradio 界面
├── web_demo.py               # 网页演示入口
└── checkpoint/
    ├── dcgan_checkpoint.pth
    ├── edsr_x2_best.pth
    ├── edsr_x3_best.pth
    ├── idf/
    │   └── idf_best.pth
    ├── basic_ae/
    │   └── basic_ae.pth
    └── zero_dce/
        └── zero_dce.pth
```

> [!IMPORTANT]
> 需要保留上述相对路径，否则代码找不到模型权重。同时，训练和测试代码也保留在 `functions.py` 中，如果需要重新训练，需要自行准备对应数据集。

### 🔀 模块调用关系

```mermaid
flowchart LR
    demo["web_demo.py<br/>网页演示入口"] --> ui["UI.py<br/>五个作业的 Gradio 界面"]
    ui --> func["functions.py<br/>算法、模型、训练及推理函数"]
    func --> ckpt["checkpoint/<br/>已训练模型权重"]
```

## 📚 参考实现与资料

- [PhotoDemon](https://github.com/tannerhelland/PhotoDemon)：自然饱和度调节的参考实现
- [PyTorch DCGAN 教程](https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)：生成器结构与人脸生成流程参考
- [EDSR-PyTorch](https://github.com/sanghyun-son/EDSR-PyTorch)：残差网络与上采样设计参考
- [Real-CUGAN](https://github.com/bilibili/ailab/tree/main/Real-CUGAN) 与 [realcugan-ncnn-py](https://github.com/Tohrusky/realcugan-ncnn-py)：预训练超分辨率模型及其 Python 调用接口
- [IDF: Iterative Dynamic Filtering Networks for Generalizable Image Denoising](https://github.com/dongjinkim9/IDF)：去噪模型的主要参考实现
- [Zero-DCE](https://github.com/Li-Chongyi/Zero-DCE)：逐像素曲线估计、迭代曲线映射及无参考损失的设计来源
- [LOL 数据集](https://daooshee.github.io/BMVC2018website/)：BasicAE 与 Zero-DCE 实验所用低光照数据集

---

<div align="center">
  <sub>北京大学 2026 年秋季《图像处理》课程作业 · Python · PyTorch · Gradio</sub>
</div>

<div align="right">
  <a href="#top">⬆️ 回到顶部</a>
</div>
