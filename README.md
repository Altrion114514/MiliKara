<p align="center">
  <img src="docs/images/icon.png" alt="MiliKara icon" width="128" height="128">
</p>

<h1 align="center">MiliKara</h1>

<p align="center">
  用一首歌和它的歌词，做出逐字扫光的日语卡拉OK视频。
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-1BA8D8.svg"></a>
  <a href="https://github.com/Altrion114514/MiliKara/releases"><img alt="Release" src="https://img.shields.io/github/v/release/Altrion114514/MiliKara?include_prereleases&amp;sort=date&amp;color=1BA8D8&amp;label=Release"></a>
  <img alt="Platform: Windows" src="https://img.shields.io/badge/Platform-Windows-1BA8D8.svg">
  <img alt="Platform: macOS" src="https://img.shields.io/badge/Platform-macOS-1BA8D8.svg">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-1BA8D8.svg">
  <img alt="Runs locally" src="https://img.shields.io/badge/Runs-locally-1BA8D8.svg">
</p>

> 本软件受 [StrangeUtaGame](https://github.com/karaoke-studio/StrangeUtaGame) 启发。MiliKara 是自动对齐工具，不是卡拉OK手动打轴软件；如果需要手动打轴，请使用 StrangeUtaGame 原软件。

> **名称说明**：本项目原名 KiraKara，因与 [KiraKara player](https://rl.fmpeach.top) 及其相关项目重名，从 v1.1.0 起改名为 MiliKara（两者之间没有关系）。旧版本的项目和设置在新版本里可以直接使用。

放入视频（或音频 + 背景图），粘贴网易云 / QQ 音乐的歌曲链接或 LRC 歌词，MiliKara 会自动给汉字注音、分离人声、把每一个假名（拍）对齐到演唱的时间上，然后把带注音、翻译和歌曲信息的卡拉OK字幕直接烧录进视频。全部在本机运行。

<p align="center">
  <img src="docs/images/simple-form.png" alt="极简模式：放入视频，粘贴歌曲链接，选好字幕配色，点“开始制作”" width="640">
  <br>
  <sub>极简模式：放入视频，粘贴歌曲链接，选好字幕配色，点“开始制作”</sub>
</p>

<p align="center">
  <img src="docs/images/detail-review.png" alt="详细模式（人工检查）：每一行、每一个假名的时间都可以试听、拖动修改和局部重跑" width="860">
  <br>
  <sub>详细模式（人工检查）：每一行、每一个假名的时间都可以试听、拖动修改和局部重跑</sub>
</p>

<p align="center">
  <img src="docs/images/output-frame.jpg" alt="成品视频的一帧：逐字扫光、汉字注音，顶部是中文翻译" width="860">
  <br>
  <sub>成品视频的一帧：逐字扫光、汉字注音，顶部是中文翻译</sub>
</p>

## 特点

- **按拍对齐**：每个假名（拍）都有自己的开始和结束时间，扫光跟着演唱一个字一个字走；长音「ー」、促音「っ」、逐个念出的字母（R O M A…）都按实际唱法处理。
- **利用歌词里的时间**：LRC 的每行时间作为软锚点，长前奏、间奏、重复的副歌也不会对错行；视频和歌词差了多少，添加任务时标一下第一句（或交给自动检测）即可。
- **注音**：规则读音 + 可选的 AI 注音（复制提示词到任意 AI 聊天网页，或一键交给 Claude Code / Codex / OpenAI 兼容 API），回复都经过校验再采用。
- **人声分离**：MelBand / BS-RoFormer 分出人声后对齐更准，也能生成降低人声的伴唱视频。
- **歌词共享**：同一首歌做多个版本（换伴奏、换视频、重新对齐）时，直接从另一个项目导入歌词并保持同步——歌词、翻译、读音与发音单元、行时间都在，来源没写的也不会覆盖你本地配好的。
- **好看的字幕**：配色模版（主色 + 辅色自动搭配）、荧光边缘、逐字特效、平假名 / 片假名 / 罗马音注音、翻译、和声（相槌）单独一行居中、开头和结尾的歌曲信息卡；预览和烧录使用同一个渲染器（libass），所见即所得。
- **多人演唱分色**：给每位歌手一个颜色，按整行或逐词指定；几个人一起唱的部分每个字分成几种颜色（上下 / 左右，分色或渐变）。歌词里写着“A：”之类的演唱者时可以自动识别。
- **两种用法**：**极简模式**一键出片，可以排队连续做多首；**详细模式**逐步检查和微调每一个字的时间。
- **可以脚本调用**：所有功能都有本地 HTTP API，例如把别处下载的音频和背景图直接提交成任务。

## 安装

### [R13 桌面预发布版（Windows 按需加速方案 A · 候选 `a2-p4`）](https://github.com/Altrion114514/MiliKara/releases/tag/preview-r13)

**Windows 用户先下载「CPU 基础安装包」即可离线使用**（内置默认人声分离与对齐模型，2.23 GiB）。需要 GPU 加速时，再按显卡下载对应加速包并在「设置 → 运行环境」中选择**离线导入**（本版清单下载源尚未部署到公网，暂不支持在线直连下载）。**Apple Silicon macOS 27.2+ 用户请继续使用下方 R12。**

| 平台 / 用途 | 下载文件 | 体积 |
| --- | --- | ---: |
| Windows x64 · CPU 基础安装包（必下） | [EXE](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/MiliKara-v1.3.0-a2-p4-windows-x64-cpu-setup.exe) · [BIN 1](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/MiliKara-v1.3.0-a2-p4-windows-x64-cpu-setup-1.bin) · [BIN 2](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/MiliKara-v1.3.0-a2-p4-windows-x64-cpu-setup-2.bin) · [校验清单](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/MiliKara-v1.3.0-a2-p4-windows-x64-cpu-setup.sha256.txt) | 2.23 GiB |
| Windows x64 · NVIDIA CUDA 加速包（可选 · 离线导入） | [manifest](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/cuda-a2-p4.json) · [zip.001](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/cuda-a2-p4.zip.001) · [zip.002](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/cuda-a2-p4.zip.002) · [lock](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/cuda-a2-p4.lock.json) · [files](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/cuda-a2-p4.files.json) | 2.91 GiB |
| Windows x64 · AMD ROCm 加速包（可选 · 离线导入 · 完整 11 架构） | [manifest](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/rocm-a2-p4.json) · [zip.001](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/rocm-a2-p4.zip.001) · [zip.002](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/rocm-a2-p4.zip.002) · [zip.003](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/rocm-a2-p4.zip.003) · [lock](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/rocm-a2-p4.lock.json) · [files](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/rocm-a2-p4.files.json) | 4.59 GiB |
| 发布索引与完整校验 | [candidate.json](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/candidate.json) · [SHA256SUMS.txt](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/SHA256SUMS.txt) · [cpu.lock](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/cpu-a2-p4.lock.json) · [cpu.files](https://github.com/Altrion114514/MiliKara/releases/download/preview-r13/cpu-a2-p4.files.json) | — |

**安装与离线导入 GPU 加速包（Windows x64）**：将 CPU 基础包的 `.exe`、两个 `.bin` 和校验清单放在同一空目录，校验 SHA-256 后双击运行 `.exe` 安装（无需合并分卷）。如需显卡加速，将对应加速包行的全部文件（清单 `.json`、全部分卷 `.zip.00*`、`.lock.json`、`.files.json`）放在同一目录，打开 MiliKara 进入「设置 → 运行环境」选择**离线导入**，待目标显卡预检通过后保存并重启即可启用；不需要时可切回 CPU 并一键卸载回收空间。若遇到异常启动状态，可关闭程序后执行 `MiliKara.exe --force-cpu` 强制以内置 CPU 启动。

> R13 为预发布候选 `a2-p4`，两项低概率文件锁已知边界已记录在发布说明中并将在下一轮修复。Windows 安装包无商业代码签名，缺少 WebView2 时安装程序会尝试联网补装。

### [R12 桌面预发布版（Apple Silicon Mac / Windows 一体安装包）](https://github.com/Altrion114514/MiliKara/releases/tag/preview-r12)

**Apple Silicon macOS 27.2+ 用户请继续使用 R12**（本轮 Mac 端已完成源码回归验证，未另留存成品安装包）。Windows 用户如需传统单包一体安装也可继续选用 R12。**按系统和显卡选择一行，下载该行的全部文件。** 安装包自带 Python、FFmpeg、默认人声分离和歌词对齐模型，第一次制作也能离线运行。R12 没有单独的 Windows CPU 版或 `.7z` 便携包。

| 平台 | 下载文件 | 体积 |
| --- | --- | ---: |
| Windows x64 · AMD ROCm | [EXE](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-windows-x64-rocm-setup.exe) · [BIN 1](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-windows-x64-rocm-setup-1.bin) · [BIN 2](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-windows-x64-rocm-setup-2.bin) · [BIN 3](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-windows-x64-rocm-setup-3.bin) · [校验清单](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-windows-x64-rocm-setup.sha256.txt) | 5.48 GiB |
| Windows x64 · NVIDIA CUDA | [EXE](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-windows-x64-cuda-setup.exe) · [BIN 1](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-windows-x64-cuda-setup-1.bin) · [BIN 2](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-windows-x64-cuda-setup-2.bin) · [BIN 3](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-windows-x64-cuda-setup-3.bin) · [校验清单](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-windows-x64-cuda-setup.sha256.txt) | 3.90 GiB |
| Apple Silicon · macOS 27.2+ · DMG | [dmg.001](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-macos-arm64.dmg.001) · [dmg.002](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-macos-arm64.dmg.002) · [校验清单](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-macos-arm64.sha256.txt) | 2.29 GiB |
| Apple Silicon · macOS 27.2+ · ZIP | [zip.001](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-macos-arm64.zip.001) · [zip.002](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-macos-arm64.zip.002) · [校验清单](https://github.com/Altrion114514/MiliKara/releases/download/preview-r12/MiliKara-v1.3.0-r12-a6a6975-macos-arm64.sha256.txt) | 2.30 GiB |

**Windows x64**　AMD 显卡选 ROCm，NVIDIA 显卡选 CUDA。把同一行的安装程序、三个 `.bin` 分卷和校验清单原名放在同一个空文件夹里，**无需合并分卷**。在该目录打开 PowerShell，运行下面的命令，将四个文件的 SHA-256 与清单逐项比对。全部一致后，双击 `…-setup.exe` 安装，从开始菜单打开 MiliKara。缺少 WebView2 时，安装程序会尝试联网补装。

```powershell
Get-FileHash -Algorithm SHA256 -Path .\*.exe,.\*.bin | Format-List Path,Hash
```

**macOS 27.2 或更新版本（Apple 芯片）**　桌面版选 **DMG**，保留脚本启动方式可选 **ZIP**。把所选格式的 `.001`、`.002` 和校验清单放在同一空目录，在该目录打开终端，执行下方对应命令。两卷和合并后的文件都显示 `OK` 后，打开 DMG 并将 `MiliKara.app` 拖入「应用程序」，或解压 ZIP 后打开 `MiliKara.command`。

<details>
<summary>合并与校验 DMG</summary>

```zsh
cat MiliKara-v1.3.0-r12-a6a6975-macos-arm64.dmg.001 MiliKara-v1.3.0-r12-a6a6975-macos-arm64.dmg.002 > MiliKara-v1.3.0-r12-a6a6975-macos-arm64.dmg
grep -F '  MiliKara-v1.3.0-r12-a6a6975-macos-arm64.dmg' MiliKara-v1.3.0-r12-a6a6975-macos-arm64.sha256.txt | grep -v '^#' | shasum -a 256 -c -
```

</details>

<details>
<summary>合并与校验 ZIP</summary>

```zsh
cat MiliKara-v1.3.0-r12-a6a6975-macos-arm64.zip.001 MiliKara-v1.3.0-r12-a6a6975-macos-arm64.zip.002 > MiliKara-v1.3.0-r12-a6a6975-macos-arm64.zip
grep -F '  MiliKara-v1.3.0-r12-a6a6975-macos-arm64.zip' MiliKara-v1.3.0-r12-a6a6975-macos-arm64.sha256.txt | grep -v '^#' | shasum -a 256 -c -
```

</details>

> Windows 安装包未使用商业代码签名，Mac 应用采用 ad-hoc 签名。首次打开时系统可能提示安全警告，请先核对下载来源和校验值，参阅随包说明。

<details>
<summary>旧版便携包的安装与更新（不适用于 R12 / R13）</summary>

以下说明仅适用于提供这些文件的历史版本。请以对应版本的发布说明为准。

**Windows 离线版**：在 Releases 里下载 `MiliKara-…-windows-x64-cpu.7z`（CPU 版）、`…-cuda.7z`（NVIDIA 显卡版，需要 570 或更新的驱动）或 `…-rocm.7z`（AMD 显卡版，v1.2.0 起：Radeon RX 6800 / 6900、RX 7000 / 9000 系列，以及 Ryzen 的 780M / 760M、Ryzen AI 300 系列和 Ryzen AI Max 核显，请把显卡驱动更新到最新）。超过 2 GB 时分成 `.7z.001`、`.7z.002`… 几个分卷，需要全部下载。用 7-Zip 解压，双击 `MiliKara.bat`。自带 Python、依赖、ffmpeg 和两个默认模型，不需要联网。

**macOS 离线版**（Apple 芯片，macOS 14.8.5 或更新）：下载 `MiliKara-…-macos-arm64.zip`，解压后第一次在访达里右键点 `MiliKara.command` →“打开”，以后双击即可。

**更新离线版**：关闭 MiliKara 后双击文件夹里的 `更新.bat`（macOS：`更新.command`），只下载有变化的部分（程序约 1 MB；从 v1.0 更新时还会补上约 32 MB 的字体），模型、依赖和项目都不用重新下载，出问题可以退回上一版。v1.1.0 之前的旧版（KiraKara）没有这个文件：在 Releases 里下载 `MiliKara-updater-windows.bat`（macOS：`MiliKara-updater-macos.zip`，解压）放进原来的文件夹，双击即可。访问 GitHub 慢时，也可以把程序更新包 `MiliKara-版本-app.zip` 放进文件夹，更新程序会直接用它。

</details>

### 从源码安装

需要 Python 3.11+ 和 [uv](https://docs.astral.sh/uv/)。`ffmpeg` 找不到时会自动下载一份静态构建（含 libass）到 `~/.kara_align/bin`，也可以用 `KARA_ALIGN_FFMPEG` 指定或自行安装（macOS：`brew install ffmpeg-full`）。目前主要在 macOS（Apple 芯片）上使用和测试；Linux / Windows 上可以用 CPU、NVIDIA 显卡或 AMD 显卡（见下）运行。

```bash
git clone https://github.com/Altrion114514/MiliKara.git MiliKara && cd MiliKara
uv venv --python 3.12 .venv
uv pip install -e ".[ml,separation]"    # 对齐模型（torch + transformers）和人声分离
```

**AMD 显卡**（ROCm）：在上面的 `uv pip install -e …` 之前，先从 AMD 的软件源装上与显卡对应的 torch：

```bash
uv pip install "torch[device-gfx1100]" --index-url https://stable.repo.amd.com/rocm/whl-next/
```

把 `gfx1100` 换成你的显卡：RX 7900 系列 `gfx1100`，RX 7800 / 7700 `gfx1101`，RX 7600 `gfx1102`，RX 9070 系列 `gfx1201`，RX 9060 `gfx1200`；Radeon 890M / 880M `gfx1150`，Ryzen AI Max `gfx1151`，780M / 760M `gfx1103`（完整列表见 [AMD 的说明](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)）。显卡驱动请更新到最新（AMD 列出的配套驱动是 Adrenalin 26.10.41.05）。装好后 `python -c "import torch; print(torch.cuda.is_available())"` 应输出 `True`，诊断信息里显示 `ROCm … · 显卡名`；“自动”会使用这块显卡（同时有核显时用独立显卡）。RX 7900 XT 上一首 3 分钟的歌人声分离约 40 秒（同一台电脑上 CPU 版约 6 分钟）。AMD 的 torch 用 CPU 计算时比 CPU 版慢十几倍：显卡用不了时，请删掉 `.venv` 按上面的步骤重新安装（跳过这一步）。

模型在第一次使用时下载到项目目录的 `models/` 里（对齐模型约 1.2 GB，默认的分离模型约 1 GB），之后可以离线使用。环境变量 `KARA_ALIGN_MODELS` 可以把它指到别处。

可选：`python packaging/fetch_fonts.py` 下载内置的中日文字体 Noto Sans CJK（约 40 MB）和彩色 emoji 字体 Noto Color Emoji（约 10 MB，均为 SIL OFL）到 `fonts/`。Windows / Linux 上 Noto Sans CJK 是默认字体，歌词、翻译或歌曲信息里有当前字体没有的字时也会用它；字幕里的彩色 emoji 来自 Noto Color Emoji（没有时 macOS 用系统的 Apple Color Emoji）。离线包里已经自带。

## 使用

桌面版直接打开 MiliKara。若从源码安装，在项目目录运行以下命令，再访问 `http://127.0.0.1:8765`。

```bash
uv run --no-sync milikara serve
```

默认打开**极简模式**：

1. **放入视频**（或切换到“音频 + 背景”，放入音频和一张背景图 / 一段背景视频）。
2. **粘贴歌词**：网易云 / QQ 音乐的歌曲链接（会自动取歌词和翻译），或直接粘贴 LRC / 纯文本歌词。
3. 选好字幕配色，点 **开始制作**。
4. 几秒后会弹出波形，**标出第一句开始唱的位置**（设置里也可以改成自动检测）；AI 注音选的是“手动（网页聊天）”时，接着把提示词发给 AI 并粘贴回复。
5. 其余步骤自动完成，任务完成后点 **下载视频**。点开任务可以进入详细模式继续调整。

<p align="center">
  <img src="docs/images/simple-tasks.png" alt="任务列表：上面的任务在等你确认第一句的位置，下面的已经完成，可以下载视频" width="760">
  <br>
  <sub>任务列表：上面的任务在等你确认第一句的位置，下面的已经完成，可以下载视频</sub>
</p>

## 改动摘要

**Windows 和 Mac 都有独立桌面版了。** Windows 现已提供轻量 CPU 基础安装包与按需离线导入/卸载的 CUDA/ROCm GPU 加速包（[R13 预发布版](https://github.com/Altrion114514/MiliKara/releases/tag/preview-r13)）；Apple Silicon Mac 请使用 [R12 预发布版](https://github.com/Altrion114514/MiliKara/releases/tag/preview-r12)。双击图标就能离线分离人声、对齐歌词，无需另开浏览器或安装 Python。

相比原版，本分支新增了以下实用功能（全部在网页界面点选即可，无需敲命令）：

- **找素材与转格式更省事**：新增「工具箱」页，粘贴视频链接就能直接下载 MP4 或提取 MP3；网易云加密的 `.ncm` 音乐可直接转成通用音频；放入解码工具后还能导入菁彩声（AV3A）视频。
- **听歌自动标准读音**：开启「听音注音」后，软件会直接听歌手实际怎么唱来标假名（本机离线运行，不用配密钥），多音字和歌词特殊读法不容易标错；默认注音改为更顺眼的平假名，也支持混合注音与同词一键批量改读音。
- **伴奏消音更自然**：默认只消主唱、保留和声；高音歌手有专门的“高音增强”预设；前奏和间奏自动保留原曲器乐防误伤，也能指定某几句保留原唱，或只挑没消干净的几句单独重做消音；不打字幕时可选「只分离人声」一键导出伴奏视频。
- **KTV 画面与和声排版**：和声歌词可单独居中显示，不挤占主歌词位置；视频支持叠加像 KTV 一样的演唱音高线；演唱会录像等与音源快慢不一致的背景视频，点「自动对齐」就能自动卡准节奏。
- **多版本同步与省心微调**：同一首歌换伴奏或换背景做多个版本时，可直接共享同步歌词与时间轴；某一句没对准可框定范围单独重跑，或点「一键对齐」消除字间重叠；顶栏随时可点 `Log` 看进度。

<details>
<summary>展开查看各批次更新记录与界面截图</summary>

### Akira's PR 第04批改动（2026-12-31）

- **Windows 按需 GPU 加速方案 A（[R13 预发布版](https://github.com/Altrion114514/MiliKara/releases/tag/preview-r13)）**　基础安装包拆分为 `2.23 GiB` 的 CPU 基础包（内置默认分离与对齐模型，开箱离线可用），可按需**离线导入** NVIDIA CUDA（`2.91 GiB`，解压 `5,212,329,823` B）或 AMD ROCm 完整 11 架构（`4.59 GiB`，解压 `10,259,786,097` B）独立 GPU 运行环境。支持真卡运算预检、热切换及切回 CPU 后一键卸载精确回收磁盘空间（本版公网在线下载源尚未部署）。
- **托管监督与 CPU 救援加固**　退出码 `42` 重启前重选并核验解释器身份；GPU 启动失败限次自动恢复内置 CPU；新增 `--force-cpu` 强制隔离救援与独立 `runtime_mode: "managed"` 标识（缺失 `runtimes.json` 时也不会退回旧模式或误加载覆盖层）；统一支持 Windows 长路径并将缓存重定向至用户目录，保持运行环境与安装目录零污染。
- **macOS 回归修复**　修复同进程连续取消整曲分离与局部二次分离预览时，僵尸进程 `killpg` 偶发 `EPERM` 导致清理状态异常的问题，并补齐 Rust 宿主非 Windows 条件编译隔离。
- **合并上游第 08 批改动**　同步 Nagimagi 第 08 批更新（源码运行找不到 `ffmpeg` 时自动下载静态构建，工具箱下载与视频导出默认位置统一为 MiliKara 文件夹下的 `Source` / `Video`）。

### Akira's PR 第03批改动（2026-12-28）

- **双击图标启动**　Windows 可从开始菜单打开 MiliKara，Mac 可把磁盘映像里的 MiliKara 拖到「应用程序」。导出时可以直接选择保存位置，任务没做完就关窗口时会先提醒。
- **第一次分离也能离线用**　安装包已带上「只消主唱、保留和声」的默认分离模型和歌词对齐模型，第一次制作时不用再等默认模型下载。
- **取消后能接着做**　修复了 Windows 上取消整首分离或局部二次分离预览后，临时文件被占用、影响下次重试的问题。试听原曲时，换一组人声和伴奏也不会打断播放。
- **显卡出错时提示更准确**　自动模式下，部分 AMD 显卡故障会改用 CPU 重试并显示处理状态。NVIDIA 显卡加载模型失败或 Mac 加载时内存不足，会提示具体原因，避免误删模型再下载。

<details>
<summary>截图（1 张）</summary>

<p align="center">
  <img src="docs/images/changelog/windows-desktop-start.png" alt="Windows 桌面版的制作页，可选择模式、放入视频或音频并填写歌词" width="860">
  <br>
  <sub>Windows 桌面版的「制作」页，可直接放入视频或音频并填写歌词。</sub>
</p>

</details>

### Nagimagi's PR 第08批改动（2026-12-22）

- **没装 ffmpeg 也能直接用**（`ffdl.py`、`audio/io.py`、`videodl.py`、`server.py`）：本地源码运行找不到 ffmpeg 时会自动下载一份静态构建（含 libass 字幕渲染；Windows 用 BtbN builds，macOS 用 evermeet.cx，Linux 用 johnvansickle），放在 `~/.kara_align/bin`，只下载一次；启动服务时也会在后台预下载。视频下载不再因为缺 ffmpeg 报 "merging of multiple formats but ffmpeg is not installed"。
- **下载和导出的位置固定、看得见**（`store.app_dir()`、`videodl.py`、`service.py`、`storage.py`、`ToolsPanel.tsx`、`SimpleSettings.tsx`）：工具箱下载默认存到 MiliKara 文件夹下的 `Source`，导出视频默认存到 MiliKara 文件夹下的 `Video`（不再藏在每个项目各自的文件夹里），两个输入框的 placeholder 直接显示完整默认路径；旧版本写在项目里的 `exports/` 会在首次访问时自动搬进 `Video/`。设置了「导出目录」时仍优先用你填的目录。

<details>
<summary>截图（2 张）</summary>

<p align="center">
  <img src="docs/images/changelog/tools-source-dir.png" alt="工具箱：保存位置的 placeholder 显示默认路径 MiliKara\Source，留空时自动创建" width="860">
  <br>
  <sub>工具箱的保存位置直接显示默认路径（MiliKara 文件夹下的 Source），留空时自动创建</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/settings-export-dir.png" alt="设置 - 输出视频：导出目录的 placeholder 显示默认路径 MiliKara\Video，导出时自动创建" width="860">
  <br>
  <sub>设置 → 输出视频的导出目录直接显示默认路径（MiliKara 文件夹下的 Video），导出时自动创建</sub>
</p>

</details>

### Nagimagi's PR 第07批改动（2026-12-19）

- **重新选择分轨后播放器立即刷新**（`player.ts`、`StudioDock.tsx`）：在「注音与分离 → 人声分离」点另一条分轨的「使用这条」后，底部播放器和波形马上切到新分轨，播放停止、进度归零，不再沿用旧分轨的位置。
- **现有分轨信息更清楚**（`Enhance.tsx`、`Separation.tsx`）：人声分离页签不再重复显示多条「人声+伴奏+人声+伴奏…」，单组显示「已有 人声 + 伴奏」，多组显示「已有 N 组人声 + 伴奏」；局部二次分离的分轨会显示当时使用的模型预设（如 `kim-vocal-2（MDX-Net）`），方便下次参考。
- **模型下载更稳、进度可见**（`model_download.py`、`separation.py`、`format.ts`）：分离模型改为多连接并行下载，可断点续传并能识别下载不完整的损坏模型；下载百分比会同步显示在任务进度里，不再长时间卡在很低的百分比。
- **未下载模型与代理提醒**（`LineReseparate.tsx`、`Separation.tsx`、`SimpleSettings.tsx`）：会标出哪些模型还需要下载以及大概多大；选中未下载模型时会提醒开启系统代理（或设置 `HTTPS_PROXY`），并可展开对比各模型的特点与适用场景；刷新页面后不再残留上一次二次分离的失败提示。
- **存储空间可按模型 / 分轨清理**（`storage.py`、`server.py`、`StorageDialog.tsx`）：单独列出人声分离、听音识别、对齐等模型的位置和大小，可勾选删除；展开项目后可按组查看并单独勾选删除某几对人声 + 伴奏分轨。
- **人工检查新增「平均分配」**（`LineDetail.tsx`、`edits.py`、`align-sequence`）：在「整行」区域点「平均分配」，会把这一行所有字平均分到当前行首～行尾之间；适合改过行尾后各字时间差距过大（比如最后一个字占了大半行）的情况。修改会一次保存为人工时间，可一次撤销；原来的「一键对齐」保持不变。
- **音高显示面板焕新**（`karaoke/pitch.py`、`models.py`、`PitchPanel.tsx`、`Karaoke.tsx`、`service.py`）：音高面板改为圆角半透明玻璃卡片，面板不透明度真正生效（可调到全透明），去掉「音高曲线 · 人声分轨」标题，只保留曲线、播放头和当前音名；曲线会清理孤立的八度跳变并桥接短暂的检测断点，不再挤成一团。
- **分段 / 流动显示与可拖动面板**（`KaraokePitch.mode` / `window_ms` / `box_x_pct` / `box_y_pct` / `box_w_pct` / `box_h_pct`）：新增「当前歌词」（只显示正在唱的这一句，曲线铺满面板）、「流动」（固定播放头，按滚动时长窗口前进）、「全曲」三种显示方式；面板可在预览画面上直接拖动移动、拖右下角调整大小，也可用面板宽度 / 高度 / 水平 / 垂直滑杆微调并重置；音名字号随面板高度与字号滑杆一起缩放。
- **面板位置双向居中与面板滚动**（`KaraokePitch.position` / `position_x`、`karaoke/pitch.py`、`PitchPanel.tsx`、`Karaoke.tsx`、`types.ts`）：面板位置拆成「左右位置（靠左 / 左右居中 / 靠右）」与「上下位置（顶部 / 上下居中 / 底部）」两组选项，可以只左右居中、只上下居中或双向居中；新增 `position_x` 保存水平锚点，宽度 / 高度变化时自动按锚点重新定位。右侧「音高显示」面板内容放进独立的纵向滚动区域，面板变长时可以用滚动条拉到最底部，不再有下方选项被固定高度裁掉。
- **背景偏移 / 拉伸设置会保存**（`BackgroundAsset`、`service.py`、`server.py`、`Karaoke.tsx`、`types.ts`）：点「自动对齐」或手动修改后的应用开关、偏移量、偏移单位与拉伸值会保存到项目的背景信息（`sync_enabled` / `offset_s` / `stretch` / `offset_unit`），刷新页面或重新打开项目后自动恢复，预览和烧录继续沿用同一套对齐，不必每次重新对齐。
- **自动对齐结果缓存**（`service.py`）：同一背景视频与原曲的节奏分析结果按（背景视频, 原曲）缓存在打开的项目上，再次点「自动对齐」直接复用，不再重复分析。
- **播放器音量记忆**（`frontend/src/audio/player.ts`）：底部播放器的音量会保存到浏览器本地存储（`kara.volume`），刷新页面或重新打开后自动恢复上次调整的音量（默认仍为 90%）；音量依旧只影响本机试听，不写入导出。

<details>
<summary>截图（10 张）</summary>

<p align="center">
  <img src="docs/images/changelog/separation-stem-groups.png" alt="注音与分离：人声分离页签显示已有 3 组人声 + 伴奏" width="720">
  <br>
  <sub>人声分离页签用「已有 3 组人声 + 伴奏」概括现有分轨</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/local-reseparation-model.png" alt="现有分轨：局部二次分离分轨显示使用的模型预设 kim-vocal-2（MDX-Net）" width="720">
  <br>
  <sub>局部二次分离的分轨显示当时使用的模型预设</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/reseparate-model-guide.png" alt="人工检查二次分离：未下载模型提醒需要代理，并可展开查看各模型特点" width="720">
  <br>
  <sub>二次分离选择模型：未下载提醒、代理说明与各模型特点对比</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/storage-models.png" alt="存储空间：单独列出各个人声分离、听音识别、对齐模型及大小，可勾选删除" width="560">
  <br>
  <sub>存储空间单独列出模型位置与大小，可按需勾选删除</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/storage-stem-sets.png" alt="存储空间项目分轨：按组列出人声 + 伴奏分轨并可单独删除" width="560">
  <br>
  <sub>展开项目后按组列出人声 + 伴奏分轨，可单独勾选删除</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/average-distribute.png" alt="人工检查：整行旁新增平均分配按钮，把各字时间均匀分到行首与行尾之间" width="720">
  <br>
  <sub>人工检查的整行区域新增「平均分配」，把各字平均分到行首～行尾之间</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/pitch-panel.png" alt="卡拉OK字幕页：圆角半透明音高面板按当前歌词分段显示曲线与音名，右侧可切换当前歌词 / 流动 / 全曲并调整面板大小和位置" width="860">
  <br>
  <sub>音高显示面板：圆角半透明、按当前歌词分段显示，右侧可选显示方式并调整面板位置大小</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/pitch-center-axes.png" alt="卡拉OK字幕页：音高面板位置分为左右位置与上下位置两组，左右居中和上下居中同时选中，音高面板在预览画面中双向居中" width="860">
  <br>
  <sub>左右居中与上下居中可分别选择，音高面板在画面中双向居中</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/background-sync-persist.png" alt="卡拉OK字幕页：背景视频的“应用偏移 / 拉伸”开关、偏移量 -500 毫秒与拉伸 1.0419 在刷新页面后仍然保留" width="860">
  <br>
  <sub>刷新页面后背景视频的偏移 / 拉伸设置仍然保留，无需重新对齐</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/volume-persist.png" alt="刷新页面后底部播放器音量仍保持上次调整的 42%" width="860">
  <br>
  <sub>刷新页面后播放器音量自动恢复为上次调整的 42%</sub>
</p>

</details>

### Nagimagi's PR 第06批改动（2026-12-17）

- **独立「工具箱」页面**：极简模式和详细模式都能直接打开。支持粘贴链接下载视频（MP4）或提取音频（MP3，限 1 小时内单条视频），也支持把网易云 `.ncm` 文件批量转存到指定文件夹；点“浏览”会直接弹出系统的选文件夹窗口。
- **新增完整保留和声的分离预设**（`karaoke-roformer-keepchorus`）：原汁原味保留合唱与和声，适合男女合唱等和声很重要的歌（若主唱没剥干净也会留一点在伴奏里）。
- **界面与日志改进**：详细模式左侧栏可随时打开「工具箱」和「设置」；极简模式顶栏也加上了 `Log` 按钮，方便出问题时查看操作记录与中文网络排查提示。

<details>
<summary>截图（4 张）</summary>

<p align="center">
  <img src="docs/images/changelog/tools-panel.png" alt="详细模式：工具箱页面" width="720">
  <br>
  <sub>详细模式：工具箱页面（视频 / 音频下载、NCM 转换与保存位置）</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/simple-tools.png" alt="极简模式：工具箱页面" width="720">
  <br>
  <sub>极简模式：工具箱页面</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/detail-settings.png" alt="详细模式侧栏：设置页面" width="720">
  <br>
  <sub>详细模式侧栏：设置页面</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/log-user-events.png" alt="终端日志：用户操作记录" width="560">
  <br>
  <sub>终端日志：网页操作记录为 [用户操作] 行</sub>
</p>

</details>

### Akira's PR 第02批改动（2026-12-17）

- **模型下载自动选最快线路**：自动在官方源和国内镜像之间挑快的下载，连接异常会自动切换。
- **支持导入本地模型文件夹**：自己提前下好的听音模型可直接选文件夹导入，软件会自动检查文件是否完整可用。
- **下载与取消更稳**：修复 Windows 下并行下载模型偶尔报错的问题；本地已有模型时直接加载不再联网；识别中途点“取消”能立刻停下，不再卡住等待。

<details>
<summary>截图（2 张）</summary>

<p align="center">
  <img src="docs/images/changelog/simple-asr-settings.png" alt="设置：本地听音注音（日语 ASR）与语言・方言提示" width="560">
  <br>
  <sub>设置：本地听音注音（日语 ASR）与语言・方言提示</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/enhance-audio-readings-dialog.png" alt="详细模式：读音页「听音注音」对话框" width="560">
  <br>
  <sub>详细模式：读音页「听音注音」对话框</sub>
</p>

</details>

### Nagimagi's PR 第05批改动（2026-12-14）

- **保留历史分离音轨**：多次做人声分离的结果都会留着，可随时在列表里试听切换，不满意不用重跑；不需要的旧音轨可手动删掉省空间。
- **修复 `demucs-htdemucs` 分离预设**：现在会自动把鼓、贝斯和其他乐器合并成伴奏，不再报错。
- **手动填时间更顺手**：手动指定保留原曲的时间段时支持精确到毫秒，点旁边的 `⌖` 按钮可直接填入当前播放位置；另修复了日志窗口右侧留白的问题。

<details>
<summary>截图（2 张）</summary>

<p align="center">
  <img src="docs/images/changelog/enhance-stems.png" alt="现有分轨：历史中切换 / 删除" width="560">
  <br>
  <sub>现有分轨：历史中切换 / 删除</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/karaoke-splice-manual.png" alt="手动指定拼接区间（m:ss.000 与 ⌖ 取播放头）" width="560">
  <br>
  <sub>手动指定拼接区间（m:ss.000 与 ⌖ 取播放头）</sub>
</p>

</details>

### Nagimagi's PR 第04批改动（2026-12-13）

- **同首歌多项目共享歌词**：同一首歌换伴奏或换视频做多个版本时，可直接关联已有项目的歌词、注音、翻译和时间轴；原项目修改后会自动同步，也不会覆盖当前项目单独配好的翻译。
- **和声单独居中显示**：歌词行可设为“和声”，在画面里单独占一行居中，不挤占普通歌词的位置，唱和声时照样能提前看到下一句主歌词。
- **易用性改进**：极简模式默认注音改为更常用的平假名（仍可手动改选罗马音）；多选歌词行重做消音一次最多可选 100 行；自带封面损坏的网易云 `.ncm` 文件也能正常转出音频。

<details>
<summary>截图（4 张）</summary>

<p align="center">
  <img src="docs/images/changelog/input-shared-lyrics.png" alt="音频与歌词：共享歌词卡片" width="720">
  <br>
  <sub>音频与歌词：共享歌词卡片</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/input-line-kind-harmony.png" alt="行类型新增“和声”" width="720">
  <br>
  <sub>行类型新增“和声”</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/karaoke-harmony-center.png" alt="布局：和声单独一行居中" width="560">
  <br>
  <sub>布局：和声单独一行居中</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/simple-ruby-default.png" alt="极简模式：默认平假名注音" width="720">
  <br>
  <sub>极简模式：默认平假名注音</sub>
</p>

</details>

### Akira's PR 第01批改动（2026-12-12）

- **本地「听音注音」**：软件直接听歌手实际怎么唱来自动标假名，多音字和歌词特殊读法都能听出来，全程在本机离线运行。自带免下载模式开箱即用，也可按需下载识别更准的模型；极简模式可一键开启（做完的任务也能点“听音重标”），详细模式支持逐句试听对比。
- **混合注音与外文歌词兼容**：支持多种注音混排、单字独立改注音，或只改字幕显示的注音而不重算时间轴；带重音符号的外文歌词及括号注音（如 `Magica(マジカ)`）也能正常识别对齐。
- **本机离线 AI 免填密钥**：连接自己电脑上运行的本地 AI 工具辅助注音时，密钥留空即可。

<details>
<summary>截图（6 张）</summary>

<p align="center">
  <img src="docs/images/changelog/review-listen-dialog.png" alt="人工检查单行「听音识读音」" width="560">
  <br>
  <sub>人工检查单行「听音识读音」</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/simple-audio-readings-toggle.png" alt="极简模式：制作表单「听音注音」开关" width="720">
  <br>
  <sub>极简模式：制作表单「听音注音」开关</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/simple-task-relisten.png" alt="极简模式：已完成任务的「听音重标」" width="720">
  <br>
  <sub>极简模式：已完成任务的「听音重标」</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/karaoke-ruby-mixed.png" alt="字幕样式：混合注音与标注对象多选" width="560">
  <br>
  <sub>字幕样式：混合注音与标注对象多选</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/readings-edit-dialog.png" alt="单字切换文字与自定义字幕注音" width="560">
  <br>
  <sub>单字切换文字与自定义字幕注音</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/enhance-page.png" alt="注音与分离页：听音注音入口" width="560">
  <br>
  <sub>注音与分离页：听音注音入口</sub>
</p>

</details>

### Nagimagi's PR 第03批改动（2026-12-10）

- **指定句子保留原唱 & 按句重做消音**：勾选几句歌词点“不参与分离”，伴奏里这几句就会保留原唱并自动平滑过渡音量；哪几句人声没消干净，也能在“人工检查”里只勾选这几句换模型重做分离，不用整首重跑。
- **背景视频自动卡点与变速**：背景视频不再强行循环（不够长自动补黑）；遇到演唱会录像与音源快慢不一致时，点“自动对齐”就能自动调好开头偏移和播放速度，从头到尾不跑拍。
- **实用工具与界面整理**：内置网易云 `.ncm` 格式转换；支持调节视频音高曲线的位置、颜色和样式；新增“确认全部”一键锁定所有读音；顶栏新增可拖动的 `Log` 进度窗口；人工检查界面重排得更清爽紧凑。

<details>
<summary>截图（10 张）</summary>

<p align="center">
  <img src="docs/images/changelog/input-keep-vocal.png" alt="音频与歌词：勾选行后“不参与分离”" width="560">
  <br>
  <sub>音频与歌词：勾选行后“不参与分离”</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/review-reseparate-tab.png" alt="人工检查：按行二次分离" width="560">
  <br>
  <sub>人工检查：按行二次分离</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/review-reseparate-multi.png" alt="多选行“二次分离所选 N 行”" width="560">
  <br>
  <sub>多选行“二次分离所选 N 行”</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/review-ui.png" alt="人工检查（Linear 设计语言）" width="560">
  <br>
  <sub>人工检查（Linear 设计语言）</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/log-window.png" alt="Log 浮动窗口" width="560">
  <br>
  <sub>Log 浮动窗口</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/log-terminal.png" alt="终端日志" width="560">
  <br>
  <sub>终端日志</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/input-ncm.png" alt="音频与歌词：NCM 转换卡片" width="720">
  <br>
  <sub>音频与歌词：NCM 转换卡片</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/karaoke-background-sync.png" alt="背景视频：偏移 / 拉伸与“自动对齐”" width="560">
  <br>
  <sub>背景视频：偏移 / 拉伸与“自动对齐”</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/karaoke-pitch-panel.png" alt="卡拉OK字幕页：音高显示面板" width="560">
  <br>
  <sub>卡拉OK字幕页：音高显示面板</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/enhance-confirm-all.png" alt="一键确认全部待确认读音" width="720">
  <br>
  <sub>一键确认全部待确认读音</sub>
</p>

</details>

### Nagimagi's PR 第02批改动（2026-12-09）

- **高音歌手专用分离预设**：针对女高音、演歌、日式高音动漫歌容易消不干净的问题，新增多款高音专用与“高音增强”预设；默认分离模式改为只消主唱、保留和声的 `karaoke-roformer`。
- **极简模式新增「只分离人声」**：不用准备歌词，放进视频（或视频 + 无损音频）就能一键导出消音伴奏视频或纯伴奏音频。

<details>
<summary>截图（3 张）</summary>

<p align="center">
  <img src="docs/images/changelog/enhance-presets-hi.png" alt="高音域与“高音增强”分离预设" width="560">
  <br>
  <sub>高音域与“高音增强”分离预设</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/enhance-presets.png" alt="分离预设（默认 karaoke-roformer，含 Demucs 合并伴奏说明）" width="560">
  <br>
  <sub>分离预设（默认 karaoke-roformer，含 Demucs 合并伴奏说明）</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/simple-separate-mode.png" alt="极简模式：只分离人声" width="560">
  <br>
  <sub>极简模式：只分离人声</sub>
</p>

</details>

### Nagimagi's PR 第01批改动（2026-12-07）

- **前奏间奏自动保留原曲器乐**：做伴唱视频时，超过 8 秒没人唱的前奏、间奏、尾奏会自动用回原曲（也可手动改时间段），防止二胡、萨克斯等乐器被误消掉，同时会自动复核避免把拖长音误当成间奏。
- **画面叠加演唱音高线**：导出视频时可选显示像 KTV 一样的实时音高曲线和音名。
- **打轴微调与导入改进**：支持框定单句范围重新对齐、点“一键对齐”消除字间重叠；改一个词的读音可顺带批量改完整首歌里的相同词，歌词自带括号注音如 `宿敵(ライバル)` 会自动采用；设置里可填方言提示、自选默认导出文件夹；支持导入菁彩声（AV3A）视频，复制平台歌词时也会自动清理多余空行和署名。

<details>
<summary>截图（5 张）</summary>

<p align="center">
  <img src="docs/images/changelog/karaoke-splice.png" alt="烧录：无人声段保留原曲" width="560">
  <br>
  <sub>烧录：无人声段保留原曲</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/karaoke-burn-pitch.png" alt="烧录：显示音高曲线和音名" width="560">
  <br>
  <sub>烧录：显示音高曲线和音名</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/review-line-detail.png" alt="人工检查：局部重跑与一键对齐" width="560">
  <br>
  <sub>人工检查：局部重跑与一键对齐</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/review-compare-tab.png" alt="“对比”标签（候选 + 局部重跑）" width="560">
  <br>
  <sub>“对比”标签（候选 + 局部重跑）</sub>
</p>

<p align="center">
  <img src="docs/images/changelog/readings-apply-same.png" alt="修改读音：相同的词一起改" width="560">
  <br>
  <sub>修改读音：相同的词一起改</sub>
</p>

</details>

</details>

## 文档

- **[使用教程](docs/tutorial.md)**：极简模式、详细模式、设置和常见问题，附截图。
- **[HTTP API](docs/api.md)**：所有接口、参数和返回值，以及用脚本提交任务的例子。
- [技术说明](docs/technical.md)：时间与数据约定、对齐算法、命令行、开发。

## UI 设计参考

前端（`frontend/src`，构建产物由 `kara-align serve` / `milikara serve` 从 `kara_align/web/static` 提供）遵循 [VoltAgent/awesome-design-md](https://github.com/VoltAgent/awesome-design-md) 中 **Linear** 的 [DESIGN.md](https://github.com/VoltAgent/awesome-design-md/blob/main/design-md/linear.app/DESIGN.md) 原则。该仓库只作设计参考：不引入运行时依赖，也不复制其中的字体或素材；落地时使用本项目的语义 token（`frontend/src/index.css`）。

- **单一强调色**：`--c-accent` 只用于主 CTA、焦点环和激活态；普通工具条按钮用 `secondary` / `outline` / `ghost`。
- **表面阶梯 + 发丝边框**：`canvas → surface → surface-2 → surface-3`，1px `line` / `line-strong`；不用装饰性渐变、聚光灯卡片或大面积阴影。
- **4px 间距体系**：4 / 8 / 12 / 16 / 24；密集工具条用 6–8px 间距。
- **圆角阶梯**：按钮/输入 8px（`rounded-lg`），面板/卡片 12px（`rounded-xl`），标签与分段条 6–8px；不用胶囊按钮。
- **紧凑排版**：正文 12.5–13px，标题 17px/600（`tracking-[-0.01em]`），元信息标签 11px/500 + `0.06–0.08em` 字距；时间与 ID 用等宽字体（`font-mono` + `.tabular`）。
- **自适应靠换行，不靠压缩**：工具条 `flex-wrap`，标签 `whitespace-nowrap`；窄屏隐藏非必要的顶栏操作，而不是让内容溢出。
- **只用设计系统原语**：优先组合 `frontend/src/components/ui` 中的组件；需要新样式时给原语加 variant（例如人工检查用的 `Tabs variant="solid"`），不要写一次性颜色/圆角。

修改前端界面前请先阅读 skill [`.github/skills/ui-design-language/SKILL.md`](.github/skills/ui-design-language/SKILL.md)，其中包含 token 映射、规则和验证步骤。

## 许可与说明

- MiliKara 本身的代码以 [MIT 协议](LICENSE) 发布。它使用的第三方依赖、模型和工具（如 PyTorch、transformers、python-audio-separator、ffmpeg 等）各自遵循它们自己的许可。
- 默认的对齐模型 [`NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn`](https://huggingface.co/NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn) 的许可是 **CC-BY-NC-SA-4.0（非商用）**；人声分离使用 [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) 和它的模型，许可以上游为准。
- 音频、视频和项目文件只保存在本机。只有这些情况会联网：第一次下载模型、从音乐链接获取歌词、AI 注音（歌词会发给你选择的 AI 服务），以及检查新版本（只读取 GitHub 上最新版本的版本号，可以在设置里关闭）。
- 请只处理你有权使用的音视频和歌词。
