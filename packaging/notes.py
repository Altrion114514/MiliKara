"""The 使用说明.txt of a portable package, for one platform and variant.

    python packaging/notes.py windows cuda v1.1.0 out.txt     (cpu / cuda / rocm)
    python packaging/notes.py macos - v1.1.0 out.txt

Used by the packaging workflows and for the updater's app package (which carries the notes of every
variant, so an updated folder gets the new text too).  Written with CRLF and a BOM on Windows
(Notepad), plain UTF-8 on macOS.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = {
    ("windows", "cpu"): ("CPU 版", "- 这个版本只用 CPU 计算：人声分离比显卡版慢（一首歌约需几分钟到十几分钟）。有 NVIDIA 显卡时建议用显卡版。"),
    ("windows", "cuda"): ("NVIDIA 显卡版", "- 这个版本用 NVIDIA 显卡（CUDA 12.8）加速人声分离和对齐：需要 GeForce GTX 16 / RTX 20 系列或更新的显卡，\n"
                                         "  以及 570 或更新版本的显卡驱动。没有合适的显卡时自动改用 CPU（较慢）。"),
    ("windows", "rocm"): ("AMD 显卡版", "- 这个版本用 AMD 显卡（ROCm）加速人声分离和对齐：支持 Radeon RX 7000 / 9000 系列、RX 6800 / 6900，\n"
                                         "  以及 Ryzen 的 780M / 760M、Ryzen AI 300 系列（880M / 890M 等）和 Ryzen AI Max 核显；请把显卡驱动更新到最新。\n"
                                         "  同时有核显和独立显卡时使用独立显卡。显卡用不了时改用 CPU，但比 CPU 版慢很多，这时请改用 CPU 版。"),
    ("macos", None): ("", ""),
}


def render(platform: str, variant: str | None, version: str) -> str:
    label, note = VARIANTS[(platform, variant if platform == "windows" else None)]
    text = (HERE / platform / "使用说明.txt").read_text(encoding="utf-8")
    return text.replace("@VERSION@", version).replace("@VARIANT_LABEL@", label).replace("@VARIANT_NOTE@", note)


def installed_notes(version: str) -> str:
    text = render("windows", "cpu", version)
    return (text.split("   绿色便携版")[0] +
            "2. 内置 CPU 可离线分离、对齐和烧录。设置 → 运行环境 → 选择加速包，下载或导入含清单和分卷的目录。预检后保存项目并确认重启。\n"
            "3. 退出桌面后可用 MiliKara.bat --help。启动异常时运行 MiliKara.exe --force-cpu。\n"
            "4. 项目、设置和加速包在用户目录 .kara_align 或 KARA_ALIGN_HOME 下。卸载前可在设置切回 CPU 并移除加速包。\n"
            "5. 更新请使用完整安装程序和空目录，不要混装旧版。需要 Microsoft Edge WebView2。\n\n四、许可"
            + text.split("四、许可")[1])


def render_macos_dmg(version: str) -> str:
    return f"""MiliKara（macOS · Apple 芯片）桌面安装版  {version}
======================================================

用一首歌和它的歌词，做出逐字扫光的日语卡拉OK视频。
项目主页和完整教程：https://github.com/BilyHurington/MiliKara

一、安装与首次打开
1. 将本磁盘映像窗口中的「MiliKara」图标拖入旁边的「Applications（应用程序）」文件夹。
2. 由于本项目为免费开源软件（未购买 Apple 付费商业公证），首次从网络下载打开时，macOS 会提示“无法验证开发者 / 未打开 MiliKara”：
   - 最简方法：拖入应用程序后，直接双击本窗口里的「首次打开修复（解除系统拦截）.command」，按提示完成即可；
   - 或在「系统设置 → 隐私与安全性」底部点击「仍要打开」。
   完成一次后，今后在启动台（Launchpad）或应用程序中直接点击图标即可秒开。

二、说明
- 需要：Apple 芯片的 Mac（M1 及以后），macOS 14.8.5（Sonoma）或更新版本（含 macOS 15、26）。
- 开箱离线可用：应用内已自带 Python 运行环境、ffmpeg（含 libass 字幕渲染）、中日文字体 Noto Sans CJK、彩色 Emoji 字体，以及默认对齐模型和卡拉OK MelBand RoFormer（karaoke-roformer）人声分离模型。
- 数据与模型安全保留：你的打轴项目、字幕预设，以及后续在软件里额外下载的其他分离/听音模型均保存在用户目录 ~/.kara_align 下。日后拖入新版 MiliKara.app 覆盖升级时，已有项目和额外下载的 10GB+ 模型均不会丢失。
- 一键增量热更新：有新版本时，可在软件「设置 → 关于/更新」中点击“一键增量更新”（通常仅需下载约 1 MB 程序包，自动重启生效）。
- 命令行入口：/Applications/MiliKara.app/Contents/MacOS/milikara-cli --help

三、许可
- MiliKara 本身：MIT；对齐模型：CC-BY-NC-SA-4.0（非商用）；自带字体：SIL OFL 1.1；ffmpeg：GPL v3。
- 请只处理你有权使用的音视频和歌词。
"""


def encode(platform: str, text: str) -> bytes:
    if platform == "windows":
        return "﻿".encode() + text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
    return text.encode("utf-8")


def main() -> None:
    platform, variant, version, out = sys.argv[1:5]
    Path(out).write_bytes(encode(platform, render(platform, None if variant == "-" else variant, version)))


if __name__ == "__main__":
    main()
