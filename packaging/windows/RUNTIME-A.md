# Windows x64 独立运行环境（A2）

本轮为本地预检（当前最新开发预检候选 `a2-p2-dev-nv-preflight`）。给 AMD 的输入是同一源码和同一 wheel。仅有 CUDA 清单时不能作为跨机候选。保留 R12 安装和历史标签。工作流手动选 runtime-a 只生成构建输入，旧发布流程会写远端，勿用于本轮。

- 宿主、CLI 与推理子进程统一设置 `PYTHONDONTWRITEBYTECODE=1`、`PYTHONSAFEPATH=1`，并将 `PYTHONPYCACHEPREFIX` 与 `NUMBA_CACHE_DIR` 重定向到用户目录 `cache/pycache` 与 `cache/numba`，避免向安装目录或已校验的 GPU 运行时树写入 `.pyc` / `.nbc` / `.nbi` 缓存。
- Windows 文件操作支持超过 260 字符的长路径，清理仅针对带归属记录的目录且拒绝跟随重解析点/目录联接。
- 基座版本变更（升级/回退）后自动切回内置 CPU，并在「设置 → 运行环境」提供旧版遗留加速包的一键清理入口。
- AMD ROCm 打包校验要求全部 11 个目标架构同时具备 `torch` 与 `rocm-sdk` 对应包及家族共享包（`gfx110x`、`gfx115x`、`gfx12-0`）。

## 构建输入

在新的短路径目录中用 PowerShell 7，启用 MSVC x64 开发环境，PATH 提供 uv、Python 3.12、Node 24、Rust MSVC、Inno Setup 6 和带 libass 的 FFmpeg。先验签交接清单。以下命令均预期退出 0。生成的文件在仓库外。示例中的目录按本机安排修改。

~~~powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:PYTHONUTF8 = '1'
git clone --branch feature/windows-runtime-a .\milikara-a2-p1b.bundle src
Set-Location src
git fsck --full --no-dangling
git merge-base --is-ancestor fa875ec24efcbfff5b82174fa73cb75f1564c454 HEAD
git rev-parse HEAD "HEAD^{tree}"
$work = (Resolve-Path ..).Path
$env:KARA_ALIGN_HOME = "$work\h"
$env:TEMP = $env:TMP = (New-Item -ItemType Directory "$work\tmp").FullName
uv venv --python 3.12.9 .venv
uv pip install --python .venv -e ".[dev]"
$py = "$PWD\.venv\Scripts\python.exe"
& $py packaging/fetch_fonts.py
& $py -B -m pytest -q -rs -p no:cacheprovider
npm --prefix frontend ci
npm --prefix frontend run build
cargo test --locked --manifest-path desktop/src-tauri/Cargo.toml
cargo build --locked --release --manifest-path desktop/src-tauri/Cargo.toml
uv build --wheel --out-dir ../out
$wheel = (Get-Item ../out/milikara-*.whl).FullName
$hostExe = (Get-Item desktop/src-tauri/target/release/MiliKara.exe).FullName
~~~

若设置了 CARGO_TARGET_DIR，按其实际位置取 release/MiliKara.exe。其他端直接使用 DEV 提供的 wheel，复算 SHA-256，勿各自重建。离线可用已核对的 R12 字体缓存。Git 默认换行设置可能影响 wheel 内容。

## 两种独立依赖树

本地复用已测的 R12 独立构建缓存。缓存位置包含 python/python.exe、VC DLL、Lib/site-packages 以及基座所需的 fonts、models、ffmpeg。不可用 venv 或用户安装作缓存。先核对来源和文件清单。新包只从自己的树加载。以下示例按需选取对应端命令，缓存由构建者在本机指定。

~~~powershell
$nv = $env:MK_NV_CACHE
uv pip install --no-deps --target ../cputorch "torch==2.11.0+cpu" --index-url https://download.pytorch.org/whl/cpu
& $py -B packaging/windows/stage_runtime.py cpu $nv ../base --cpu-torch ../cputorch
& $py -B packaging/windows/stage_runtime.py cuda $nv ../nv
& $py -B packaging/windows/runtime_build.py cuda ../nv $wheel ../out --build a2-p1 --card 0
~~~

AMD 端在 Radeon 上用原工作流的完整独立 CPython 3.12.14 缓存。没有现成的 ROCm 环境时先在全新独立 Python 中准备以下算子及项目依赖。按工作流补 VC DLL，移除开发目录后将缓存路径设为 MK_AMD_CACHE。本轮尚未实测这条 AMD 命令，需在本机记录精确解析、验证 11 个目标和共用 SDK。

~~~powershell
$amd = $env:MK_AMD_CACHE
$ap = Join-Path $amd 'python\python.exe'
$targets = 'device-gfx1030,device-gfx1100,device-gfx1101,device-gfx1102,device-gfx1103,device-gfx1150,device-gfx1151,device-gfx1152,device-gfx1153,device-gfx1200,device-gfx1201'
uvx --from pip pip --python $ap install --no-compile "torch[$targets]==2.15.0+rocm10.2.0" "torchvision==0.29.2+rocm10.2.0" --index-url https://stable.repo.amd.com/rocm/whl-next/
uvx --from pip pip --python $ap install --no-compile ".[ml,separation]"
& $py -B packaging/windows/stage_runtime.py rocm $amd ../amd
& $py -B packaging/windows/runtime_build.py rocm ../amd $wheel ../out --build a2-p1 --card 0
~~~

runtime_build 自动检测 NMS、矩阵和同步，输出版本锁、逐文件摘要、ZIP 分卷及清单。每卷默认 1,900,000,000 字节。全包仅含 python/。锁摘要针对已部署文件，无法代替上游 wheel 供应链签名。已核对应用的干净构建树重复运行时可用 --prepared，输出请另建空目录。生产构建只允许在构建时重复传入 --source https://受控主机/目录/，服务端需直接返回文件且支持强 ETag。客户端拒绝重定向。本机预检没有配置公网源。

## 固定摘要和封装

DEV 先核对各端的产物，把两端文件放在 out，传入两个 --manifest 参数。本机预检仅有第一个。安装程序版本标识独立于加速包 ID。本机 P1b 只更改了启动器和外壳，复用相同 wheel。更改 wheel 后必须重新生成包、摘要和候选 ID。

~~~powershell
& $py -B packaging/windows/runtime_build.py cpu ../base $wheel ../out --build a2-p1 --host $hostExe --manifest ../out/cuda-a2-p1.json
& $py -B packaging/windows/build_installer.py ../base ../out --variant cpu --version v1.3.0-a2-p1b
~~~

双端构建在第一行末尾附加 --manifest ../out/rocm-a2-p1.json。安装程序 EXE 和 BIN 同目录运行，选择空目录。A2 使用独立卸载 ID 与快捷方式。用户数据仍在原来的用户目录，先备份，测试务必另设短 KARA_ALIGN_HOME。升级前卸载旧基座或另选空目录。本轮跳过旧 app-overlay 并拒绝热更新及其回退，使用完整安装器。别直接运行受信目录以外的 Python。

## 测试及救援

~~~powershell
openssl req -x509 -newkey rsa:2048 -nodes -days 1 -keyout ../tmp/test.key -out ../tmp/test.crt -subj '/CN=127.0.0.1' -addext 'subjectAltName=IP:127.0.0.1'
& $py -B packaging/windows/test_transfer.py ../out/cuda-a2-p1.json ../received ../tmp/test.crt ../tmp/test.key
$env:HF_HUB_OFFLINE = $env:TRANSFORMERS_OFFLINE = '1'
$env:SMOKE_SEPARATION = '1'
$app = $env:MK_TEST_INSTALL
& "$app\python\python.exe" -B -X utf8 packaging/smoke_test.py $app "$work\sm"
& "$app\MiliKara.bat" --check-runtime
& "$app\MiliKara.exe" --check-runtime
& "$app\MiliKara.exe"
~~~

测试服务自行启停，只在回环地址监听，显式信任本次证书，不修改系统证书库。received 必须尚不存在。不要交付私钥。该测试覆盖网络传输层，桌面端另测。打开「设置 → 运行环境」，选择含清单及全部分卷的目录，核对目标卡，预检后保存并启用。切回 CPU 后可移除。关掉桌面再运行 BAT。运行环境管理器独占当前实例，诊断查询可读取已提交状态。若某次启动中断，下次冷启动按 CPU 救援。关闭所有实例后运行下列命令。

~~~powershell
& "$app\MiliKara.exe" --force-cpu
& "$app\MiliKara.bat" --force-cpu --version
~~~

CPU broker 仅通过匿名管道与宿主交互，不在命令行上传凭据。选择按规范化基座路径的实例标识放在用户目录 gpu-runtime 下。桌面使用 42 重启，只有身份匹配后才提交。任务的 86 表示 ROCm 回退，不能触发环境切换。check-runtime 的 inference_verified 为 false，实际推理以任务日志为准。应用外壳和命令行均禁用旧覆盖层及工作目录注入。Windows 安装包没有商业签名。本轮仅供隔离测试。
