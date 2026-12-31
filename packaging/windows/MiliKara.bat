@echo off
rem MiliKara launcher (portable Windows build).
rem   Double-click: starts the WebUI and opens it in the browser; close this window to stop.
rem   MiliKara.bat <command> ...: runs the command line tool, e.g.  MiliKara.bat --help
rem (ASCII only: cmd.exe reads batch files in the console code page.)
setlocal
set "APP=%~dp0"
set "AUDIO_SEPARATOR_MODEL_DIR="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONHOME="
set "PYTHONPATH="
set "VIRTUAL_ENV="
set "PY=%APP%python\python.exe"

if not exist "%APP%install-mode.json" goto mode_portable

set "_MK_MODE=unreadable"
set "_MK_CLEAR_MODELS=1"
set "_MK_CLEAR_HOME=0"
set "_MK_MANAGED=0"
if defined KARA_ALIGN_HOME set "_MK_CLEAR_HOME=1"
if exist "%PY%" goto parse_mode_py
goto parse_mode_ps

:parse_mode_py
set "_MK_PY=import json,os,pathlib|def _sp(s):| return ('\\\\'+s[8:]) if s.startswith('\\\\?\\UNC\\') else (s[4:] if s.startswith('\\\\?\\') else s)|def _ov(a,b):| try:|  pa=pathlib.Path(os.path.realpath(str(pathlib.Path(a).expanduser()))).resolve()|  pb=pathlib.Path(os.path.realpath(str(pathlib.Path(b).expanduser()))).resolve()|  na=pathlib.Path(os.path.normcase(_sp(str(pa))))|  nb=pathlib.Path(os.path.normcase(_sp(str(pb))))|  return na==nb or na.is_relative_to(nb) or nb.is_relative_to(na)| except Exception:|  return True|def _rm(p):| try:|  d=json.loads(open(p,'r',encoding='utf-8-sig').read())|  return isinstance(d,dict) and str(d.get('runtime_mode','')).strip().lower()=='managed'| except Exception:|  return False|app=os.environ.get('APP','')|bundle=os.path.join(app,'models')|cm=1 if os.environ.get('KARA_ALIGN_MODELS') else 0|ch=1 if os.environ.get('KARA_ALIGN_HOME') else 0|try:| m_env=os.environ.get('KARA_ALIGN_MODELS','')| cm=1 if (m_env and _ov(m_env,bundle)) else 0| h_env=os.environ.get('KARA_ALIGN_HOME','')| ch=1 if (h_env and _ov(h_env,bundle)) else 0|except Exception:| pass|mg=1 if (os.path.isfile(os.path.join(app,'runtimes.json')) or _rm(os.path.join(app,'install-mode.json')) or _rm(os.path.join(app,'version.json'))) else 0|mode='unreadable'|try:| raw=open(os.path.join(app,'install-mode.json'),'r',encoding='utf-8-sig').read()|except Exception:| mode='unreadable'|else:| try:|  data=json.loads(raw)| except Exception:|  mode='corrupt'| else:|  val=data.get('install_mode') if isinstance(data,dict) else None|  low=val.strip().lower() if isinstance(val,str) else ''|  mode=low if low in ('installed','portable') else 'unrecognized'|print(f'{mode} {cm} {ch} {mg}')"
for /f "usebackq tokens=1,2,3,4" %%A in (`call "%PY%" -I -B -c "import os;exec(os.environ['_MK_PY'].replace('|',chr(10)))" 2^>nul`) do (
    set "_MK_MODE=%%A"
    set "_MK_CLEAR_MODELS=%%B"
    set "_MK_CLEAR_HOME=%%C"
    set "_MK_MANAGED=%%D"
)
goto apply_mode

:parse_mode_ps
set "_MK_PS=$app=$env:APP; $bundle=Join-Path $app 'models'; function Exp([string]$p){ if($p -eq '~' -or $p.StartsWith('~\') -or $p.StartsWith('~/')){ $h=if($env:USERPROFILE){$env:USERPROFILE}else{$HOME}; if($p.Length -eq 1){return $h}; return Join-Path $h $p.Substring(2) }; return $p }; function Res([string]$p){ $f=[IO.Path]::GetFullPath((Exp $p)); for($d=0;$d -lt 8;$d++){ $cur=$f; $tail=@(); $hit=$false; while($cur){ $it=Get-Item -LiteralPath $cur -Force -ErrorAction SilentlyContinue; if($it -and $it.LinkType -and $it.Target){ $t=@($it.Target)[0]; if(-not [IO.Path]::IsPathRooted($t)){ $t=Join-Path (Split-Path -Parent $cur) $t }; $nf=$t; foreach($seg in $tail){ $nf=Join-Path $nf $seg }; $f=[IO.Path]::GetFullPath($nf); $hit=$true; break }; $par=Split-Path -Parent $cur; if(-not $par -or $par -eq $cur){ break }; $tail=@((Split-Path -Leaf $cur))+$tail; $cur=$par }; if(-not $hit){ break } }; if($f.StartsWith('\\?\UNC\')){ $f='\\'+$f.Substring(8) } elseif($f.StartsWith('\\?\')){ $f=$f.Substring(4) }; $f=$f.TrimEnd('\','/'); return $f.ToLowerInvariant() }; function Ov([string]$a,[string]$b){ try { $na=Res $a; $nb=Res $b; return ($na -eq $nb) -or $na.StartsWith($nb+'\') -or $nb.StartsWith($na+'\') } catch { return $true } }; function IsMg([string]$p){ try { $o=ConvertFrom-Json -InputObject ([IO.File]::ReadAllText($p)) -ErrorAction Stop; return ($o -is [pscustomobject]) -and ($o.PSObject.Properties.Name -ccontains 'runtime_mode') -and ($o.runtime_mode -is [string]) -and ($o.runtime_mode.Trim().ToLowerInvariant() -eq 'managed') } catch { return $false } }; $cm=if($env:KARA_ALIGN_MODELS){ if(Ov $env:KARA_ALIGN_MODELS $bundle){1}else{0} } else {0}; $ch=if($env:KARA_ALIGN_HOME){ if(Ov $env:KARA_ALIGN_HOME $bundle){1}else{0} } else {0}; $mg=if((Test-Path -LiteralPath (Join-Path $app 'runtimes.json')) -or (IsMg (Join-Path $app 'install-mode.json')) -or (IsMg (Join-Path $app 'version.json'))){1}else{0}; $mode='unreadable'; try { $raw=[IO.File]::ReadAllText((Join-Path $app 'install-mode.json')) } catch { Write-Output ('unreadable '+$cm+' '+$ch+' '+$mg); return }; try { $j=ConvertFrom-Json -InputObject $raw -ErrorAction Stop } catch { Write-Output ('corrupt '+$cm+' '+$ch+' '+$mg); return }; if(($j -is [pscustomobject]) -and ($j.PSObject.Properties.Name -ccontains 'install_mode') -and ($j.install_mode -is [string])){ $v=$j.install_mode.Trim().ToLowerInvariant(); if($v -eq 'installed' -or $v -eq 'portable'){ $mode=$v } else { $mode='unrecognized' } } else { $mode='unrecognized' }; Write-Output ($mode+' '+$cm+' '+$ch+' '+$mg)"
for /f "usebackq tokens=1,2,3,4" %%A in (`call "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command "& ([scriptblock]::Create($env:_MK_PS))" 2^>nul`) do (
    set "_MK_MODE=%%A"
    set "_MK_CLEAR_MODELS=%%B"
    set "_MK_CLEAR_HOME=%%C"
    set "_MK_MANAGED=%%D"
)
goto apply_mode

:apply_mode
if /i "%_MK_MODE%"=="portable" goto mode_portable
if /i "%_MK_MODE%"=="unreadable" >&2 echo [MiliKara] Warning: failed to read install-mode.json; treating bundled models as read-only.
if /i "%_MK_MODE%"=="corrupt" >&2 echo [MiliKara] Warning: corrupt install-mode.json; treating bundled models as read-only.
if /i "%_MK_MODE%"=="unrecognized" >&2 echo [MiliKara] Warning: unrecognized install-mode.json; treating bundled models as read-only.
set "KARA_ALIGN_BUNDLED_MODELS=%APP%models"
if "%_MK_CLEAR_MODELS%"=="1" (
    >&2 echo [MiliKara] Warning: KARA_ALIGN_MODELS overlaps read-only bundled models; clearing override.
    set "KARA_ALIGN_MODELS="
)
if "%_MK_CLEAR_HOME%"=="1" (
    >&2 echo [MiliKara] Warning: KARA_ALIGN_HOME overlaps read-only bundled models; clearing override.
    set "KARA_ALIGN_HOME="
)
goto mode_done

:mode_portable
set "KARA_ALIGN_MODELS=%APP%models"
set "KARA_ALIGN_BUNDLED_MODELS="

:mode_done
set "_MK_MODE="
set "_MK_CLEAR_MODELS="
set "_MK_CLEAR_HOME="
set "_MK_PY="
set "_MK_PS="
ver >nul
set "KARA_ALIGN_FONTS=%APP%fonts"
set "KARA_ALIGN_FFMPEG=%APP%ffmpeg\bin\ffmpeg.exe"
set "PATH=%APP%ffmpeg\bin;%PATH%"
set "FONTCONFIG_FILE=%APP%ffmpeg\etc\fonts\fonts.conf"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"

set "ENTRY=kara_align.cli"
if defined KARA_ALIGN_BUNDLED_MODELS if "%_MK_MANAGED%"=="1" set "ENTRY=kara_align.runtime_a cli"
if not "%ENTRY%"=="kara_align.cli" set "PYTHONSAFEPATH=1"
set "_MK_MANAGED="
if not "%~1"=="" goto cli

title MiliKara
set "OPEN=--open"
if defined MILIKARA_NO_BROWSER set "OPEN="
if defined KIRAKARA_NO_BROWSER set "OPEN="
"%PY%" -I -B -X utf8 -m %ENTRY% serve --port auto %OPEN%
if errorlevel 1 pause
exit /b

:cli
if "%ENTRY%"=="kara_align.cli" goto legacy_cli
"%PY%" -I -B -X utf8 -m %ENTRY% %*
exit /b %errorlevel%

:legacy_cli
"%PY%" -m kara_align.cli %*
exit /b %errorlevel%
