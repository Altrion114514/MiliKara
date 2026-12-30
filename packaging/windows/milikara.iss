; Inno Setup 6 installer script for MiliKara (Windows x64: CPU / CUDA / ROCm).
; Invoked by packaging/windows/build_installer.py via ISCC.exe.

#ifndef MyAppVersion
  #define MyAppVersion "1.3.0"
#endif
#ifndef MyAppVersionNumeric
  #define MyAppVersionNumeric "1.3.0.0"
#endif
#ifndef MyVariant
  #define MyVariant "cpu"
#endif
#ifndef MySourceDir
  #define MySourceDir "..\..\build\MiliKara"
#endif
#ifndef MyMarkerDir
  #define MyMarkerDir "..\..\build\marker"
#endif
#ifndef MyOutputDir
  #define MyOutputDir "..\..\build\dist"
#endif
#ifndef MyOutputBaseName
  #define MyOutputBaseName "MiliKara-setup"
#endif
#ifndef MyIconFile
  #define MyIconFile "..\..\desktop\src-tauri\icons\icon.ico"
#endif
#ifndef ForceSpanning
  #define ForceSpanning "0"
#endif
#ifndef MyLzmaBlockThreads
  #define MyLzmaBlockThreads "4"
#endif
#ifndef MyLzmaBlockSize
  #define MyLzmaBlockSize "131072"
#endif

[Setup]
#ifdef RuntimeA
AppId={{289B6BD7-250B-436E-9DB9-FBD3587BE445}
#define AppFolder "MiliKara A"
#else
AppId={{8D4F6E2A-5B91-4C7E-9A34-61F02C9E1B45}
#define AppFolder "MiliKara"
#endif
AppName=MiliKara
AppVersion={#MyAppVersion}
VersionInfoVersion={#MyAppVersionNumeric}
AppPublisher=MiliKara Contributors
AppPublisherURL=https://github.com/BilyHurington/MiliKara
AppSupportURL=https://github.com/BilyHurington/MiliKara
AppUpdatesURL=https://github.com/BilyHurington/MiliKara/releases
DefaultDirName={autopf}\{#AppFolder}
DefaultGroupName=MiliKara
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#MyOutputDir}
OutputBaseFilename={#MyOutputBaseName}
SetupIconFile={#MyIconFile}
UninstallDisplayIcon={app}\MiliKara.exe
UninstallDisplayName=MiliKara ({#MyVariant})
WizardStyle=modern
DisableProgramGroupPage=yes
CloseApplications=yes
Compression=lzma2/fast
CompressionThreads=auto
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMADictionarySize=65536
LZMABlockSize={#MyLzmaBlockSize}
LZMANumBlockThreads={#MyLzmaBlockThreads}
#if (MyVariant != "cpu") || (ForceSpanning == "1")
DiskSpanning=yes
DiskSliceSize=1990000000
SlicesPerDisk=1
#else
DiskSpanning=no
#endif

[Languages]
#if FileExists(AddBackslash(CompilerPath) + "Languages\ChineseSimplified.isl")
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
#endif
#if FileExists(AddBackslash(CompilerPath) + "Languages\Unofficial\ChineseSimplified.isl")
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\Unofficial\ChineseSimplified.isl"
#endif
Name: "english"; MessagesFile: "compiler:Default.isl"
#if FileExists(AddBackslash(CompilerPath) + "Languages\Japanese.isl")
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
#endif

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式(&D)"; GroupDescription: "附加图标:"

[Files]
; Full runtime from the verified portable build, excluding the portable-only updater script
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "更新.bat,update\*,install-mode.json"
; Mark this installation as "installed" so user-downloaded extra models & ~1 MB hot updates live in %USERPROFILE%\.kara_align
Source: "{#MyMarkerDir}\install-mode.json"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppFolder}"; Filename: "{app}\MiliKara.exe"; IconFilename: "{app}\MiliKara.exe"
Name: "{autodesktop}\{#AppFolder}"; Filename: "{app}\MiliKara.exe"; IconFilename: "{app}\MiliKara.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\MiliKara.exe"; Description: "立即启动 MiliKara"; Flags: nowait postinstall skipifsilent

[Code]
const
  WEBVIEW2_CLIENT_GUID = '{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
  WEBVIEW2_BOOTSTRAPPER_URL = 'https://go.microsoft.com/fwlink/p/?LinkId=2124703';

#ifdef RuntimeA
function IsDirEmpty(const Target: String): Boolean;
var
  Entry: TFindRec;
begin
  Result := True;
  if FindFirst(AddBackslash(Target) + '*', Entry) then
  begin
    try
      repeat
        if (Entry.Name <> '.') and (Entry.Name <> '..') then
        begin
          Result := False;
          Break;
        end;
      until not FindNext(Entry);
    finally
      FindClose(Entry);
    end;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if DirExists(ExpandConstant('{app}')) and not IsDirEmpty(ExpandConstant('{app}')) then
    Result := '请选择空目录。升级前请先卸载旧版并保留用户数据，禁止在已有 Python 环境中混装。';
end;
#endif

function HasWebView2Runtime(): Boolean;
var
  pv: String;
begin
  Result :=
    (RegQueryStringValue(HKLM64, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\' + WEBVIEW2_CLIENT_GUID, 'pv', pv) and (pv <> '') and (pv <> '0.0.0.0')) or
    (RegQueryStringValue(HKLM32, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\' + WEBVIEW2_CLIENT_GUID, 'pv', pv) and (pv <> '') and (pv <> '0.0.0.0')) or
    (RegQueryStringValue(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\' + WEBVIEW2_CLIENT_GUID, 'pv', pv) and (pv <> '') and (pv <> '0.0.0.0'));
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  BootstrapperPath: String;
  DownloadPage: TDownloadWizardPage;
  ResultCode: Integer;
begin
  if (CurStep = ssPostInstall) and (not HasWebView2Runtime()) then
  begin
    DownloadPage := CreateDownloadPage('补充系统窗口组件', '正在下载 Microsoft Edge WebView2 运行时（约 2 MB）…', nil);
    DownloadPage.Clear;
    DownloadPage.Add(WEBVIEW2_BOOTSTRAPPER_URL, 'MicrosoftEdgeWebview2Setup.exe', '');
    DownloadPage.Show;
    try
      try
        DownloadPage.Download;
        BootstrapperPath := ExpandConstant('{tmp}\MicrosoftEdgeWebview2Setup.exe');
        Exec(BootstrapperPath, '/silent /install', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
      except
        MsgBox('未能自动下载 Microsoft Edge WebView2 运行时。若启动界面空白，请从微软官网下载并安装 WebView2 Evergreen Runtime。', mbInformation, MB_OK);
      end;
    finally
      DownloadPage.Hide;
    end;
  end;
end;
