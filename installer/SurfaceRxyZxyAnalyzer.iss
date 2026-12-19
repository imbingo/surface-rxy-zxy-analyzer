#ifndef AppVersion
  #define AppVersion "5.2.0.1"
#endif

#define AppName "面型及Rxy分析工具"
#define AppPublisher "GCT"
#define AppExeName "SurfaceRxyZxyAnalyzer.exe"
#define AppIdValue "{{052d48fd-7fab-45bc-b78d-1efd35e50075}"

[Setup]
AppId={#AppIdValue}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} V{#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={autopf}\Surface Rxy ZXY Analyzer
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
OutputDir=..\release
OutputBaseFilename=SurfaceRxyZxyAnalyzer_Setup_V{#AppVersion}
SetupIconFile=..\assets\SurfaceRxyZxyAnalyzer.ico
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog commandline
CloseApplications=force
CloseApplicationsFilter=*.exe,*.dll
RestartApplications=no
UsePreviousAppDir=yes
UninstallDisplayIcon={app}\{#AppExeName}
SetupLogging=yes
VersionInfoVersion={#AppVersion}
VersionInfoCompany={#AppPublisher}
VersionInfoDescription={#AppName} 安装程序
VersionInfoProductName={#AppName}
VersionInfoProductVersion={#AppVersion}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务："; Flags: unchecked

[InstallDelete]
Type: filesandordirs; Name: "{app}\trial_modules"

[Files]
Source: "..\dist\SurfaceRxyZxyAnalyzer\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "启动{#AppName}"; Flags: nowait postinstall skipifsilent

[Code]
var
  InternalBackupPath: String;
  InternalLivePath: String;
  InternalInstallSucceeded: Boolean;

procedure RestoreInternalBackup();
begin
  if (InternalBackupPath <> '') and DirExists(InternalBackupPath) and (not InternalInstallSucceeded) then
  begin
    if DirExists(InternalLivePath) then
      DelTree(InternalLivePath, True, True, True);
    if not RenameFile(InternalBackupPath, InternalLivePath) then
      Log('Failed to restore previous _internal backup from ' + InternalBackupPath);
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  AppDir: String;
  ExePath: String;
begin
  Result := '';
  InternalBackupPath := '';
  InternalLivePath := '';
  InternalInstallSucceeded := False;

  AppDir := ExpandConstant('{app}');
  ExePath := AddBackslash(AppDir) + '{#AppExeName}';
  InternalLivePath := AddBackslash(AppDir) + '_internal';

  // Only manage _internal when upgrading an existing installation of this application.
  if FileExists(ExePath) and DirExists(InternalLivePath) then
  begin
    InternalBackupPath := AddBackslash(AppDir) + '_internal.prev';
    if DirExists(InternalBackupPath) then
      DelTree(InternalBackupPath, True, True, True);
    if not RenameFile(InternalLivePath, InternalBackupPath) then
    begin
      InternalBackupPath := '';
      Result := '检测到旧版程序组件 (_internal) 正在被占用，请先完全关闭面型及Rxy分析工具后再重试安装。';
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    if (InternalBackupPath <> '') and DirExists(InternalLivePath) then
    begin
      InternalInstallSucceeded := True;
      if DirExists(InternalBackupPath) then
        DelTree(InternalBackupPath, True, True, True);
    end;
  end;
end;

procedure DeinitializeSetup();
begin
  RestoreInternalBackup();
end;
