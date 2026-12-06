#ifndef ExtensionVersion
  #define ExtensionVersion "1.4.1"
#endif

[Setup]
AppId={{6a49d3e2-d80d-46e0-b8b5-516000000017}
AppName=Surface Analyzer VIG Test Image Extension
AppVersion={#ExtensionVersion}
AppPublisher=GCT
DefaultDirName={localappdata}\SurfaceRxyZxyAnalyzerVIGTest\module_extensions\vig-image
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\release
OutputBaseFilename=SurfaceAnalyzer_VigImageExtension_Setup_V{#ExtensionVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=Surface Analyzer VIG Test Image Extension

[Files]
Source: "..\extensions\vig-image\extension.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\extensions\vig-image\__init__.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\extensions\vig-image\engine.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\extensions\vig-image\module.py"; DestDir: "{app}"; Flags: ignoreversion

Source: "..\extensions\vig-image\matching_diagnostics.py"; DestDir: "{app}"; Flags: ignoreversion

[Messages]
WelcomeLabel2=Installs VIG image-plane analysis for Surface Analyzer V5.1.7 VIG Test.%n%nInstall the main application first. Close and restart Surface Analyzer after installing this extension.
