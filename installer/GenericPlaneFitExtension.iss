#ifndef ExtensionVersion
  #define ExtensionVersion "1.6.4"
#endif

[Setup]
AppId={{B658009D-8400-4336-A914-E3B89044D2F1}
AppName=Surface Analyzer Generic Plane Fit Extension
AppVersion={#ExtensionVersion}
AppPublisher=GCT
DefaultDirName={localappdata}\SurfaceRxyZxyAnalyzer\module_extensions\generic-plane-fit
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\release
OutputBaseFilename=SurfaceAnalyzer_GenericPlaneFitExtension_Setup_V{#ExtensionVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Files]
Source: "..\extensions\generic-plane-fit\extension.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\__init__.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\quality.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\engine.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\multisurface.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\module.py"; DestDir: "{app}"; Flags: ignoreversion

Source: "..\surface_analyzer\generic_fit\alignment.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\matrix_leveling.py"; DestDir: "{app}"; Flags: ignoreversion

Source: "..\surface_analyzer\generic_fit\workflow.py"; DestDir: "{app}"; Flags: ignoreversion

Source: "..\surface_analyzer\generic_fit\surface_math.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\measured_models.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\support_domain.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\surface_preview.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\rigid.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\rigid_dialog.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\surface_analyzer\generic_fit\rigid_solver.py"; DestDir: "{app}"; Flags: ignoreversion

[Messages]
WelcomeLabel2=Installs the optional generic 3D plane fitting module. Install Surface Analyzer V5.1.3 or later and restart it after installation.

