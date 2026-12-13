; Inno Setup script - turns dist\LiveCaptionTranslator into a normal Windows installer.
; Build:  ISCC.exe /DMyAppVersion=1.0.0 installer\LiveCaptionTranslator.iss

#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif

[Setup]
AppId={{7D3F1B52-9A6E-4C0B-8E4D-2B5A91C6F3A8}
AppName=Live Caption Translator
AppVersion={#MyAppVersion}
AppPublisher=Live Caption Translator
DefaultDirName={autopf}\Live Caption Translator
DefaultGroupName=Live Caption Translator
DisableProgramGroupPage=yes
OutputDir=..\installer-output
OutputBaseFilename=LiveCaptionTranslator-Setup-{#MyAppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
UninstallDisplayIcon={app}\LiveCaptionTranslator.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; Flags: unchecked

[Files]
Source: "..\dist\LiveCaptionTranslator\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Live Caption Translator"; Filename: "{app}\LiveCaptionTranslator.exe"
Name: "{autodesktop}\Live Caption Translator"; Filename: "{app}\LiveCaptionTranslator.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\LiveCaptionTranslator.exe"; Description: "Launch Live Caption Translator"; Flags: nowait postinstall skipifsilent
