; Inno Setup script for the Boann Windows bundle (a signed, double-click installer
; in place of the zip the person unpacks by hand).
;
; It packages the folder that tools/build_bundle.py produces on Windows
;   dist\Boann-<version>-windows-x64\   (holds python\, app\, Boann.bat, READ ME FIRST.txt)
; into one installer that installs per-user (no admin prompt), adds Start-menu shortcuts,
; and uninstalls by removing the folder. Boann.bat finds python\ and app\ by its own path
; (%~dp0), so the whole folder is installed together and the launcher keeps working.
;
; .github/workflows/bundle.yml builds this on windows-latest AFTER build_bundle.py, only when
; the repository has the WINDOWS_CERT_PFX / WINDOWS_CERT_PASSWORD secrets; it signs the bundle
; binaries first, then builds and signs the installer. The version and the source/output
; folders are passed on the command line (absolute paths), e.g.:
;
;   iscc /DMyAppVersion=0.7.0 ^
;        /DSourceDir=C:\...\dist\Boann-0.7.0-windows-x64 ^
;        /DOutputDir=C:\...\dist ^
;        tools\boann.iss
;
; To build an UNSIGNED installer by hand, run the same iscc line without any signing; signing
; is done by the workflow with signtool, not here (SignTool is intentionally not configured in
; this script so there is no certificate reference committed).

#ifndef MyAppVersion
  #define MyAppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\Boann-" + MyAppVersion + "-windows-x64"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif
; AppPublisher should match the legal name on the code-signing certificate for SmartScreen
; reputation; override with /DAppPublisher="Legal Name" when that name is known.
#ifndef AppPublisher
  #define AppPublisher "Boann"
#endif

[Setup]
; A fixed AppId keeps upgrades and uninstall pointing at the same install across versions.
AppId={{8F4A1E6C-2B7D-4C3A-9E51-6D0B2F7A9C34}
AppName=Boann
AppVersion={#MyAppVersion}
AppVerName=Boann {#MyAppVersion}
AppPublisher={#AppPublisher}
VersionInfoVersion={#MyAppVersion}
DefaultDirName={autopf}\Boann
DefaultGroupName=Boann
DisableProgramGroupPage=yes
UninstallDisplayName=Boann {#MyAppVersion}
OutputDir={#OutputDir}
OutputBaseFilename=Boann-{#MyAppVersion}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
; "x64" is accepted by every Inno Setup 6.x (x64compatible needs >= 6.3); this bundle is
; x64 and does not target ARM64 emulation, so plain x64 is correct here.
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
; Per-user install: no admin prompt, installs under %LOCALAPPDATA%\Programs\Boann.
PrivilegesRequired=lowest
WizardStyle=modern

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\Boann"; Filename: "{app}\Boann.bat"; WorkingDir: "{app}"; Comment: "Boann flood study app"
Name: "{group}\Uninstall Boann"; Filename: "{uninstallexe}"
Name: "{autoprograms}\Boann"; Filename: "{app}\Boann.bat"; WorkingDir: "{app}"; Comment: "Boann flood study app"

[Run]
Filename: "{app}\Boann.bat"; Description: "Start Boann now"; Flags: nowait postinstall skipifsilent
