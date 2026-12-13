; ============================================================
;  EC-PhotoFix — instalador de Windows (Inno Setup 6)
;  Lo compila windows\build.ps1. Instala por usuario (sin admin).
; ============================================================
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "dist\ecphotofix"
#endif

[Setup]
; Registro del instalador en %TEMP% (Setup Log …txt), para revisar si una actualización no termina
SetupLogging=yes
AppId={{6F1A3C2E-5B7D-4E8A-9C1F-EC0F0F1C0001}
AppName=EC-PhotoFix
AppVersion={#AppVersion}
AppVerName=EC-PhotoFix {#AppVersion}
AppPublisher=Cesar Mugica
DefaultDirName={localappdata}\Programs\EC-PhotoFix
DefaultGroupName=EC-PhotoFix
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputBaseFilename=EC-PhotoFix-Setup-{#AppVersion}
SetupIconFile=..\src\web\img\ecphotofix.ico
UninstallDisplayIcon={app}\ecphotofix.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=force
RestartApplications=no

[Languages]
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "pt"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"

[CustomMessages]
es.TaskDesktop=Crear acceso directo «EC-PhotoFix» en el escritorio
en.TaskDesktop=Create an "EC-PhotoFix" desktop shortcut
pt.TaskDesktop=Criar atalho «EC-PhotoFix» na área de trabalho
es.GroupShortcuts=Accesos directos:
en.GroupShortcuts=Shortcuts:
pt.GroupShortcuts=Atalhos:
es.IconComment=Mejora tus imágenes con un clic
en.IconComment=Enhance your images in one click
pt.IconComment=Melhore suas imagens com um clique
es.IconUninstall=Desinstalar EC-PhotoFix
en.IconUninstall=Uninstall EC-PhotoFix
pt.IconUninstall=Desinstalar o EC-PhotoFix
es.RunApp=Abrir EC-PhotoFix
en.RunApp=Open EC-PhotoFix
pt.RunApp=Abrir o EC-PhotoFix

[Tasks]
Name: "desktopicon"; Description: "{cm:TaskDesktop}"; GroupDescription: "{cm:GroupShortcuts}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\EC-PhotoFix"; Filename: "{app}\ecphotofix.exe"; Comment: "{cm:IconComment}"
Name: "{group}\{cm:IconUninstall}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\EC-PhotoFix"; Filename: "{app}\ecphotofix.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ecphotofix.exe"; Description: "{cm:RunApp}"; Flags: nowait postinstall skipifsilent
; Actualización desde la app (instalador en silencio): volver a abrir EC-PhotoFix al terminar.
Filename: "{app}\ecphotofix.exe"; Parameters: "--after-update"; Flags: nowait; Check: WizardSilent

[InstallDelete]
; Los accesos del menú Inicio cambian de nombre según el idioma
Type: files; Name: "{group}\*.lnk"

[UninstallRun]
Filename: "{sys}\taskkill.exe"; Parameters: "/IM ecphotofix.exe /F"; Flags: runhidden; RunOnceId: "StopEcPhotoFix"
Filename: "{sys}\taskkill.exe"; Parameters: "/IM realesrgan-ncnn-vulkan.exe /F"; Flags: runhidden; RunOnceId: "StopRealEsrgan"

[UninstallDelete]
; Solo las copias de trabajo de EC-PhotoFix. Las imágenes que guardaste NO se tocan.
Type: filesandordirs; Name: "{localappdata}\EC-PhotoFix\trabajo"

[Code]
procedure CurStepChanged(CurStep: TSetupStep);
var R, I: Integer;
begin
  if CurStep = ssInstall then
  begin
    Exec(ExpandConstant('{sys}\taskkill.exe'), '/IM ecphotofix.exe /F', '', SW_HIDE, ewWaitUntilTerminated, R);
    { Esperar a que de verdad se cierre (si estaba usando la tarjeta de video tarda unos segundos);
      si no, sus archivos siguen ocupados, la actualización no se completa y la app no se vuelve a abrir. }
    for I := 1 to 60 do
    begin
      Exec(ExpandConstant('{cmd}'), '/C tasklist /FI "IMAGENAME eq ecphotofix.exe" /NH | find /I "ecphotofix.exe" >NUL', '', SW_HIDE, ewWaitUntilTerminated, R);
      if R <> 0 then Break;
      if I mod 10 = 0 then
        Exec(ExpandConstant('{sys}\taskkill.exe'), '/IM ecphotofix.exe /F', '', SW_HIDE, ewWaitUntilTerminated, R);
      Sleep(500);
    end;
    Exec(ExpandConstant('{sys}\taskkill.exe'), '/IM realesrgan-ncnn-vulkan.exe /F', '', SW_HIDE, ewWaitUntilTerminated, R);
  end;
  { El idioma del instalador es el idioma inicial de la app (luego se cambia en la app) }
  if CurStep = ssPostInstall then
  begin
    ForceDirectories(ExpandConstant('{localappdata}\EC-PhotoFix'));
    SaveStringToFile(ExpandConstant('{localappdata}\EC-PhotoFix\language.txt'), ActiveLanguage, False);
  end;
end;
