# ============================================================
#  EC-PhotoFix — genera el instalador de Windows
#  Lo corre GitHub Actions (ver .github/workflows/windows-installer.yml).
#  A mano: Python 3.12 + PyInstaller + Pillow + pillow-heif + onnxruntime-directml + numpy + Inno Setup 6, y:
#    powershell -ExecutionPolicy Bypass -File .\windows\build.ps1
#  Resultado: windows\out\EC-PhotoFix-Setup-<versión>.exe
# ============================================================
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$scriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = (Resolve-Path (Join-Path $scriptDir '..')).Path
$srcRoot     = Join-Path $projectRoot 'src'

function Invoke-Checked([string]$FilePath, [string[]]$ArgumentList = @()) {
  & $FilePath @ArgumentList
  if ($LASTEXITCODE -ne 0) { throw "$FilePath terminó con código $LASTEXITCODE" }
}

$version = (Select-String -Path (Join-Path $srcRoot 'ecphotofix_server.py') -Pattern '^APP_VERSION = "(.+)"').Matches[0].Groups[1].Value
Write-Host "EC-PhotoFix $version" -ForegroundColor Cyan

$distDir = Join-Path $scriptDir 'dist'
$outDir  = Join-Path $scriptDir 'out'
$appDir  = Join-Path $distDir 'ecphotofix'
New-Item -ItemType Directory -Force -Path $distDir, $outDir | Out-Null

# --- Fecha de publicación (hora de Ciudad de México) ---
try { $tz = [TimeZoneInfo]::FindSystemTimeZoneById('Central Standard Time (Mexico)') } catch { $tz = [TimeZoneInfo]::Local }
$buildDate = [TimeZoneInfo]::ConvertTimeFromUtc([DateTime]::UtcNow, $tz).ToString('yyyy-MM-dd HH:mm')
Set-Content -Path (Join-Path $srcRoot 'ecphotofix_build.py') -Value "BUILD_DATE = `"$buildDate`"" -Encoding ascii

# --- Programa (PyInstaller, carpeta, sin consola) ---
Write-Host 'Compilando EC-PhotoFix...'
Invoke-Checked 'python' @(
  '-m', 'PyInstaller', '--clean', '--noconfirm', '--onedir', '--noconsole',
  '--name', 'ecphotofix',
  '--icon', (Join-Path $srcRoot 'web\img\ecphotofix.ico'),
  '--add-data', "$(Join-Path $srcRoot 'web');web",
  '--paths', $srcRoot,
  '--hidden-import', 'ecphotofix_build',
  '--hidden-import', 'ecphotofix_engine',
  '--hidden-import', 'ec_gpus',
  '--hidden-import', 'ecphotofix_update',
  '--hidden-import', 'ecphotofix_faces',
  '--hidden-import', 'ecphotofix_background',
  '--hidden-import', 'ecphotofix_oldphoto',
  '--hidden-import', 'ecphotofix_retouch',
  '--hidden-import', 'ecphotofix_gpu',
  '--collect-all', 'pillow_heif',
  '--collect-all', 'onnxruntime',
  '--exclude-module', 'tkinter',
  '--distpath', $distDir,
  '--workpath', (Join-Path $scriptDir '.build'),
  '--specpath', (Join-Path $scriptDir '.build'),
  (Join-Path $srcRoot 'ecphotofix_server.py')
)

# --- Real-ESRGAN ncnn-Vulkan (BSD-3): ya compilado, funciona con cualquier tarjeta con Vulkan ---
# Versión fija y huella SHA-256 revisada: si GitHub entregara otro archivo, la compilación se detiene.
$resrUrl  = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip'
$resrHash = 'ABC02804E17982A3BE33675E4D471E91EA374E65B70167ABC09E31ACB412802D'
Write-Host 'Descargando Real-ESRGAN ncnn-Vulkan...'
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("ecpf-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$zip = Join-Path $tmp 'resr.zip'
# Descargas con reintentos: los archivos grandes (modelos de 200 MB) a veces se cortan a la mitad en la compilación.
function Get-File([string]$Uri, [string]$OutFile) {
  for ($try = 1; $try -le 5; $try++) {
    try {
      & curl.exe -L --fail --silent --show-error --retry 3 --retry-all-errors -o $OutFile $Uri
      if ($LASTEXITCODE -eq 0 -and (Test-Path $OutFile)) { return }
      Write-Host "Descarga incompleta ($Uri), intento ${try}"
    } catch { Write-Host "Descarga falló ($Uri), intento ${try}: $_" }
    Start-Sleep -Seconds (5 * $try)
  }
  throw "No se pudo descargar $Uri"
}

Get-File -Uri $resrUrl -OutFile $zip
$got = (Get-FileHash $zip -Algorithm SHA256).Hash
if ($got -ne $resrHash) { throw "La huella de Real-ESRGAN no coincide ($got)." }
Expand-Archive -Path $zip -DestinationPath (Join-Path $tmp 'x') -Force
$x = Join-Path $tmp 'x'
$bin = Join-Path $appDir 'bin'
New-Item -ItemType Directory -Force -Path (Join-Path $bin 'models') | Out-Null
Copy-Item (Join-Path $x 'realesrgan-ncnn-vulkan.exe'), (Join-Path $x 'vcomp140.dll') $bin -Force
# Solo los modelos que usa EC-PhotoFix (fotos, dibujos x4 y dibujos x2)
foreach ($m in 'realesrgan-x4plus', 'realesrgan-x4plus-anime', 'realesr-animevideov3-x2') {
  foreach ($ext in 'param', 'bin') { Copy-Item (Join-Path $x "models\$m.$ext") (Join-Path $bin 'models') -Force }
}
Copy-Item (Join-Path $scriptDir 'TERCEROS.txt') $appDir -Force

# --- Caras (1.2.0): GFPGAN 1.4 (media precisión) y RetinaFace, convertidos a ONNX desde los pesos oficiales
#     por .github/workflows/modelos.yml. Huellas fijas: si cambian, la compilación se detiene.
$faceRelease = 'https://github.com/cesarmugica/EC-PhotoFix/releases/download/modelos-caras-1'
$faceModels = @{
  'gfpgan-1.4-fp16.onnx'       = '329EE98F65A813EBCB95F4AC4CF7DC8E0505246EAD12E259155CCE019B615389'
  'retinaface-mobile0.25.onnx' = 'DA9205FAC4C704FCB50A450359E96FAC41F5603A5232E8DED81EA05F035CD858'
}
$faceDir = Join-Path $bin 'models-caras'
New-Item -ItemType Directory -Force -Path $faceDir | Out-Null
foreach ($name in $faceModels.Keys) {
  $dest = Join-Path $faceDir $name
  Write-Host "Descargando $name..."
  Get-File -Uri "$faceRelease/$name" -OutFile $dest
  $h = (Get-FileHash $dest -Algorithm SHA256).Hash
  if ($h -ne $faceModels[$name]) { throw "La huella de $name no coincide ($h)." }
}
Get-File -Uri "$faceRelease/LICENSE-GFPGAN.txt" -OutFile (Join-Path $appDir 'LICENSE-GFPGAN.txt')

# --- Respaldo con el procesador (1.3.0): Real-ESRGAN compactos en ONNX (BSD-3), desde los pesos oficiales
#     por .github/workflows/modelos.yml (convert_upscalers.py). Huellas fijas.
$cpuRelease = 'https://github.com/cesarmugica/EC-PhotoFix/releases/download/modelos-cpu-1'
$cpuModels = @{
  'realesr-general-x4v3.onnx' = 'E859A54006946DF52E810EA79C6BA71EF522ED1B6F8B04AE1646D66EDDDCE293'
  'realesr-animevideov3.onnx' = 'C27BA6ED703C67738A8778C978A6FC9B5523811984398B9ECFD7EDC35D86D3A9'
}
$cpuDir = Join-Path $bin 'models-cpu'
New-Item -ItemType Directory -Force -Path $cpuDir | Out-Null
foreach ($name in $cpuModels.Keys) {
  $dest = Join-Path $cpuDir $name
  Get-File -Uri "$cpuRelease/$name" -OutFile $dest
  $h = (Get-FileHash $dest -Algorithm SHA256).Hash
  if ($h -ne $cpuModels[$name]) { throw "La huella de $name no coincide ($h)." }
}
# --- Quitar fondo (1.5.0): ISNet (Apache-2.0) en ONNX, copia verificada en el Release modelos-fondo-1 ---
$bgDir = Join-Path $bin 'models-fondo'
New-Item -ItemType Directory -Force -Path $bgDir | Out-Null
$bgDest = Join-Path $bgDir 'isnet-general-use.onnx'
Get-File -Uri 'https://github.com/cesarmugica/EC-PhotoFix/releases/download/modelos-fondo-1/isnet-general-use.onnx' -OutFile $bgDest
$h = (Get-FileHash $bgDest -Algorithm SHA256).Hash
if ($h -ne '60920E99C45464F2BA57BEE2AD08C919A52BBF852739E96947FBB4358C0D964A') { throw "La huella de ISNet no coincide ($h)." }

# --- Foto vieja (1.6.0): detector de rayones (Microsoft, MIT) y LaMa (Apache-2.0), Release modelos-vieja-2 ---
$oldRelease = 'https://github.com/cesarmugica/EC-PhotoFix/releases/download/modelos-vieja-2'
$oldModels = @{
  'scratch-detector-fp16.onnx' = 'F2882359C91E634B48D2987A9E6BD630A06D3CCC1140D1A4B823B7C0A8DB09D7'
  'lama-512.onnx'              = '1FAEF5301D78DB7DDA502FE59966957EC4B79DD64E16F03ED96913C7A4EB68D6'
}
$oldDir = Join-Path $bin 'models-vieja'
New-Item -ItemType Directory -Force -Path $oldDir | Out-Null
foreach ($name in $oldModels.Keys) {
  $dest = Join-Path $oldDir $name
  Get-File -Uri "$oldRelease/$name" -OutFile $dest
  $h = (Get-FileHash $dest -Algorithm SHA256).Hash
  if ($h -ne $oldModels[$name]) { throw "La huella de $name no coincide ($h)." }
}
Get-File -Uri "$oldRelease/LICENSE-MICROSOFT-OLD-PHOTOS.txt" -OutFile (Join-Path $appDir 'LICENSE-MICROSOFT-OLD-PHOTOS.txt')

# Que el respaldo con el procesador funcione de verdad en Windows: agrandar una imagen chiquita con onnxruntime
Invoke-Checked 'python' @('-c', "import onnxruntime as o, numpy as n, sys; s = o.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider']); y = s.run(None, {'input': n.random.rand(1, 3, 40, 52).astype('float32')})[0]; assert y.shape == (1, 3, 160, 208), y.shape; print('Respaldo con el procesador: OK', y.shape)", (Join-Path $cpuDir 'realesr-general-x4v3.onnx'))
# Que el modelo de caras abra con onnxruntime de este programa (en el procesador; DirectML necesita tarjeta)
Invoke-Checked 'python' @('-c', "import onnxruntime as o, sys; print('onnxruntime', o.__version__, o.get_available_providers()); s = o.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider']); print('GFPGAN abre:', [i.shape for i in s.get_inputs()])", (Join-Path $faceDir 'gfpgan-1.4-fp16.onnx'))
Get-ChildItem $bin -Recurse | ForEach-Object { Write-Host ("  {0,-40} {1,10:N0}" -f $_.Name, $_.Length) }

# Prueba informativa: que Real-ESRGAN abra en este Windows. (Las máquinas de GitHub no tienen tarjeta de video,
# así que mejorar una imagen aquí puede fallar; eso no detiene la compilación.)
$probe = Join-Path $tmp 'probe.png'
$p = Start-Process -FilePath (Join-Path $bin 'realesrgan-ncnn-vulkan.exe') -ArgumentList @('-i', (Join-Path $x 'input.jpg'), '-o', $probe, '-n', 'realesr-animevideov3-x2', '-s', '2', '-m', (Join-Path $bin 'models')) -NoNewWindow -PassThru -Wait -RedirectStandardError (Join-Path $tmp 'probe.err')
Write-Host "Real-ESRGAN en la máquina de compilación: código $($p.ExitCode), resultado: $(Test-Path $probe)"
Get-Content (Join-Path $tmp 'probe.err') -Tail 5 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }

# Prueba rápida: que el programa arranque, conteste y encuentre a Real-ESRGAN (sin abrir ventana).
$exe = Join-Path $appDir 'ecphotofix.exe'
$env:ECPF_HOME = Join-Path $tmp 'home'
$p = Start-Process -FilePath $exe -ArgumentList '--no-browser', '--stay', '--port', '8798' -PassThru
try {
  $ok = $false
  for ($i = 0; $i -lt 30 -and -not $ok; $i++) {
    Start-Sleep -Seconds 1
    try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8798/api/info' -TimeoutSec 3; $ok = $r.version -eq $version -and $r.engine -and $r.faces -and $r.bg_ai -and $r.old } catch {}
  }
  if (-not $ok) { throw 'ecphotofix.exe no arrancó, o no encontró a Real-ESRGAN o algún modelo (caras, fondos, foto vieja).' }
  Write-Host "ecphotofix.exe contesta (versión $version), encuentra a Real-ESRGAN y carga los modelos de caras"
} finally {
  Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
  Remove-Item Env:\ECPF_HOME -ErrorAction SilentlyContinue
}

# --- Instalador ---
$iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw 'Falta Inno Setup 6.' }
Invoke-Checked $iscc @("/DAppVersion=$version", "/DSourceDir=$appDir", "/O$outDir", (Join-Path $scriptDir 'ecphotofix.iss'))
$setup = Get-Item (Join-Path $outDir "EC-PhotoFix-Setup-$version.exe")
Write-Host ("Listo: {0} ({1:N1} MB)" -f $setup.FullName, ($setup.Length / 1MB)) -ForegroundColor Green
