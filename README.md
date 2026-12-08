# EC-PhotoFix

**Mejora tus imágenes con un clic.** Gratis, para Windows y 100 % en tu PC: sin internet, sin cuentas, sin pagar.

| | |
|---|---|
| ⬇️ **Descargar** | [Última versión](https://github.com/cesarmugica/EC-PhotoFix/releases/latest) · [Historial de versiones](CHANGELOG.md) |
| 💬 **Reportar** | [Reportar un problema](https://github.com/cesarmugica/EC-PhotoFix/issues/new) |

Arrastra una foto (o varias), presiona **✨ Mejorar** y EC-PhotoFix hace solo lo que en Photoshop serían muchos pasos:

- 🔍 **Más resolución (x2 o x4)** reconstruyendo el detalle, no solo estirando.
- 🧹 **Sin «cuadritos» ni bordes pixelados** (como los de las fotos reenviadas por WhatsApp).
- 📷🙂🎨 Reconoce si es **foto**, **persona** o **logo/dibujo** y usa el modo adecuado.
- 🙂 **Rehace caras** borrosas o chiquitas (ojos, nariz, boca) con GFPGAN.
- 🎚️ **Intensidad** para que se vea más natural.
- 🕰️ **Fotos viejas**: quita rayones, dobleces y polvo, recupera el color y rehace las caras.
- 🧹 **Quitar el fondo**: liso o degradado al instante, complicado con IA; fondo nuevo transparente, blanco o de color.
- ↔️ **Antes y después** con una barrita para comparar.
- 💾 **Tu original nunca se toca**: la mejorada se guarda aparte (`foto-mejorada.png`).

Funciona con cualquier tarjeta de video (NVIDIA, AMD, Intel, también las integradas). En una PC sin tarjeta potente tarda más, pero funciona.

Parte de la familia EC: EC-Tok, EC-Tube, EC-Cam y EC-Voice.

## Descargar

**[⬇️ Descargar la última versión](https://github.com/cesarmugica/EC-PhotoFix/releases/latest)** · [Historial de versiones](CHANGELOG.md)

Baja `EC-PhotoFix-Setup-x.y.z.exe` de la [última versión](https://github.com/cesarmugica/EC-PhotoFix/releases/latest) y ábrelo (no pide permisos de administrador). Si SmartScreen avisa, elige *Más información → Ejecutar de todas formas*.

## Cómo está hecho

| Parte | Qué usa |
|---|---|
| Mejorar | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) versión ncnn-Vulkan (ya compilada; sin Python ni CUDA). Modelos `realesrgan-x4plus` (fotos), `realesrgan-x4plus-anime` y `realesr-animevideov3-x2` (dibujos). Procesa por pedazos; si la tarjeta falla (o sale negra), reintenta con pedazos más chicos y luego con el procesador: `realesr-general-x4v3` / `realesr-animevideov3` en ONNX con onnxruntime (convertidos por `convert_upscalers.py`). Recuerda qué funcionó en cada PC. |
| Programa | Servidor local en Python (`127.0.0.1:8797`) + ventana HTML en Edge en modo app. |
| Caras | GFPGAN 1.4 + RetinaFace en ONNX (convertidos desde los pesos oficiales por `.github/workflows/modelos.yml`), con onnxruntime-directml (cualquier tarjeta) y respaldo en el procesador. |
| Foto vieja | Detector de rayones de «Bringing Old Photos Back to Life» (Microsoft, MIT) en ONNX + LaMa (Apache-2.0) para rellenar + color propio. |
| Fondo | Método propio para fondos lisos/degradados (orillas + transparencia por color) e ISNet (Apache-2.0) en ONNX para fondos complicados. |
| Imágenes | Pillow (+ pillow-heif para fotos de iPhone), NumPy. |
| Instalador | PyInstaller (carpeta) + Inno Setup. |
| Publicación | GitHub Actions: pruebas → instalador → Release automático cuando cambia `APP_VERSION`. |

```
src/ecphotofix_server.py   servidor, lista de imágenes, fila, guardar
src/ecphotofix_engine.py   Real-ESRGAN, reconocer foto/dibujo, escalas, guardar sin sobrescribir
src/ecphotofix_oldphoto.py  foto vieja: rayones, relleno con LaMa, color
src/ecphotofix_background.py  quitar el fondo (liso e IA), fondo nuevo
src/ecphotofix_faces.py    caras: encontrar, enderezar, GFPGAN y pegar de vuelta
src/ecphotofix_update.py   actualizador (Releases de GitHub, huella SHA-256)
src/web/index.html         la ventana
tools/                     convert_faces.py (modelos de caras a ONNX), traducciones (i18n_ui.py, i18n_zh.py, build_i18n.py) e ícono
windows/                   build.ps1, ecphotofix.iss, TERCEROS.txt
tests/                     pytest + Playwright (con un Real-ESRGAN de mentira)
```

### Probar en tu máquina

```
pip install pillow pillow-heif pytest playwright
python -m playwright install chromium
python tools/build_i18n.py --check
python -m pytest -q tests
```

Para correrlo con el Real-ESRGAN real: pon `realesrgan-ncnn-vulkan(.exe)` y su carpeta `models` en `src/bin/` y abre `python src/ecphotofix_server.py`.

## Licencias

El código de EC-PhotoFix es de Cesar Mugica. Real-ESRGAN (BSD-3), ncnn (BSD-3), GFPGAN (Apache-2.0 con componentes de terceros, algunos solo para uso no comercial), facexlib (MIT) y los demás componentes conservan sus licencias: ver `windows/TERCEROS.txt`, que va incluido en el programa instalado.
