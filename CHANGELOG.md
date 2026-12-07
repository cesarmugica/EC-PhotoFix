# Cambios de EC-PhotoFix

## 1.0.2

- ⬛ **Arreglado: a veces la imagen mejorada salía toda negra.** Con algunas tarjetas de video, el programa que mejora las imágenes terminaba «bien» pero entregaba negro. Ahora EC-PhotoFix lo revisa: si sale negra (toda o a pedazos), lo vuelve a intentar solo con pedazos más chicos y, si hace falta, con el procesador.

## 1.0.1

- 📷 **Ya no confunde fotos con dibujos**: las fotos en blanco y negro y los retratos con mucho fondo liso (blanco o negro) se reconocían como «Logo o dibujo» y quedaban como de caricatura. Ahora EC-PhotoFix se fija en la textura de la imagen y no en sus colores. Si alguna vez duda, la trata como foto.
- 🖥️ Si achicas la ventana, el título ya no se parte en dos y el botón **💾 Guardar** ya no queda cortado.

## 1.0.0

- 🎉 Primera versión de **EC-PhotoFix**: arrastra una o varias imágenes y se mejoran solas, sin saber de filtros ni ajustes. Gratis y 100 % en tu PC: sin internet, sin cuentas y sin pagar.
- 🔍 **Aumenta la resolución x2 o x4** reconstruyendo el detalle (no solo estirando) con Real-ESRGAN. De paso quita los «cuadritos» de las fotos que se reenvían por WhatsApp.
- 📷🎨 Reconoce sola si es **foto** o **logo o dibujo** y usa el modo adecuado (los dibujos quedan con orillas limpias y colores parejos). Si se equivoca, lo cambias con un clic.
- ↔️ **Antes y después** con una barrita deslizable. Con la rueda del ratón te acercas para ver el detalle.
- 💾 **Tu original nunca se toca**: la mejorada se guarda aparte con otro nombre (por ejemplo `foto-mejorada.png`), junto al original si la elegiste con «📂 Elegir imágenes», o en Imágenes\EC-PhotoFix si la arrastraste. En **⚙ Más control** eliges x2 o x4 y el formato (PNG, JPG o WebP).
- 🖥️ Funciona con cualquier tarjeta de video (NVIDIA, AMD, Intel, también las integradas de laptop). Si la tarjeta no puede, lo intenta con el procesador: tarda más, pero funciona.
- 🌐 En español, inglés, portugués y chino, y avisa cuando hay una versión nueva.
