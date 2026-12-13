# Cambios de EC-PhotoFix

## 3.9.0

- 🎮 **Elige cuál tarjeta de video usar.** Si tu PC tiene dos (por ejemplo, una Radeon o Intel integrada y una NVIDIA dedicada), en ⚙ Más control aparece «Cuál tarjeta de video»: **la mejor** (la dedicada; viene así), la **dedicada** o la **integrada**, cada una con su nombre.
- Antes, mejorar fotos solía usar la dedicada, pero las caras, el fondo con IA y las fotos viejas usaban la que Windows pusiera primero (en laptops, casi siempre la integrada). Ahora todo usa la que elijas.
- Si tu PC tiene una sola tarjeta, todo se ve y funciona igual que antes.

## 3.8.4

- Después de actualizar, EC-PhotoFix siempre vuelve a quedar con su ventana abierta. Antes, si la ventana vieja alcanzaba a avisar que seguía abierta y justo después se cerraba, ya no se abría ninguna (la app quedaba corriendo, pero sin ventana).

## 3.8.3

- Ya no pueden quedar dos copias de EC-PhotoFix abiertas al mismo tiempo en Windows: si ya hay una, al abrirla de nuevo solo se muestra su ventana. Antes la segunda abría el mismo puerto y las dos se repartían la ventana.
- Al actualizar, el instalador espera a que EC-PhotoFix termine de cerrarse antes de copiar los archivos nuevos. Si estaba usando la tarjeta de video tardaba unos segundos, la actualización no se completaba y no se volvía a abrir sola.
- El registro ya no se llena de avisos cuando la ventana corta una petición (por ejemplo, al cerrarla o recargarla).

## 3.8.2

- ⚡ **El 🩹 Corrector y el 🎯 Clonador son mucho más rápidos.** Antes cada toque trabajaba la foto completa (en fotos grandes, de 30 a 90 segundos con el procesador). Ahora solo trabajan el pedazo alrededor de donde pintas, así que cada toque tarda unos segundos. El resultado es el mismo.
- ↶ **Deshacer** también es más rápido y ya no se juntan copias completas de la foto en la carpeta temporal por cada toque.

## 3.8.1

- 🎮 **Nueva opción en ⚙ Más control: «Usar preferentemente la tarjeta de video».** Viene **apagada**, porque así funciona bien en cualquier PC, hasta en laptops sencillas. Enciéndela solo si tu equipo tiene **tarjeta de video dedicada** (NVIDIA o AMD):
  - Manda también a la tarjeta el **fondo con IA**, las **fotos viejas** (rayones y relleno) y el **🩹 Corrector**.
  - Antes de usarla, la app hace una prueba chiquita: si la tarjeta da resultados distintos a los del procesador, se queda en el procesador y no se echa a perder nada.
  - Con «Usar: Procesador» no aplica: todo va en el procesador.
- ↺ **Restablecer ajustes**, también en ⚙ Más control: regresa el formato a PNG, «Usar» a Automático y apaga la tarjeta preferente. **No** cambia el idioma ni lo que la app ya aprendió de tu PC, y no toca tus imágenes.
- Salto de versión a la **3.8.1** por todo lo que ha crecido: caras, fondo con IA, fotos viejas, retoque a mano y tarjeta de video.

## 1.7.0

- 🩹 **Retocar a mano.** Para los detalles que la mejora automática no alcanza (una motita, un rayón que quedó, algo que estorba). Primero presiona **✨ Mejorar** y luego **🩹 Retocar**:
  - **🩹 Corrector**: pinta encima de lo que quieres quitar y la IA lo rellena con lo que hay alrededor.
  - **🎯 Clonador**: **Alt + clic** donde está lo bueno y luego pinta donde lo quieres pegar.
  - **Tamaño** del pincel con la barrita o con las teclas **[** y **]**. La rueda acerca y el botón derecho te mueve.
  - **↶ Deshacer** (o **Ctrl + Z**) quita el último toque. **✓ Listo** regresa a la vista de antes y después.
- Los retoques se conservan al mover la **Intensidad** y al guardar. Tu original nunca se toca.
- Si vuelves a mejorar o cambias el tipo o la escala, la app te avisa antes, porque eso empieza de nuevo y los retoques se pierden.

## 1.6.0

- 🕰️ **Nuevo tipo «Vieja» para fotos viejas.** Lo eliges, presionas **✨ Mejorar** y EC-PhotoFix hace todo solo:
  - Encuentra los **rayones, dobleces y grietas** y las **motitas de polvo**, y los **rellena** con inteligencia artificial, como si nunca hubieran estado.
  - **Recupera el color**: más contraste y menos tono sepia, sin dejarla fría ni con colores inventados.
  - La agranda y, si hay caras, las **rehace** cuidando que se sigan pareciendo a la persona.
- Sin perillas nuevas: si quieres que se vea más como la original, baja la **Intensidad**.

## 1.5.0

- 🧹 **Quitar el fondo.** Nuevo botón **🧹 Fondo** en la columna de la izquierda:
  - **Automático**: si el fondo es liso o degradado (blanco que se va haciendo gris, un amarillo parejo, un rosa casi igual en todos lados) lo quita **al instante**; si es complicado, usa la **IA**.
  - **Liso** o **IA** si quieres elegirlo tú. Con **Qué tan parecido** ajustas cuánto quita, y con **Quitar también los huecos** se va también el centro de una «O» o el espacio entre los brazos.
  - **Fondo nuevo**: **transparente**, **blanco** o **el color que quieras**. Se ve al instante en la vista de antes y después.
  - La orilla queda limpia, sin la rayita del color del fondo viejo.
  - Transparente no cabe en JPG: si tienes JPG elegido, esa imagen se guarda en PNG (la app te avisa).

## 1.4.0

- ✨ **Botón «Mejorar».** Las imágenes ya no se mejoran solas al agregarlas: primero eliges el tipo y los ajustes (escala, **Usar** tarjeta o procesador…) y luego presionas **✨ Mejorar**. Para varias a la vez está **✨ Mejorar todas**. Si una ya está mejorada, «Mejorar» la vuelve a hacer con los ajustes de ahora.
- 🎨 El botón morado siempre es el siguiente paso: **✨ Mejorar** antes y **💾 Guardar** después.
- ⚙️ **Más control** se pasó a la columna de la izquierda.
- 🖼️ **Más formatos**: además de JPG, PNG, WebP, AVIF, HEIC, BMP, TIFF y GIF, ahora abre JFIF, ICO, TGA, JPEG 2000, PSD de Photoshop, PCX, PPM, QOI y DDS.

## 1.3.1

- ⚙️ **Nueva opción «Usar»** en **Más control**: **Automático** (prueba y recuerda lo que funciona en tu PC, como hasta ahora), **Tarjeta** (siempre empieza con la tarjeta de video; la más fina en PCs con buena tarjeta) o **Procesador** (directo al procesador, imagen y caras: el más seguro, y en laptops sencillas hasta más rápido). En Automático te dice qué aprendió de tu PC.
- El «100 %» de la Intensidad ya no se parte en dos renglones.

## 1.3.0

- 🖥️ **Respaldo de verdad con el procesador.** Si tu tarjeta de video no puede con una imagen (en algunas tarjetas integradas sale negra), EC-PhotoFix ahora la mejora con el procesador, con un modelo ligero de Real-ESRGAN que no se equivoca así. Antes ese respaldo fallaba y salía «No se pudo mejorar». Tarda un poco más, pero sale bien, y la app lo recuerda para las siguientes imágenes.
- Mientras trabaja con el procesador, la ventana lo dice: «con el procesador (tu tarjeta de video no pudo)».

## 1.2.2

- 🙂 **Arreglado: en algunas PCs la cara salía como un negativo de foto (un rombo encima de la cara).** Algunas tarjetas de video integradas rehacen mal las caras. Ahora EC-PhotoFix revisa cada cara rehecha: si no se parece a la original, la rehace con el procesador y **lo recuerda** para las siguientes. Si aun así no sale bien, deja esa cara como estaba en lugar de pegar algo raro.

## 1.2.1

- 🧠 **Ya no parece que termina y vuelve a empezar.** En algunas tarjetas de video (sobre todo las integradas de laptop), el modo rápido sale en negro y había que repetir la imagen con pedazos más chicos. Ahora EC-PhotoFix **recuerda** qué funciona en tu PC y las siguientes imágenes empiezan directo así, sin tirar trabajo. También se agregó un paso intermedio (pedazos medianos), más rápido que los chicos.
- Si alguna vez tiene que repetir, ahora lo dice claro: «Mejorando tu imagen (intento 2)… tu tarjeta de video necesita pedazos más chicos».

## 1.2.0

- 🙂 **Nuevo tipo «Persona»: rehace las caras.** Si la foto tiene caras, EC-PhotoFix las encuentra solo y les rehace ojos, nariz y boca con GFPGAN, en lugar de inventarlas como pintura. Sirve mucho en fotos viejas, borrosas o donde las caras salen chiquitas.
- 🖼️ Si es una **pintura** o la cara no se parece, elige **📷 Foto**: se quitan las caras rehechas al instante, sin volver a procesar toda la imagen.
- Viene incluido en el instalador (no se descarga nada aparte) y funciona sin internet, con cualquier tarjeta de video o con el procesador.

## 1.1.0

- 🎚️ **Intensidad**: una barrita abajo para que la foto se vea más natural. Mezcla la mejorada con tu foto original: con menos intensidad se parece más a tu foto; con más, queda más nítida. Sirve sobre todo en **caras chiquitas o fotos viejas**, donde al 100 % pueden verse como pintura. Se ve al instante (sin volver a procesar) y se aplica al guardar. Las fotos empiezan en 75 % y los dibujos en 100 %.
- 📂 **Abrir carpeta** se pasó a la columna de la izquierda, y el botón del tipo ahora dice **🎨 Dibujo** (para logos y dibujos).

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
