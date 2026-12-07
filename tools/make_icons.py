"""Dibuja el ícono de EC-PhotoFix: src/web/img/ecphotofix.png y ecphotofix.ico (para Windows y el instalador)."""
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "src" / "web" / "img"
S = 1024


def gradient(size, c1, c2):
    g = Image.new("RGB", (size, size))
    px = g.load()
    for y in range(size):
        for x in range(size):
            t = (x + y) / (2 * size - 2)
            px[x, y] = tuple(round(a + (b - a) * t) for a, b in zip(c1, c2))
    return g


def sparkle(d, cx, cy, r, fill):
    k = r * 0.22
    d.polygon([(cx, cy - r), (cx + k, cy - k), (cx + r, cy), (cx + k, cy + k), (cx, cy + r), (cx - k, cy + k), (cx - r, cy), (cx - k, cy - k)], fill=fill)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bg = gradient(S, (124, 92, 255), (34, 211, 238))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, S - 1, S - 1), radius=220, fill=255)
    icon = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    icon.paste(bg, (0, 0), mask)
    d = ImageDraw.Draw(icon)
    # la foto: marco blanco con montañas y sol
    x0, y0, x1, y1 = 170, 260, 790, 800
    d.rounded_rectangle((x0, y0, x1, y1), radius=70, fill=(255, 255, 255, 255))
    d.rounded_rectangle((x0 + 50, y0 + 50, x1 - 50, y1 - 50), radius=36, fill=(30, 27, 58, 255))
    d.ellipse((x0 + 330, y0 + 110, x0 + 450, y0 + 230), fill=(251, 191, 36, 255))
    d.polygon([(x0 + 50, y1 - 50), (x0 + 230, y0 + 250), (x0 + 380, y1 - 170), (x0 + 450, y0 + 330), (x1 - 50, y1 - 50)], fill=(34, 211, 238, 255))
    d.rectangle((x0 + 50, y1 - 90, x1 - 50, y1 - 50), fill=(34, 211, 238, 255))
    # los destellos de «mejorada»
    sparkle(d, 800, 250, 150, (255, 255, 255, 255))
    sparkle(d, 640, 140, 62, (255, 255, 255, 235))
    icon.resize((256, 256), Image.Resampling.LANCZOS).save(OUT / "ecphotofix.png")
    icon.save(OUT / "ecphotofix.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("Listo:", OUT / "ecphotofix.png", OUT / "ecphotofix.ico")


if __name__ == "__main__":
    main()
