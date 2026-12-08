"""Mete las traducciones (tools/i18n_ui.py y tools/i18n_zh.py) en src/web/index.html, entre /* I18N-START */ y /* I18N-END */.

También revisa que no falte ningún texto: los de la ventana, los de t('…') y los errores que manda el programa.
    python tools/build_i18n.py           → actualiza index.html
    python tools/build_i18n.py --check   → solo revisa (falla si falta algo o si index.html no está al día)
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from i18n_ui import T  # noqa: E402
from i18n_zh import ZH  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "src" / "web" / "index.html"
SKIP = {"EC-PhotoFix", "PNG", "JPG", "WebP", "x2", "x4", "◀ ▶"}


def needed(html: str) -> set[str]:
    texts: set[str] = set()
    body = html.split("<body>", 1)[1].split("<script>", 1)[0]
    for m in re.finditer(r">([^<>]+)<", body):
        s = m.group(1).strip()
        if s and s not in SKIP and re.search(r"[A-Za-zÁÉÍÓÚáéíóúñ]", s):
            texts.add(s)
    texts.update(m.group(1) for m in re.finditer(r'title="([^"]+)"', body))
    js = html.split("<script>", 1)[1]
    texts.update(m.group(1).replace("\\'", "'") for m in re.finditer(r"\bt[f]?\('((?:[^'\\]|\\.)*)'", js))
    for f in ("ecphotofix_server.py", "ecphotofix_engine.py", "ecphotofix_update.py", "ecphotofix_background.py", "ecphotofix_faces.py", "ecphotofix_oldphoto.py", "ecphotofix_retouch.py"):
        src = (ROOT / "src" / f).read_text(encoding="utf-8")
        for m in re.finditer(r'(?:EngineError|RuntimeError)\(\s*"([^"]+)"(?:\s*\n\s*"([^"]+)")?', src):
            texts.add(m.group(1) + (m.group(2) or ""))
        # Cualquier otro mensaje para la persona: una frase en español entre comillas (no los del registro)
        for line in src.splitlines():
            if "log(" in line or line.lstrip().startswith(("#", '"""')):
                continue
            for m in re.finditer(r'"([A-ZÁÉÍÓÚ¿][^"{}]* [^"{}]*[.)])"', line):
                texts.add(m.group(1))
    return {s for s in texts if s not in SKIP}


def main() -> int:
    check = "--check" in sys.argv
    text = PAGE.read_text(encoding="utf-8")
    want = needed(text)
    missing = sorted(s for s in want if s not in T)
    missing_zh = sorted(s for s in T if s not in ZH)
    extra = sorted(s for s in T if s not in want)
    for title, items in (("Sin traducir (en/pt)", missing), ("Sin chino", missing_zh)):
        if items:
            print(f"⚠ {title}: {len(items)}", *items[:20], sep="\n  ")
    if extra:
        print(f"ℹ Traducciones que ya no se usan: {len(extra)}", *extra[:10], sep="\n  ")
    data = {"en": {k: v[0] for k, v in T.items()}, "pt": {k: v[1] for k, v in T.items()}, "zh": {k: ZH[k] for k in T if k in ZH}}
    block = "/* I18N-START */ const I18N = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "; /* I18N-END */"
    new, n = re.subn(r"/\* I18N-START \*/.*?/\* I18N-END \*/", lambda _m: block, text, flags=re.S)
    assert n == 1, "faltan las marcas I18N en index.html"
    if check:
        stale = new != text
        if stale:
            print("⚠ index.html no tiene las traducciones al día: corre python tools/build_i18n.py")
        return 1 if (missing or missing_zh or stale) else 0
    PAGE.write_text(new, encoding="utf-8")
    print(f"{len(T)} textos traducidos (en, pt, zh)")
    return 1 if (missing or missing_zh) else 0


if __name__ == "__main__":
    raise SystemExit(main())
