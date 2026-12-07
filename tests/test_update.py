"""El actualizador: encuentra la versión nueva y junta las notas (traducidas) de hasta 3 versiones que no tienes."""
import json
import time

from ecphotofix_update import Updater


def release(v, notes, i18n=None):
    body = f"## {v}\n\n{notes}\n\n---\nInstalador: **EC-PhotoFix-Setup-{v}.exe**"
    if i18n:
        body += "\n\n<!--i18n " + json.dumps(i18n, ensure_ascii=False) + " -->"
    return {"tag_name": f"v{v}", "draft": False, "prerelease": False, "body": body,
            "assets": [{"name": f"EC-PhotoFix-Setup-{v}.exe", "browser_download_url": f"https://x/{v}.exe"},
                       {"name": "SHA256SUMS.txt", "browser_download_url": f"https://x/{v}.txt"}]}


def test_encuentra_version_nueva(tmp_path):
    rels = [release("1.1.0", "- Nueva", {"en": "- New", "zh": "- 新"}), release("1.0.2", "- Arreglo"), release("1.0.1", "- Otro"),
            release("1.0.0", "- Primera"), release("0.9.9", "- Vieja")]
    up = Updater(app="EC-PhotoFix", repo="EC-PhotoFix", tag_prefix="v", current="1.0.0", folder=tmp_path, log=lambda m: None)
    up._get = lambda url, timeout=20: json.dumps(rels).encode()
    up.check(force=True)
    for _ in range(50):
        if up.state not in ("idle", "checking"):
            break
        time.sleep(0.05)
    pub = up.public()
    assert pub["state"] == "available" and pub["latest"] == "1.1.0"
    assert [h["version"] for h in pub["history"]] == ["1.1.0", "1.0.2", "1.0.1"]
    assert pub["history"][0]["notes"] == "- Nueva" and pub["history"][0]["i18n"] == {"en": "- New", "zh": "- 新"}


def test_al_dia(tmp_path):
    up = Updater(app="EC-PhotoFix", repo="EC-PhotoFix", tag_prefix="v", current="1.0.0", folder=tmp_path, log=lambda m: None)
    up._get = lambda url, timeout=20: json.dumps([release("1.0.0", "- x")]).encode()
    up._check()
    assert up.state == "uptodate"
