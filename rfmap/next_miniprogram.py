"""同步网页模型到微信小程序、运行 Node 对照测试并打包 zip。"""
from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MINI = ROOT / "wifimap-miniprogram"
OUT = ROOT / "outputs/rfmap-next"


def main():
    model_source = (ROOT / "wifimap-next/model.js").read_text(encoding="utf-8")
    header = "// 自动同步自 wifimap-next/model.js；请勿单独修改本文件。\n"
    (MINI / "utils/model.js").write_text(header + model_source, encoding="utf-8")
    standard = json.loads((OUT / "standard_model.json").read_text(encoding="utf-8"))
    sample = json.loads((ROOT / "wifimap-next/sample_project.json").read_text(encoding="utf-8"))
    sample_js = ("// 自动同步最终标准模型与真实 L 形示例；请勿单独修改。\nconst STANDARD_MODEL = "
                 + json.dumps(standard, ensure_ascii=False, indent=2) + ";\n\nconst SAMPLE = "
                 + json.dumps(sample, ensure_ascii=False, indent=2) + ";\n\nmodule.exports = {STANDARD_MODEL, SAMPLE};\n")
    (MINI / "utils/sample.js").write_text(sample_js, encoding="utf-8")
    for path in MINI.rglob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
    result = subprocess.run(["node", "tests/model.test.js"], cwd=MINI, text=True,
                            capture_output=True, check=True, timeout=60)
    checks = json.loads(result.stdout)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "miniprogram-checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"schema": "wifimap-miniprogram-manifest-v1", "appid_mode": "touristappid",
                "release_status": "source_only_not_submitted_to_wechat", "files": {}}
    for path in sorted(MINI.rglob("*")):
        if path.is_file():
            manifest["files"][str(path.relative_to(MINI))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "miniprogram-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = OUT / "wifimap-miniprogram.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(MINI.rglob("*")):
            if path.is_file():
                bundle.write(path, Path("wifimap-miniprogram") / path.relative_to(MINI))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (OUT / "wifimap-miniprogram.sha256").write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    print(json.dumps({"archive": str(archive.relative_to(ROOT)), "sha256": digest,
                      "checks": checks["count"], "files": len(manifest["files"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
