"""بيفحص model.safetensors ويصلّح الحالات الشائعة لوحده.

الغلط `header too large` معناه إن الملف مش safetensors أصلًا، مهما كان
اسمه. غالبًا بيكون zip متسمي غلط، أو checkpoint بتاع PyTorch، أو صفحة
خطأ نزلت بدل الملف. السكربت ده بيقرا أول بايتات وبيتصرف على أساسها،
وبيحتفظ بالأصل في model.safetensors.original قبل أي تغيير.
"""

import struct
import zipfile
from pathlib import Path

MODEL_DIR = Path(__file__).parent / "models" / "domain_classifier"
WEIGHTS = MODEL_DIR / "model.safetensors"
BACKUP = MODEL_DIR / "model.safetensors.original"


def backup() -> None:
    if not BACKUP.exists():
        WEIGHTS.rename(BACKUP)
    else:
        WEIGHTS.unlink()
    print(f"الأصل اتحفظ في {BACKUP.name}")


def from_zip() -> bool:
    with zipfile.ZipFile(WEIGHTS) as archive:
        names = archive.namelist()
        print("الملف ده zip في الحقيقة، وجواه:")
        for name in names[:20]:
            print("  ", name)
        inner = [n for n in names if n.endswith(".safetensors")]
        if inner:
            data = archive.read(inner[0])
            backup()
            WEIGHTS.write_bytes(data)
            print(f"طلّعت {inner[0]} وحطيته في مكانه. الحجم دلوقتي {len(data)/1e6:.0f} ميجا.")
            return True
        if any(n.endswith("data.pkl") for n in names):
            print("ده checkpoint بتاع PyTorch، مش zip عادي.")
            return from_torch()
    print("مفيش أوزان جوّه الـ zip ده. اطلب الملف من صاحبك تاني.")
    return False


def from_torch() -> bool:
    import torch

    try:
        obj = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    except Exception:
        obj = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(obj.get(key), dict):
                print(f"الأوزان كانت متخزنة تحت مفتاح {key}.")
                obj = obj[key]
                break
    if not isinstance(obj, dict) or not obj or not all(
        hasattr(v, "shape") for v in obj.values()
    ):
        print("الـ checkpoint ده مش أوزان موديل صافية. اطلب من صاحبك يصدّر الموديل بـ save_pretrained.")
        return False
    backup()
    torch.save(obj, MODEL_DIR / "pytorch_model.bin")
    print("حوّلتها لـ pytorch_model.bin، والموقع هيقراه عادي.")
    return True


def main() -> None:
    if not WEIGHTS.is_file():
        print(f"مفيش ملف في {WEIGHTS}")
        return
    head = WEIGHTS.open("rb").read(16)
    print(f"الحجم {WEIGHTS.stat().st_size/1e6:.0f} ميجا، وأول بايتات: {head!r}")

    if head.startswith(b"PK"):
        ok = from_zip()
    elif head[:1] == b"\x80":
        print("ده pickle بتاع PyTorch.")
        ok = from_torch()
    elif head.lstrip()[:1] in (b"<", b"{"):
        print("ده نص أو صفحة HTML، يعني التنزيل جاب صفحة خطأ بدل الملف. نزّله تاني.")
        ok = False
    else:
        header = struct.unpack("<Q", head[:8])[0]
        if 0 < header < 100_000_000:
            print("الشكل safetensors سليم. لو لسه بيقع، يبقى التنزيل ناقص ونزّله تاني.")
            ok = True
        else:
            print("الملف تالف أو صيغته مش معروفة. نزّله تاني من المصدر.")
            ok = False

    if ok:
        print("\nجرّب دلوقتي:")
        print("  python -c \"from app import classifier; print(classifier.classify_domain('Python data analyst with SQL')['engine'])\"")


if __name__ == "__main__":
    main()
