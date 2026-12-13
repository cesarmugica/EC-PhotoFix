"""Tarjetas de video de la PC (Windows), en el mismo orden que usa DirectML (ONNX Runtime) para «device_id».

Se leen con DXGI (lo mismo que usa DirectML por dentro), sin instalar nada.
Cada una: {"index", "name", "vendor", "vram_mb", "kind": "dedicated"|"integrated"}.
Se comparte entre EC-Tube y EC-PhotoFix (mismo archivo en las dos).
"""
from __future__ import annotations

import contextlib
import os

VENDORS = {0x10DE: "NVIDIA", 0x1002: "AMD", 0x1022: "AMD", 0x8086: "Intel", 0x1414: "Microsoft", 0x5143: "Qualcomm"}
_CACHE: list | None = None


def _dxgi_adapters() -> list[dict]:
    import ctypes
    from ctypes import wintypes

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class DXGI_ADAPTER_DESC1(ctypes.Structure):  # noqa: N801
        _fields_ = [("Description", wintypes.WCHAR * 128), ("VendorId", wintypes.UINT), ("DeviceId", wintypes.UINT),
                    ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT), ("DedicatedVideoMemory", ctypes.c_size_t),
                    ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                    ("AdapterLuid", LUID), ("Flags", wintypes.UINT)]

    class GUID(ctypes.Structure):
        _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]

    # IID_IDXGIFactory1 {770aae78-f26f-4dba-a829-253c83d1b387}
    iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
    factory = ctypes.c_void_p()
    dxgi = ctypes.WinDLL("dxgi")
    if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0 or not factory:
        return []

    def method(obj, slot, restype, *argtypes):
        vtable = ctypes.cast(ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[slot])

    found = []
    try:
        enum1 = method(factory, 12, ctypes.c_long, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))  # IDXGIFactory1::EnumAdapters1
        i = 0
        while i < 16:
            adapter = ctypes.c_void_p()
            if enum1(factory, i, ctypes.byref(adapter)) != 0 or not adapter:
                break  # DXGI_ERROR_NOT_FOUND: no hay más
            try:
                desc = DXGI_ADAPTER_DESC1()
                if method(adapter, 10, ctypes.c_long, ctypes.POINTER(DXGI_ADAPTER_DESC1))(adapter, ctypes.byref(desc)) == 0:
                    found.append({"index": i, "name": desc.Description.strip(), "vendor_id": desc.VendorId,
                                  "vram": int(desc.DedicatedVideoMemory), "flags": int(desc.Flags)})
            finally:
                method(adapter, 2, wintypes.ULONG)(adapter)  # Release
            i += 1
    finally:
        method(factory, 2, wintypes.ULONG)(factory)
    return found


def classify(raw: list[dict]) -> list[dict]:
    """Quita el adaptador por software de Windows y marca cuál es dedicada y cuál integrada."""
    out = []
    for a in raw:
        if a.get("flags", 0) & 2 or a.get("vendor_id") == 0x1414 or "basic render" in a.get("name", "").lower():
            continue  # «Microsoft Basic Render Driver»: es el procesador disfrazado
        vendor = VENDORS.get(a.get("vendor_id"), "")
        vram_mb = int(a.get("vram", 0)) // (1024 * 1024)
        name = a.get("name") or "Tarjeta de video"
        # NVIDIA siempre es dedicada; AMD e Intel, según la memoria propia (las integradas reservan ≤ ~1 GB;
        # una Intel Arc o una Radeon dedicada tienen varios GB).
        dedicated = vendor == "NVIDIA" or vram_mb >= 2048
        out.append({"index": a["index"], "name": name, "vendor": vendor, "vram_mb": vram_mb,
                    "kind": "dedicated" if dedicated else "integrated"})
    return out


def list_gpus(refresh: bool = False) -> list[dict]:
    global _CACHE
    if _CACHE is None or refresh:
        raw = []
        if os.name == "nt":
            with contextlib.suppress(Exception):
                raw = _dxgi_adapters()
        _CACHE = classify(raw)
    return list(_CACHE)


def best(gpus: list[dict]) -> dict | None:
    """La mejor para «Automático»: dedicada (la de más memoria) y si no hay, integrada."""
    if not gpus:
        return None
    return sorted(gpus, key=lambda g: (g["kind"] == "dedicated", g["vram_mb"]), reverse=True)[0]


def resolve(choice: str, gpus: list[dict] | None = None) -> dict | None:
    """«auto» | «cpu» | «gpu:<nombre>» → la tarjeta a usar (None = procesador).
    Se guarda por nombre (el orden puede cambiar al conectar un monitor); si ya no está, como «auto»."""
    gpus = list_gpus() if gpus is None else gpus
    if choice == "cpu":
        return None
    if choice.startswith("gpu:"):
        name = choice[4:]
        for g in gpus:
            if g["name"] == name:
                return g
    if choice in ("gpu:integrated", "gpu:dedicated"):
        same = [g for g in gpus if g["kind"] == choice[4:]]
        return best(same)
    return best(gpus)


def options(gpus: list[dict] | None = None) -> list[dict]:
    """Para el selector: Automático, Procesador y una opción por tarjeta."""
    gpus = list_gpus() if gpus is None else gpus
    pick = best(gpus)
    opts = [{"value": "auto", "kind": "auto", "name": pick["name"] if pick else ""},
            {"value": "cpu", "kind": "cpu", "name": ""}]
    ordered = sorted(gpus, key=lambda g: (g["kind"] != "dedicated", -g["vram_mb"]))  # primero las dedicadas
    opts += [{"value": "gpu:" + g["name"], "kind": g["kind"], "name": g["name"], "vram_mb": g["vram_mb"]} for g in ordered]
    return opts


def dml_providers(gpu: dict | None) -> list:
    """Proveedores de ONNX Runtime para esa tarjeta (o solo procesador)."""
    if gpu is None:
        return ["CPUExecutionProvider"]
    return [("DmlExecutionProvider", {"device_id": int(gpu["index"])}), "CPUExecutionProvider"]
