"""Build and exercise the installed native package on a disposable CI worker."""

import hashlib
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path


def run(*args, **kwargs):
    print(*args, flush=True)
    return subprocess.run(args, check=True, **kwargs)


def prepare():
    python = sys.executable
    (wheel,) = Path(".").glob("resonance_fmri-*.whl")
    run(python, "-m", "pip", "install", "--require-hashes", "-r", "requirements.txt")
    run(python, "-m", "pip", "install", "--no-deps", wheel)
    run(python, "-m", "pip", "install", "pyinstaller==6.19.0")
    run(python, "-m", "pip", "check")
    with open("Notices.txt", "w", encoding="utf-8") as notes:
        for dist in metadata.distributions():
            print(
                dist.name, dist.version, dist.metadata.get("License-Expression", ""), file=notes
            )
            for item in dist.files or ():
                if ".dist-info/" in str(item) and item.name.upper().startswith(
                    ("LICENSE", "COPYING", "NOTICE")
                ):
                    print(
                        item.locate().read_text(encoding="utf8", errors="replace"), file=notes
                    )
        print(
            (Path(sys.base_prefix) / "LICENSE.txt").read_text(errors="replace")
            if (Path(sys.base_prefix) / "LICENSE.txt").exists()
            else "Python license https://docs.python.org/3/license.html",
            file=notes,
        )
    run(
        python,
        "-m",
        "PyInstaller",
        "--windowed",
        "--onedir",
        "--noupx",
        "--name",
        TITLE,
        "--osx-bundle-identifier",
        "org.resonance.fmri.preview",
        "--collect-submodules",
        "scipy._external",
        "--hidden-import",
        "scipy._external.array_api_compat.numpy.fft",
        "--hidden-import",
        "scipy._external.array_api_compat.numpy.linalg",
        "--collect-all",
        "wgpu",
        "--collect-data",
        "nibabel",
        "--add-data",
        "sample.nii.gz:.",
        "--add-data",
        "SAMPLE.md:.",
        "--add-data",
        "Notices.txt:.",
        "--add-data",
        f"{wheel}:.",
        "launch.py",
    )


def smoke(exe):
    run(
        exe.resolve(),
        "--smoke",
        env=dict(os.environ, QT_QPA_PLATFORM="offscreen", RESONANCE_CI_SMOKE="1"),
        cwd=OUT,
        timeout=180,
    )
    print("Installed viewer rendered frames 0 and 63 on CPU and auto", flush=True)


TITLE = "Resonance B35"
OUT = Path("output")
APP = Path("dist") / TITLE
if __name__ == "__main__":
    OUT.mkdir()
    prepare()
    if sys.platform == "win32":
        target = (OUT / "Resonance-B35-Windows-x64.msi").resolve()
        run("dotnet", "tool", "install", "--tool-path", "tools", "wix", "--version", "5.0.2")
        wix = Path("tools/wix.exe").resolve()
        run(wix, "extension", "add", "WixToolset.UI.wixext/5.0.2")
        run(
            wix,
            "build",
            "-arch",
            "x64",
            "-ext",
            "WixToolset.UI.wixext",
            "setup.wxs",
            "-o",
            target,
            "-pdbtype",
            "none",
        )
        log = Path("install.log").resolve()
        try:
            run("msiexec.exe", "/i", target, "/qn", "/norestart", "/l*v", log)
        except subprocess.CalledProcessError:
            print(log.read_text("utf-16", errors="replace")[-4500:])
            raise
        exe = Path(os.environ["ProgramFiles"]) / TITLE / (TITLE + ".exe")
        for suffix in ("", " CPU"):
            assert (
                Path(os.environ["ProgramData"])
                / "Microsoft/Windows/Start Menu/Programs"
                / (TITLE + suffix + ".lnk")
            ).is_file()
        smoke(exe)
        run("msiexec.exe", "/x", target, "/qn", "/norestart")
        assert not exe.exists()
    elif sys.platform == "darwin":
        arch = platform.machine()
        target = OUT / f"Resonance-B35-Mac-{arch}.pkg"
        bundle = APP.with_suffix(".app")
        import plistlib

        stage = Path("package-root")
        stage.mkdir()
        bundle.rename(stage / bundle.name)
        plist = Path("components.plist")
        run("pkgbuild", "--analyze", "--root", stage, plist)
        components = plistlib.loads(plist.read_bytes())
        assert any(r["RootRelativeBundlePath"] == bundle.name for r in components)
        for component in components:
            component["BundleIsRelocatable"] = False
            component["BundleOverwriteAction"] = "upgrade"
        plist.write_bytes(plistlib.dumps(components))
        run(
            "pkgbuild",
            "--root",
            stage,
            "--install-location",
            "/Applications",
            "--identifier",
            "org.resonance.fmri.preview.pkg",
            "--version",
            "0.2.35",
            "--component-plist",
            plist,
            "viewer.pkg",
        )
        run("productbuild", "--package", "viewer.pkg", target)
        run("sudo", "installer", "-pkg", target, "-target", "/")
        installed = Path("/Applications") / bundle.name
        run("plutil", "-lint", installed / "Contents/Info.plist")
        smoke(installed / "Contents/MacOS" / TITLE)
    else:
        arch = subprocess.check_output(["dpkg", "--print-architecture"], text=True).strip()
        target = OUT / f"Resonance-B35-Linux-{arch}.deb"
        base = Path("deb")
        shutil.copytree(APP, base / "opt/resonance-b35", symlinks=True)
        (base / "DEBIAN").mkdir()
        (base / "DEBIAN/control").write_text(f"""Package: resonance-b35
Version: 0.2.35
Architecture: {arch}
Maintainer: Resonance <noreply@github.com>
Depends: libc6 (>= 2.39), libegl1, libgl1, libopengl0, libxkbcommon0, libxkbcommon-x11-0, libxcb-cursor0, libdbus-1-3, libfontconfig1, libxcb-icccm4, libxcb-keysyms1, libxcb-shape0, libxcb-xinerama0, libxcb-randr0, libxcb-render-util0, libx11-xcb1
Description: Resonance research viewer with checkerboard fMRI preview
""")
        menu = base / "usr/share/applications"
        menu.mkdir(parents=True)
        for suffix, args in (("", ""), (" CPU", " --cpu")):
            (
                menu / ("resonance-b35" + args.strip() + ".desktop")
            ).write_text(f"""[Desktop Entry]
Type=Application
Name={TITLE}{suffix}
Exec="/opt/resonance-b35/{TITLE}"{args}
Terminal=false
Categories=Science;
""")
        run("dpkg-deb", "--root-owner-group", "--build", base, target)
        run("sudo", "apt-get", "install", "-y", "./" + str(target))
        smoke(Path("/opt/resonance-b35") / TITLE)
        run("sudo", "dpkg", "-r", "resonance-b35")
    print(target, hashlib.sha256(target.read_bytes()).hexdigest())
