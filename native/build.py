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


def signing_options():
    """Use identities provisioned on a trusted builder. Never import credentials here."""
    mode = os.environ.get("RESONANCE_SIGNING", "preview")
    if mode == "preview":
        return {}
    if mode != "publisher":
        raise ValueError("Unknown signing mode")
    keys = {
        "win32": ("WIN_CERT_SHA1", "WIN_TIMESTAMP_URL"),
        "darwin": ("MAC_APP_IDENTITY", "MAC_INSTALLER_IDENTITY", "MAC_NOTARY_PROFILE"),
    }
    if sys.platform not in keys or not all(
        os.environ.get(k, "").strip() for k in keys[sys.platform]
    ):
        raise ValueError("Publisher signing requires a provisioned platform identity")
    config = {k: os.environ[k] for k in keys[sys.platform]}
    if sys.platform == "win32":
        import re

        if not re.fullmatch("[0-9a-fA-F]{40}", config["WIN_CERT_SHA1"]) or not config[
            "WIN_TIMESTAMP_URL"
        ].startswith("https://"):
            raise ValueError("Specify certificate thumbprint and HTTPS timestamp service")
    elif not config["MAC_APP_IDENTITY"].startswith("Developer ID Application: ") or not config[
        "MAC_INSTALLER_IDENTITY"
    ].startswith("Developer ID Installer: "):
        raise ValueError("Expected Apple Developer ID identities")
    return config


def sign_windows(path):
    if signing:
        run(
            "signtool",
            "sign",
            "/sha1",
            signing["WIN_CERT_SHA1"],
            "/fd",
            "SHA256",
            "/tr",
            signing["WIN_TIMESTAMP_URL"],
            "/td",
            "SHA256",
            path,
        )
        run("signtool", "verify", "/pa", "/all", "/v", path)


def notarize(submission, staple):
    run(
        "xcrun",
        "notarytool",
        "submit",
        submission,
        "--keychain-profile",
        signing["MAC_NOTARY_PROFILE"],
        "--wait",
    )
    run("xcrun", "stapler", "staple", staple)
    run("xcrun", "stapler", "validate", staple)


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
        *(
            ["--codesign-identity", signing["MAC_APP_IDENTITY"]]
            if "MAC_APP_IDENTITY" in signing
            else []
        ),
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


TITLE = "Resonance B40"
OUT = Path("output")
APP = Path("dist") / TITLE
if __name__ == "__main__":
    signing = signing_options()
    OUT.mkdir()
    prepare()
    if sys.platform == "win32":
        target = (OUT / "Resonance-B40-Windows-x64.msi").resolve()
        sign_windows(APP / (TITLE + ".exe"))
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
        sign_windows(target)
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
        target = OUT / f"Resonance-B40-Mac-{arch}.pkg"
        bundle = APP.with_suffix(".app")
        import plistlib

        if signing:
            run("codesign", "--verify", "--deep", "--strict", bundle)
            run("ditto", "-c", "-k", "--keepParent", bundle, "application.zip")
            notarize("application.zip", bundle)
            run("spctl", "--assess", "--type", "execute", bundle)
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
            "0.2.40",
            "--component-plist",
            plist,
            "viewer.pkg",
        )
        run(
            "productbuild",
            "--package",
            "viewer.pkg",
            *(["--sign", signing["MAC_INSTALLER_IDENTITY"]] if signing else []),
            target,
        )
        if signing:
            run("pkgutil", "--check-signature", target)
            notarize(target, target)
            run("spctl", "--assess", "--type", "install", target)
        run("sudo", "installer", "-pkg", target, "-target", "/")
        installed = Path("/Applications") / bundle.name
        run("plutil", "-lint", installed / "Contents/Info.plist")
        smoke(installed / "Contents/MacOS" / TITLE)
    else:
        arch = subprocess.check_output(["dpkg", "--print-architecture"], text=True).strip()
        target = OUT / f"Resonance-B40-Linux-{arch}.deb"
        base = Path("deb")
        shutil.copytree(APP, base / "opt/resonance-b40", symlinks=True)
        (base / "DEBIAN").mkdir()
        (base / "DEBIAN/control").write_text(f"""Package: resonance-b40
Version: 0.2.40
Architecture: {arch}
Maintainer: Resonance <noreply@github.com>
Depends: libc6 (>= 2.39), libegl1, libgl1, libopengl0, libxkbcommon0, libxkbcommon-x11-0, libxcb-cursor0, libdbus-1-3, libfontconfig1, libxcb-icccm4, libxcb-keysyms1, libxcb-shape0, libxcb-xinerama0, libxcb-randr0, libxcb-render-util0, libx11-xcb1
Description: Resonance research viewer with checkerboard fMRI preview
""")
        menu = base / "usr/share/applications"
        menu.mkdir(parents=True)
        for suffix, args in (("", ""), (" CPU", " --cpu")):
            (
                menu / ("resonance-b40" + args.strip() + ".desktop")
            ).write_text(f"""[Desktop Entry]
Type=Application
Name={TITLE}{suffix}
Exec="/opt/resonance-b40/{TITLE}"{args}
Terminal=false
Categories=Science;
""")
        run("dpkg-deb", "--root-owner-group", "--build", base, target)
        run("sudo", "apt-get", "install", "-y", "./" + str(target))
        smoke(Path("/opt/resonance-b40") / TITLE)
        run("sudo", "dpkg", "-r", "resonance-b40")
    print(target, hashlib.sha256(target.read_bytes()).hexdigest())
