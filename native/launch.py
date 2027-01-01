"""Offline desktop preview. The package contains a single approved public sample."""

import hashlib
import multiprocessing
import sys
from pathlib import Path


def main():
    # Windowed Windows builds have no inherited console.
    import os

    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication([])
    app.setStyle("Fusion")
    check = "--smoke" in sys.argv
    try:
        from resonance.sample import sample_window

        path = Path(__file__).with_name("sample.nii.gz")
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != "6fd6203c61acfa18d9519b99c7018c383c1e488728b5f41ab689b1352dee0863"
        ):
            raise ValueError("Sample checksum mismatch. Please reinstall Resonance.")
        for mode in ("cpu", "auto") if check else ("cpu" if "--cpu" in sys.argv else "auto",):
            win = sample_window(path, mode)
            win.setWindowTitle("Resonance B37 · Checkerboard preview")
            win.show()
            if not check:
                return app.exec()
            app.processEvents()
            for n in (0, 63):
                win.seek(n)
                app.processEvents()
                if (
                    win.series.frame_index != n
                    or win.series.trace.size != 64
                    or not win.view.pixels[:, :, 1].any()
                    or win.grab().isNull()
                ):
                    raise RuntimeError("Sample rendering failed")
            win.close()
            win.deleteLater()
            app.processEvents()
    except Exception as exc:
        if check:
            if os.environ.get("RESONANCE_CI_SMOKE") == "1":
                import traceback

                with open("smoke-failure.txt", "x", encoding="utf8") as f:
                    traceback.print_exc(file=f)
                return 1
            raise
        QMessageBox.critical(None, "Resonance could not start", str(exc))
        return 1
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
