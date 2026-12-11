"""
Punto de entrada principal de MIRAFLORES 911.
Inicializa la aplicación desacoplada y arranca el ciclo principal de simulación y renderizado.
"""
import ctypes
import sys

if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

from src.graphics.renderer import MirafloresRendererApp


def main() -> None:
    app = MirafloresRendererApp()
    app.run()


if __name__ == "__main__":
    main()
