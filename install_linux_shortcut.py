"""Install a per-user Linux desktop menu entry for the current Python environment."""
import os
from pathlib import Path
import sysconfig


def main():
    launcher = Path(sysconfig.get_path("scripts")) / "book2speech-gui"
    if not launcher.is_file():
        raise SystemExit('Install the desktop extra first with python -m pip install -e ".[desktop]"')
    from src import desktop

    menu = Path(os.getenv("XDG_DATA_HOME", str(Path.home() / ".local/share"))) / "applications"
    menu.mkdir(parents=True, exist_ok=True)
    entry = menu / "book2speech.desktop"
    executable = str(launcher).replace("%", "%%")
    for char in ('\\', '"', '$', '`'):
        executable = executable.replace(char, '\\' + char)
    executable = executable.replace('\\', '\\\\')
    entry.write_text(
        "[Desktop Entry]\nType=Application\nName=Book2Speech\n"
        f'Exec="{executable}" %f\nIcon={desktop.STATIC / "book.svg"}\n'
        "Categories=AudioVideo;Audio;\nTerminal=false\n", encoding="utf-8"
    )
    print(f"Installed {entry}")


if __name__ == "__main__":
    main()
