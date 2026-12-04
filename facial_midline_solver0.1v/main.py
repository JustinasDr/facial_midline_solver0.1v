import customtkinter as ctk

from gui import FacialMidlineApp


def main() -> None:
    ctk.set_appearance_mode("system")
    ctk.set_default_color_theme("blue")
    app = FacialMidlineApp()
    app.mainloop()


if __name__ == "__main__":
    main()
