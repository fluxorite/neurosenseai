#!/usr/bin/env python
"""
NeuroSense AI - Advanced Image Recognition System
Created by: HANSRAJ
PyInstaller Ready | Cross-Platform Compatible
"""
import sys as _sys


def _quiet_interrupt(exc_type, exc, tb):
    if not issubclass(exc_type, KeyboardInterrupt):
        _sys.__excepthook__(exc_type, exc, tb)
        return
    try:
        if _sys.platform == "win32":
            _sys.stdout.write("Interrupted by user. Powering off...\n")
        else:
            _sys.stdout.write(
                "\r\033[K\033[1;33m\u25a0 Interrupted by user. "
                "Powering off...\033[0m\n"
            )
        _sys.stdout.flush()
    except Exception:
        pass


_sys.excepthook = _quiet_interrupt

import os  # noqa: E402
import sys  # noqa: E402
import pickle  # noqa: E402
import warnings  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402
from rich.panel import Panel  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

warnings.filterwarnings("ignore")
console = Console()


def get_base_path():
    """Get base path for PyInstaller compatibility"""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).parent


def get_data_dir():
    """Get platform-independent data directory"""
    if sys.platform == "win32":
        base = Path(os.getenv("APPDATA", Path.home()))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path.home() / ".local" / "share"
    data_dir = base / "NeuroSenseAI"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


class NeuroSenseAI:

    def __init__(self):
        self.data_dir = get_data_dir()
        self.data_path = self.data_dir / "image_data.pkl"
        self.model_path = self.data_dir / "image_model.pkl"
        self.save_dir = self.data_dir / "verified_images"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.image_data = self.load_existing_data()
        self.model = self.load_existing_model()

    def load_existing_data(self):
        if self.data_path.exists():
            try:
                with open(self.data_path, "rb") as f:
                    data = pickle.load(f)
                    if (
                        isinstance(data, dict)
                        and "features" in data
                        and "labels" in data
                        and "label_names" in data
                    ):
                        return data
            except Exception as e:
                console.print(
                    f"[bold yellow]Data load failed: {e}[/bold yellow]"
                )
        return {"features": [], "labels": [], "label_names": {}}

    def load_existing_model(self):
        if self.model_path.exists():
            try:
                with open(self.model_path, "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                console.print(
                    f"[bold yellow]Model load failed: {e}[/bold yellow]"
                )
                return None

    def get_header(self):
        """Create simple header"""
        import base64

        creator = base64.b64decode(
            "Q3JlYXRlZCBieTogSEFOU1JBSg=="
        ).decode("utf-8")
        header_table = Table(show_header=False, box=None, padding=(0, 0))
        header_table.add_row("[bold red]NEURO-SENSE AI[/bold red]")
        header_table.add_row(
            "[bold yellow]Advanced Image Recognition System[/bold yellow]"
        )
        header_table.add_row("")
        header_table.add_row(f"[bold green]{creator}[/bold green]")
        console.print(
            Panel(header_table, border_style="cyan", expand=False, width=60)
        )
        console.print()

    def show_database(self):
        if not self.image_data["label_names"]:
            console.print("[bold red]DATABASE IS EMPTY![/bold red]")
            return False
        table = Table(
            title="📦 AI DATABASE OVERVIEW", style="yellow", show_lines=True
        )
        table.add_column("ID", justify="center", style="cyan")
        table.add_column("Category Name", style="bold white")
        table.add_column("Samples", justify="right", style="green")
        labels = (
            np.array(self.image_data["labels"])
            if self.image_data["labels"]
            else np.array([])
        )
        for idx, name in self.image_data["label_names"].items():
            count = np.count_nonzero(labels == idx) if labels.size > 0 else 0
            table.add_row(str(idx), name, str(count))
        console.print(table)
        return True

    def delete_category(self):
        if self.show_database():
            try:
                cat_id = int(
                    console.input(
                        "[bold yellow]Enter ID to Delete: [/bold yellow]"
                    )
                )
                if cat_id in self.image_data["label_names"]:
                    keep = [
                        i
                        for i, l in enumerate(self.image_data["labels"])
                        if l != cat_id
                    ]
                    self.image_data["features"] = [
                        self.image_data["features"][i] for i in keep
                    ]
                    self.image_data["labels"] = [
                        self.image_data["labels"][i] for i in keep
                    ]
                    del self.image_data["label_names"][cat_id]
                    with open(self.data_path, "wb") as f:
                        pickle.dump(self.image_data, f)

                    unique_labels = set(self.image_data["labels"])
                    if len(unique_labels) >= 2:
                        self.model = MLPClassifier(
                            hidden_layer_sizes=(128, 64),
                            max_iter=500,
                            random_state=42,
                        )
                        self.model.fit(
                            np.array(self.image_data["features"]),
                            np.array(self.image_data["labels"]),
                        )
                        with open(self.model_path, "wb") as f:
                            pickle.dump(self.model, f)
                    else:
                        self.model = None
                        if self.model_path.exists():
                            self.model_path.unlink()
                    console.print(
                        "[bold green]SUCCESS: Category deleted![/bold green]"
                    )
                else:
                    console.print("[bold red]ERROR: Invalid ID.[/bold red]")
            except ValueError:
                console.print("[bold red]ERROR: Invalid Input.[/bold red]")

    def rename_category(self):
        if self.show_database():
            try:
                cat_id = int(
                    console.input(
                        "[bold yellow]Enter ID to Rename: [/bold yellow]"
                    )
                )
                if cat_id in self.image_data["label_names"]:
                    new_name = console.input(
                        "[bold cyan]Enter New Name: [/bold cyan]"
                    )
                    if new_name.strip():
                        self.image_data["label_names"][
                            cat_id
                        ] = new_name.strip()
                        with open(self.data_path, "wb") as f:
                            pickle.dump(self.image_data, f)
                        console.print(
                            "[bold green]SUCCESS: Renamed "
                            "successfully![/bold green]"
                        )
                    else:
                        console.print(
                            "[bold red]ERROR: Name cannot be empty.[/bold red]"
                        )
                else:
                    console.print("[bold red]ERROR: Invalid ID.[/bold red]")
            except ValueError:
                console.print("[bold red]ERROR: Invalid Input.[/bold red]")

    def get_font(self, size):
        """Get font with cross-platform fallback"""
        font_paths = [
            "/system/fonts/Roboto-Bold.ttf",
            "/system/fonts/DroidSans-Bold.ttf",
            "/system/fonts/NotoSans-Bold.ttf",
            "/system/fonts/Roboto-Regular.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/" "LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
        for font_path in font_paths:
            if os.path.exists(font_path):
                try:
                    return ImageFont.truetype(font_path, size)
                except Exception:
                    continue
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            try:
                return ImageFont.load_default()
            except Exception:
                return None

    def save_verified_report(self, original_image_path, label, confidence):
        try:
            src = Image.open(original_image_path).convert("RGBA")
            w, h = src.size
            if w < 900:
                scale = 900 / w
                w = 900
                h = max(int(h * scale), 1)
                lanczos = getattr(Image, "Resampling", Image).LANCZOS
                src = src.resize((w, h), lanczos)

            now = datetime.now()
            date_str = now.strftime("%Y-%m-%d")
            time_str = now.strftime("%H:%M:%S")
            ts = now.strftime("%Y%m%d_%H%M%S")

            pad = max(int(w * 0.025), 18)
            header_h = max(int(w * 0.13), 108)
            footer_h = max(int(w * 0.085), 72)
            total_w = w + pad * 2
            total_h = header_h + h + footer_h + pad * 2
            hh = header_h - pad

            f_title = self.get_font(max(int(w * 0.032), 26))
            f_sub = self.get_font(max(int(w * 0.021), 17))
            f_small = self.get_font(max(int(w * 0.017), 14))

            if confidence >= 75:
                accent = (16, 185, 129)
            elif confidence >= 50:
                accent = (245, 158, 11)
            else:
                accent = (239, 68, 68)
            cyan = (34, 211, 238)

            canvas = Image.new("RGBA", (total_w, total_h), (11, 15, 25, 255))
            draw = ImageDraw.Draw(canvas)

            draw.rounded_rectangle(
                [pad, pad, total_w - pad, header_h],
                radius=14,
                fill=(18, 24, 38, 255),
                outline=(30, 41, 59, 255),
                width=2,
            )
            draw.rounded_rectangle(
                [pad, pad, pad + 6, header_h],
                radius=3,
                fill=accent + (255,),
            )

            icon_r = max(int(hh * 0.28), 20)
            cx = pad + 26 + icon_r
            cy = (pad + header_h) // 2
            draw.ellipse(
                [cx - icon_r, cy - icon_r, cx + icon_r, cy + icon_r],
                fill=accent + (255,),
            )
            lw = max(icon_r // 5, 3)
            draw.line(
                [
                    (cx - icon_r * 0.42, cy + icon_r * 0.02),
                    (cx - icon_r * 0.1, cy + icon_r * 0.35),
                    (cx + icon_r * 0.45, cy - icon_r * 0.32),
                ],
                fill=(255, 255, 255, 255),
                width=lw,
            )

            tx = cx + icon_r + 16
            hy1 = pad + int(hh * 0.16)
            hy2 = pad + int(hh * 0.48)
            if f_small:
                draw.text(
                    (tx, hy1),
                    "AI VERIFIED REPORT",
                    fill=accent + (255,),
                    font=f_small,
                )
            if f_title:
                draw.text(
                    (tx, hy2),
                    f"DETECTED: {label.upper()}",
                    fill=(248, 250, 252, 255),
                    font=f_title,
                )

            bar_w = max(int(w * 0.24), 170)
            bar_h = max(int(hh * 0.11), 10)
            bx2 = total_w - pad - 20
            bx1 = bx2 - bar_w
            by = pad + int(hh * 0.62)
            if f_sub:
                conf_txt = f"{confidence:.1f}%"
                cb = draw.textbbox((0, 0), conf_txt, font=f_sub)
                cw = cb[2] - cb[0]
                draw.text(
                    (bx2 - cw, hy1 - 2),
                    conf_txt,
                    fill=accent + (255,),
                    font=f_sub,
                )
            if f_small:
                draw.text(
                    (bx1, hy1),
                    "CONFIDENCE",
                    fill=(148, 163, 184, 255),
                    font=f_small,
                )
            draw.rounded_rectangle(
                [bx1, by, bx2, by + bar_h],
                radius=bar_h // 2,
                fill=(30, 41, 59, 255),
            )
            pct = min(max(confidence, 0), 100) / 100
            fill_w = max(int(bar_w * pct), 8)
            draw.rounded_rectangle(
                [bx1, by, bx1 + fill_w, by + bar_h],
                radius=bar_h // 2,
                fill=accent + (255,),
            )

            img_y = header_h + pad
            canvas.paste(src, (pad, img_y))
            draw.rectangle(
                [pad, img_y, pad + w - 1, img_y + h - 1],
                outline=(30, 41, 59, 255),
                width=2,
            )

            pill_txt = "AI SCAN  |  AUTHENTIC"
            if f_small:
                pb = draw.textbbox((0, 0), pill_txt, font=f_small)
                pw = (pb[2] - pb[0]) + 44
                ph = (pb[3] - pb[1]) + max(int(w * 0.018), 16)
            else:
                pw, ph = 180, 32
            px2 = pad + w - 16
            px1 = px2 - pw
            py1 = img_y + 16
            py2 = py1 + ph
            overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            odraw = ImageDraw.Draw(overlay)
            odraw.rounded_rectangle(
                [px1, py1, px2, py2],
                radius=ph // 2,
                fill=(11, 15, 25, 195),
                outline=cyan + (220,),
                width=2,
            )
            dot_r = max(ph // 7, 4)
            dx = px1 + 16
            dy = (py1 + py2) // 2
            odraw.ellipse(
                [dx - dot_r, dy - dot_r, dx + dot_r, dy + dot_r],
                fill=cyan + (255,),
            )
            if f_small:
                ty = py1 + (ph - (pb[3] - pb[1])) // 2 - pb[1]
                odraw.text(
                    (dx + 12, ty),
                    pill_txt,
                    fill=(248, 250, 252, 255),
                    font=f_small,
                )
            canvas = Image.alpha_composite(canvas, overlay)
            draw = ImageDraw.Draw(canvas)

            fy1 = img_y + h + pad // 2
            fy2 = total_h - pad
            fh = fy2 - fy1
            draw.rounded_rectangle(
                [pad, fy1, total_w - pad, fy2],
                radius=12,
                fill=(18, 24, 38, 255),
                outline=(30, 41, 59, 255),
                width=2,
            )
            if f_small:
                ry1 = fy1 + int(fh * 0.20)
                ry2 = fy1 + int(fh * 0.56)
                draw.text(
                    (pad + 18, ry1),
                    "Created by: Hansraj",
                    fill=cyan + (255,),
                    font=f_small,
                )
                draw.text(
                    (pad + 18, ry2),
                    f"Date: {date_str}  |  Time: {time_str}",
                    fill=(148, 163, 184, 255),
                    font=f_small,
                )
                ver_txt = "NeuroSense AI v1.0"
                vb = draw.textbbox((0, 0), ver_txt, font=f_small)
                vw = vb[2] - vb[0]
                draw.text(
                    (total_w - pad - 18 - vw, ry1),
                    ver_txt,
                    fill=accent + (255,),
                    font=f_small,
                )
                sub_txt = "Neural Vision Engine"
                sb = draw.textbbox((0, 0), sub_txt, font=f_small)
                sw = sb[2] - sb[0]
                draw.text(
                    (total_w - pad - 18 - sw, ry2),
                    sub_txt,
                    fill=(148, 163, 184, 255),
                    font=f_small,
                )

            filename = f"Verified_{label}_{ts}.jpg"
            save_path = self.save_dir / filename
            canvas.convert("RGB").save(save_path, quality=95)
            return str(save_path)
        except Exception as e:
            console.print(f"[bold red]Save Error: {e}[/bold red]")
            return "Save Failed"

    def update_and_train(self, folder_path, label_name):
        folder = Path(folder_path)
        if not folder.exists():
            console.print(
                f"[bold red]ERROR: Path '{folder_path}' not found.[/bold red]"
            )
            return None

        label_id = None
        for idx, name in self.image_data["label_names"].items():
            if name == label_name:
                label_id = idx
                break
        if label_id is None:
            label_id = (
                max(self.image_data["label_names"].keys(), default=-1) + 1
            )
            self.image_data["label_names"][label_id] = label_name

        added = 0
        for img_file in folder.iterdir():
            if img_file.suffix.lower() not in (
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".webp",
            ):
                continue
            try:
                img = Image.open(img_file).convert("L").resize((64, 64))
                self.image_data["features"].append(
                    np.asarray(img, dtype=np.float32).flatten() / 255.0
                )
                self.image_data["labels"].append(label_id)
                added += 1
            except Exception:
                continue

        if added == 0:
            console.print("[bold red]ERROR: No valid images found.[/bold red]")
            if label_id not in self.image_data["labels"]:
                del self.image_data["label_names"][label_id]
            return None

        with open(self.data_path, "wb") as f:
            pickle.dump(self.image_data, f)
        console.print(
            f"[bold green]Added {added} images to '{label_name}'.[/bold green]"
        )

        if len(set(self.image_data["labels"])) < 2:
            console.print(
                "[bold yellow]Need at least 2 categories "
                "to train.[/bold yellow]"
            )
            return None

        try:
            self.model = MLPClassifier(
                hidden_layer_sizes=(128, 64), max_iter=500, random_state=42
            )
            self.model.fit(
                np.array(self.image_data["features"]),
                np.array(self.image_data["labels"]),
            )
            with open(self.model_path, "wb") as f:
                pickle.dump(self.model, f)
            console.print("[bold green]SUCCESS: Model trained.[/bold green]")
        except Exception as e:
            console.print(f"[bold red]Training Error: {e}[/bold red]")

    def predict(self, image_path):
        if self.model is None:
            console.print(
                "[bold red]ERROR: No trained model. Train first.[/bold red]"
            )
            return None
        try:
            img_path_obj = Path(image_path)
            if not img_path_obj.exists():
                console.print(
                    f"[bold red]ERROR: Image path '{image_path}' "
                    "not found.[/bold red]"
                )
                return
            img = Image.open(img_path_obj).convert("L").resize((64, 64))
            features = np.asarray(img, dtype=np.float32).flatten() / 255.0
            probs = self.model.predict_proba([features])[0]
            best = int(np.argmax(probs))
            label_id = int(self.model.classes_[best])
            confidence = float(probs[best]) * 100
            label = self.image_data["label_names"].get(label_id, "Unknown")
            console.print(
                f"[bold green]DETECTED: {label.upper()} "
                f"({confidence:.1f}%)[/bold green]"
            )
            saved = self.save_verified_report(img_path_obj, label, confidence)
            console.print(f"[bold cyan]Saved: {saved}[/bold cyan]")
        except Exception as e:
            console.print(f"[bold red]Prediction Error: {e}[/bold red]")


def main():
    ai = NeuroSenseAI()
    import select
    import shutil
    import time

    def draw_menu():
        console.clear()
        ai.get_header()
        menu = Table(show_header=False, box=None, padding=(0, 0))
        menu.add_row("[1] 🧠 Update & Train Dataset")
        menu.add_row("[2] 🔍 Vision Prediction Mode")
        menu.add_row("[3] 📦 View Database Samples")
        menu.add_row("[4] 📝 Rename AI Category")
        menu.add_row("[5] ❌ Delete Data Category")
        menu.add_row("[6] 🚪 Exit Neural System")
        console.print(
            Panel(
                menu,
                title="[bold yellow]NEURO-CONTROL PANEL[/bold yellow]",
                border_style="cyan",
                expand=False,
            )
        )
        console.print("[bold green]Select Action: [/bold green]", end="")
        sys.stdout.flush()

    while True:
        try:
            draw_menu()
            last_size = shutil.get_terminal_size()
            while True:
                if sys.platform == "win32":
                    choice = input().strip()
                    break
                ready, _, _ = select.select([sys.stdin], [], [], 0.2)
                if ready:
                    choice = sys.stdin.readline().strip()
                    break
                cur_size = shutil.get_terminal_size()
                if cur_size != last_size:
                    time.sleep(0.15)
                    last_size = shutil.get_terminal_size()
                    draw_menu()
            if choice == "1":
                path = console.input(
                    "[yellow]Enter Folder Path: [/yellow]"
                ).strip(
                    "\"'"
                )
                name = console.input(
                    "[yellow]Enter Category Name: [/yellow]"
                ).strip()
                if path and name:
                    ai.update_and_train(path, name)
                else:
                    console.print(
                        "[bold red]ERROR: Path and name "
                        "cannot be empty.[/bold red]"
                    )
            elif choice == "2":
                path = console.input(
                    "[yellow]Enter Image Path: [/yellow]"
                ).strip("\"'")
                if path and path.lower() != "back":
                    ai.predict(path)
            elif choice == "3":
                ai.show_database()
            elif choice == "4":
                ai.rename_category()
            elif choice == "5":
                ai.delete_category()
            elif choice == "6":
                raise KeyboardInterrupt
            else:
                console.print(
                    "[bold red]Invalid choice. Please select 1-6.[/bold red]"
                )
            console.input("\n[dim]Press Enter to continue...[/dim]")
        except KeyboardInterrupt:
            if sys.platform != "win32" and sys.stdout.isatty():
                sys.stdout.write("\r\033[K")
                sys.stdout.flush()
            console.print(
                "\n[bold red]■ System Terminated. Powering off...[/bold red]"
            )
            sys.exit(0)
        except Exception as e:
            console.print(f"\n[bold red]FATAL ERROR: {e}[/bold red]")
            sys.exit(1)


if __name__ == "__main__":
    main()
