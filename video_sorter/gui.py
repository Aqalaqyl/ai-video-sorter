"""The Video Sorter window."""

from __future__ import annotations

import io
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

from video_sorter.cache import EmbeddingCache, file_identity
from video_sorter.locations import embedding_db_path, model_cache_dir, settings_path
from video_sorter.model import CUSTOM_MODEL, PRESETS, ClipMatcher, ModelError, resolve_model
from video_sorter.gguf_model import GgufMatcher, apply_browse
from video_sorter.organize import MoveResult, move_videos, undo_moves
from video_sorter.media import PreviewReader
from video_sorter.scoring import match_percent, suggested_percent
from video_sorter.search import SearchCancelled, SearchResult, VideoMatch, search_videos

logger = logging.getLogger(__name__)

BACKGROUND = "#f3f4f6"
PANEL = "#ffffff"
INK = "#1f2933"
MUTED = "#52606d"
ACCENT = "#0b6e4f"
CHECKED_BOX = "☑"
UNCHECKED_BOX = "☐"

HELP_TEXT = (
    "Video Sorter looks at several frames from each video and compares them "
    "with the description you type. A vision model (CLIP) runs on this computer. "
    "Your videos are not uploaded. Pick a vision model, or choose Custom and "
    "type any OpenCLIP model, a Hugging Face id such as hf-hub:owner/name, "
    "or browse to a folder of model files. For a GGUF model, choose the model "
    "file and the vision file whose name contains mmproj.\n\n"
    "It can tell visible subjects apart: cooking, sports, animals, weddings, "
    "the beach, and so on. It does not listen to the audio, and a subject that "
    "only appears for a moment is easy to miss unless you choose "
    "“This shows up at least once”.\n\n"
    "The Match column is a percentage. A higher number means the frames look "
    "more like your description. Videos at 40% or above, and close to the best "
    "result, are checked. If nothing reaches 40%, nothing is checked.\n\n"
    "The preview plays every 5th frame with no sound, so you can see the video "
    "without keeping every frame in memory. Click the preview, double-click a "
    "row, or press Enter to open the file in your video player.\n\n"
    "The percentage scale is tuned for the default CLIP model. Another model "
    "still ranks the videos, but the numbers can sit higher or lower.\n\n"
    "The first time you use a model, it is downloaded and kept on this computer. "
    "Later searches reuse what was already read from each file for that model.\n\n"
    "Check the videos you want, then choose the folder they should move to. "
    "Undo puts the last batch back."
)


class App(tk.Tk):
    def __init__(
        self,
        embedder=None,
        cache: EmbeddingCache | None = None,
        settings_file: Path | None = None,
    ) -> None:
        super().__init__()
        self.title("Video Sorter")
        self.geometry("1120x920")
        self.minsize(980, 800)
        self.configure(bg=BACKGROUND)

        self.embedder = embedder if embedder is not None else ClipMatcher(model_cache_dir())
        self._fixed_embedder = embedder
        self.cache = cache if cache is not None else EmbeddingCache(embedding_db_path())
        self.settings_file = settings_file if settings_file is not None else settings_path()

        self.folder_var = tk.StringVar()
        self.query_var = tk.StringVar()
        self.recursive_var = tk.BooleanVar(value=True)
        self.mode_var = tk.StringVar(value="mostly")
        self.model_var = tk.StringVar(value=PRESETS[0].label)
        self.custom_model_var = tk.StringVar()
        self.custom_weights_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Choose a folder and describe the videos you want.")
        self.checked_var = tk.StringVar(value="0 checked of 0")

        self.matches: dict[str, VideoMatch] = {}
        self.result: SearchResult | None = None
        self.last_move: list[tuple[MoveResult, VideoMatch]] = []
        self.last_destination = ""
        self.searching = False
        self.cancel_event = threading.Event()
        self.queue: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self._empty_polls = 0
        self._preview_path: Path | None = None
        self.preview_photo: ImageTk.PhotoImage | None = None
        self._preview_generation = 0
        self._preview_stop = threading.Event()
        self._preview_reader: PreviewReader | None = None
        self._preview_thread: threading.Thread | None = None
        self._preview_job: str | None = None
        self._preview_queue: queue.Queue[bytes] = queue.Queue(maxsize=2)

        self._configure_style()
        self._build()
        self._load_settings()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure(".", background=BACKGROUND, foreground=INK, font=("TkDefaultFont", 11))
        style.configure("TFrame", background=BACKGROUND)
        style.configure("Card.TFrame", background=PANEL)
        style.configure("TLabel", background=BACKGROUND, foreground=INK, font=("TkDefaultFont", 11))
        style.configure("Card.TLabel", background=PANEL, foreground=INK, font=("TkDefaultFont", 11))
        style.configure("Header.TLabel", background=BACKGROUND, foreground=INK, font=("TkDefaultFont", 22, "bold"))
        style.configure("Sub.TLabel", background=BACKGROUND, foreground=MUTED, font=("TkDefaultFont", 11))
        style.configure("Hint.TLabel", background=BACKGROUND, foreground=MUTED, font=("TkDefaultFont", 10))
        style.configure("Step.TLabel", background=BACKGROUND, foreground=INK, font=("TkDefaultFont", 12, "bold"))
        style.configure("TCheckbutton", background=BACKGROUND, foreground=INK, font=("TkDefaultFont", 11))
        style.configure("TRadiobutton", background=BACKGROUND, foreground=INK, font=("TkDefaultFont", 11))
        style.configure("TButton", padding=(10, 6), font=("TkDefaultFont", 11))
        style.configure(
            "Accent.TButton",
            padding=(14, 8),
            font=("TkDefaultFont", 11, "bold"),
            background=ACCENT,
            foreground="#ffffff",
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#095c42"), ("disabled", "#9bb8ae")],
            foreground=[("disabled", "#f4f7f6")],
        )
        style.configure(
            "Treeview",
            rowheight=30,
            font=("TkDefaultFont", 11),
            background=PANEL,
            fieldbackground=PANEL,
            foreground=INK,
        )
        style.configure("Treeview.Heading", font=("TkDefaultFont", 11, "bold"))
        style.map("Treeview", background=[("selected", "#d9efe6")], foreground=[("selected", INK)])

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(6, weight=1)

        header = ttk.Frame(self, padding=(20, 16, 20, 0))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="Video Sorter", style="Header.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            header,
            text=(
                "Find videos by what is in them, then move the matches into another folder. "
                "Recognition runs on this computer. Your videos are not uploaded."
            ),
            style="Sub.TLabel",
            wraplength=1000,
            justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))

        step_one = ttk.Frame(self, padding=(20, 14, 20, 0))
        step_one.grid(row=1, column=0, sticky="ew")
        step_one.columnconfigure(1, weight=1)
        ttk.Label(step_one, text="1. Folder to search", style="Step.TLabel").grid(row=0, column=0, sticky="w")
        self.folder_entry = ttk.Entry(step_one, textvariable=self.folder_var)
        self.folder_entry.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.browse_button = ttk.Button(step_one, text="Browse…", command=self.browse_folder)
        self.browse_button.grid(row=1, column=2, padx=(8, 0), pady=(6, 0))
        self.recursive_check = ttk.Checkbutton(
            step_one,
            text="Include subfolders",
            variable=self.recursive_var,
        )
        self.recursive_check.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))

        step_two = ttk.Frame(self, padding=(20, 12, 20, 0))
        step_two.grid(row=2, column=0, sticky="ew")
        step_two.columnconfigure(0, weight=1)
        ttk.Label(step_two, text="2. What kind of videos do you want?", style="Step.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.query_entry = ttk.Entry(step_two, textvariable=self.query_var, font=("TkDefaultFont", 13))
        self.query_entry.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.query_entry.bind("<Return>", lambda _event: self.start_search())
        ttk.Label(
            step_two,
            text="Examples: cooking, soccer, nature, a wedding, cats playing",
            style="Hint.TLabel",
        ).grid(row=2, column=0, sticky="w", pady=(4, 0))
        modes = ttk.Frame(step_two)
        modes.grid(row=3, column=0, sticky="w", pady=(6, 0))
        mostly = ttk.Radiobutton(
            modes,
            text="The video is mostly about this",
            value="mostly",
            variable=self.mode_var,
        )
        once = ttk.Radiobutton(
            modes,
            text="This shows up at least once",
            value="once",
            variable=self.mode_var,
        )
        mostly.grid(row=0, column=0, sticky="w")
        once.grid(row=0, column=1, sticky="w", padx=(16, 0))
        self.mode_radios = (mostly, once)

        model_row = ttk.Frame(step_two)
        model_row.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        ttk.Label(model_row, text="Vision model").grid(row=0, column=0, sticky="w")
        self.model_combo = ttk.Combobox(
            model_row,
            textvariable=self.model_var,
            values=[preset.label for preset in PRESETS] + [CUSTOM_MODEL],
            state="readonly",
            width=42,
        )
        self.model_combo.grid(row=0, column=1, sticky="w", padx=(8, 0))
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_selected)

        self.custom_row = ttk.Frame(step_two)
        self.custom_row.grid(row=5, column=0, sticky="ew", pady=(6, 0))
        self.custom_row.columnconfigure(1, weight=1)
        self.custom_row.columnconfigure(4, weight=1)
        ttk.Label(self.custom_row, text="Model").grid(row=0, column=0, sticky="w")
        self.custom_model_entry = ttk.Entry(self.custom_row, textvariable=self.custom_model_var)
        self.custom_model_entry.grid(row=0, column=1, sticky="ew", padx=(8, 8))
        self.model_folder_button = ttk.Button(self.custom_row, text="Browse…", command=self._browse_model_folder)
        self.model_folder_button.grid(row=0, column=2, sticky="w", padx=(0, 12))
        ttk.Label(self.custom_row, text="Weights").grid(row=0, column=3, sticky="w")
        self.custom_weights_entry = ttk.Entry(self.custom_row, textvariable=self.custom_weights_var)
        self.custom_weights_entry.grid(row=0, column=4, sticky="ew", padx=(8, 8))
        self.weights_button = ttk.Button(self.custom_row, text="Browse…", command=self._browse_weights)
        self.weights_button.grid(row=0, column=5, sticky="e")
        ttk.Label(
            self.custom_row,
            text="Browse to a model folder, a .gguf model plus its mmproj file, ViT-L-14 and openai, or hf-hub:owner/name.",
            style="Hint.TLabel",
        ).grid(row=1, column=0, columnspan=6, sticky="w", pady=(4, 0))
        self.custom_row.grid_remove()

        actions = ttk.Frame(self, padding=(20, 12, 20, 0))
        actions.grid(row=3, column=0, sticky="ew")
        self.find_button = ttk.Button(
            actions,
            text="Find matching videos",
            style="Accent.TButton",
            command=self.start_search,
        )
        self.find_button.grid(row=0, column=0, sticky="w")
        self.cancel_button = ttk.Button(actions, text="Stop", command=self.cancel_search, state="disabled")
        self.cancel_button.grid(row=0, column=1, sticky="w", padx=(8, 0))

        progress_row = ttk.Frame(self, padding=(20, 10, 20, 0))
        progress_row.grid(row=4, column=0, sticky="ew")
        progress_row.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(progress_row, mode="determinate", maximum=100)
        self.progress.grid(row=0, column=0, sticky="ew")
        ttk.Label(progress_row, textvariable=self.status_var, style="Sub.TLabel", wraplength=1040).grid(
            row=1, column=0, sticky="w", pady=(6, 0)
        )

        ttk.Label(self, text="3. Review matches, then move the checked videos", style="Step.TLabel").grid(
            row=5, column=0, sticky="w", padx=20, pady=(12, 0)
        )

        body = ttk.Frame(self, padding=(20, 8, 20, 0))
        body.grid(row=6, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=0)
        body.rowconfigure(0, weight=1)

        tree_frame = ttk.Frame(body)
        tree_frame.grid(row=0, column=0, sticky="nsew")
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            tree_frame,
            columns=("move", "match", "file", "folder"),
            show="headings",
            selectmode="browse",
            height=8,
        )
        self.tree.heading("move", text="Move")
        self.tree.heading("match", text="Match %")
        self.tree.heading("file", text="File")
        self.tree.heading("folder", text="Current folder")
        self.tree.column("move", width=64, anchor="center", stretch=False)
        self.tree.column("match", width=90, anchor="center", stretch=False)
        self.tree.column("file", width=260, anchor="w", stretch=True)
        self.tree.column("folder", width=240, anchor="w", stretch=True)
        self.tree.tag_configure("strong", background="#e5f6e8")
        self.tree.tag_configure("possible", background="#f8f3dd")
        self.tree.tag_configure("weak", background="#f7f7f8")
        self.tree.tag_configure("unlikely", foreground="#6b7280")
        self.tree.tag_configure("error", foreground="#9b1c1c")
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.tree.bind("<Button-1>", self._on_tree_click)
        self.tree.bind("<space>", self._on_space)
        self.tree.bind("<Double-1>", self._on_double_click)
        self.tree.bind("<Return>", self._on_open_key)

        preview = ttk.Frame(body, style="Card.TFrame", padding=12)
        preview.grid(row=0, column=1, sticky="ns", padx=(12, 0))
        preview.configure(width=280)
        ttk.Label(preview, text="Preview", style="Card.TLabel", font=("TkDefaultFont", 12, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        self.preview_photo = self._preview_canvas(None)
        self.preview_image = tk.Label(preview, image=self.preview_photo, bg=PANEL, bd=0, cursor="arrow")
        self.preview_image.grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.preview_image.bind("<Button-1>", self._on_preview_click)
        ttk.Label(
            preview,
            text="Silent, every 5th frame. Click to open.",
            style="Card.TLabel",
            foreground=MUTED,
            wraplength=280,
            justify="left",
        ).grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.preview_title = ttk.Label(preview, text="", style="Card.TLabel", wraplength=250, justify="left")
        self.preview_title.grid(row=3, column=0, sticky="w", pady=(8, 0))
        self.preview_detail = ttk.Label(
            preview,
            text="",
            style="Card.TLabel",
            foreground=MUTED,
            wraplength=250,
            justify="left",
        )
        self.preview_detail.grid(row=4, column=0, sticky="w", pady=(4, 0))
        self.open_button = ttk.Button(
            preview,
            text="Open video",
            style="Accent.TButton",
            command=self.open_selected_video,
            state="disabled",
        )
        self.open_button.grid(row=5, column=0, sticky="ew", pady=(10, 0))

        footer = ttk.Frame(self, padding=(20, 10, 20, 16))
        footer.grid(row=7, column=0, sticky="ew")
        ttk.Button(footer, text="Check suggested", command=self._check_suggested).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(footer, text="Check all", command=lambda: self._set_all(True)).grid(row=0, column=1, padx=(0, 6))
        ttk.Button(footer, text="Check none", command=lambda: self._set_all(False)).grid(row=0, column=2, padx=(0, 8))
        self.footer_open_button = ttk.Button(footer, text="Open video", command=self.open_selected_video, state="disabled")
        self.footer_open_button.grid(row=0, column=3, padx=(0, 12))
        self.move_button = ttk.Button(
            footer,
            text="Move checked videos…",
            style="Accent.TButton",
            command=self.move_checked,
            state="disabled",
        )
        self.move_button.grid(row=0, column=4, padx=(0, 8))
        self.undo_button = ttk.Button(footer, text="Undo last move", command=self.undo_last_move, state="disabled")
        self.undo_button.grid(row=0, column=5)
        ttk.Label(footer, textvariable=self.checked_var, style="Sub.TLabel").grid(row=0, column=6, padx=(16, 0))

        menu = tk.Menu(self)
        file_menu = tk.Menu(menu, tearoff=0)
        file_menu.add_command(label="Choose folder…", command=self.browse_folder)
        file_menu.add_command(label="Open selected video", command=self.open_selected_video)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self._on_close)
        menu.add_cascade(label="File", menu=file_menu)
        tools_menu = tk.Menu(menu, tearoff=0)
        tools_menu.add_command(label="Clear saved frame data", command=self._clear_cache)
        menu.add_cascade(label="Tools", menu=tools_menu)
        help_menu = tk.Menu(menu, tearoff=0)
        help_menu.add_command(label="How matching works", command=self._show_help)
        menu.add_cascade(label="Help", menu=help_menu)
        self.configure(menu=menu)

        self.query_entry.focus_set()

    def browse_folder(self) -> None:
        initial = self.folder_var.get().strip()
        start = initial if initial and Path(initial).is_dir() else str(Path.home())
        chosen = filedialog.askdirectory(
            title="Choose the folder that contains your videos",
            initialdir=start,
            parent=self,
        )
        if chosen:
            self.folder_var.set(chosen)
            self.query_entry.focus_set()

    def start_search(self) -> None:
        if self.searching:
            return
        raw_folder = self.folder_var.get().strip()
        query = self.query_var.get().strip()
        if not raw_folder:
            messagebox.showinfo("Choose a folder", "Choose the folder that contains your videos.", parent=self)
            return
        folder = Path(raw_folder).expanduser()
        if not folder.is_dir():
            messagebox.showerror("Folder not found", f"That folder does not exist:\n{folder}", parent=self)
            return
        if not query:
            messagebox.showinfo(
                "Describe the videos",
                "Type what the videos should show, such as cooking or soccer.",
                parent=self,
            )
            self.query_entry.focus_set()
            return
        mode = self.mode_var.get()
        if mode not in {"mostly", "once"}:
            mode = "mostly"
            self.mode_var.set(mode)
        try:
            self._prepare_embedder()
        except ModelError as error:
            messagebox.showerror("Vision model", str(error), parent=self)
            return
        self._save_settings()
        self._clear_results()
        self.searching = True
        self._empty_polls = 0
        self.cancel_event.clear()
        self._set_busy(True)
        self.status_var.set("Looking through the folder…")
        self.worker = threading.Thread(
            target=self._search_thread,
            args=(folder, query, bool(self.recursive_var.get()), mode),
            daemon=True,
        )
        self.worker.start()
        self.after(100, self._drain_queue)

    def cancel_search(self) -> None:
        if self.searching:
            self.cancel_event.set()
            self.status_var.set("Stopping…")

    def show_matches(self, result: SearchResult) -> None:
        self.result = result
        self._clear_results()
        self._finish_progress()
        if result.videos_found == 0:
            self.status_var.set("No videos found in that folder.")
            self._update_checked_label()
            return
        cutoff = suggested_percent([match.score for match in result.matches])
        for match in result.matches:
            checked = cutoff is not None and match.error is None and match_percent(match.score) >= cutoff
            self._insert_match(match, checked)
        children = self.tree.get_children()
        if children:
            self.tree.selection_set(children[0])
            self.tree.focus(children[0])
            self._show_preview(self.matches[children[0]])
        checked = self._checked_count()
        failed = sum(1 for match in result.matches if match.error)
        if checked == 1:
            message = (
                f"Looked at {result.videos_found} videos. 1 video looks like “{result.query}” and is checked. "
                "Click a box to change one, then choose where to move the checked videos."
            )
        elif checked:
            message = (
                f"Looked at {result.videos_found} videos. {checked} videos look like “{result.query}” and are checked. "
                "Click a box to change one, then choose where to move the checked videos."
            )
        else:
            message = (
                f"Looked at {result.videos_found} videos. None of them clearly match “{result.query}”. "
                "The closest are at the top, and nothing is checked."
            )
        if failed:
            message += f" {failed} could not be read."
        self.status_var.set(message)
        self._update_checked_label()

    def move_checked(self) -> None:
        if not self._checked_items():
            messagebox.showinfo("Nothing checked", "Check the videos you want to move.", parent=self)
            return
        initial = self.last_destination or self.folder_var.get().strip() or str(Path.home())
        start = initial if Path(initial).is_dir() else str(Path.home())
        chosen = filedialog.askdirectory(
            title="Where should the matching videos be moved?",
            initialdir=start,
            parent=self,
        )
        if not chosen:
            return
        destination = Path(chosen)
        self.last_destination = str(destination)
        self._save_settings()
        self.move_checked_to(destination, confirm=True)

    def move_checked_to(self, destination: Path, confirm: bool = True) -> None:
        selected = self._checked_items()
        if not selected:
            messagebox.showinfo("Nothing checked", "Check the videos you want to move.", parent=self)
            return
        count = len(selected)
        noun = "video" if count == 1 else "videos"
        if confirm:
            agreed = messagebox.askyesno(
                "Move videos",
                f"Move {count} {noun} to:\n{destination}\n\n"
                "They will leave their current folders. "
                "If a file with the same name is already there, the moved file is renamed.",
                parent=self,
            )
            if not agreed:
                return
        results = move_videos([match.path for _iid, match in selected], destination)
        self._apply_move_results(selected, results)

    def undo_last_move(self, confirm: bool = True) -> None:
        if not self.last_move:
            return
        count = len(self.last_move)
        noun = "video" if count == 1 else "videos"
        if confirm and not messagebox.askyesno(
            "Undo the last move",
            f"Move {count} {noun} back to where they were?",
            parent=self,
        ):
            return
        undone = undo_moves([result for result, _match in self.last_move])
        restored = 0
        failures: list[str] = []
        for (result, match), undo in zip(self.last_move, undone):
            if not undo.restored or undo.restored_to is None:
                failures.append(f"{match.path.name}: {undo.detail}")
                continue
            restored += 1
            if result.destination is not None:
                self.cache.relocate(result.destination, undo.restored_to)
            self._insert_match(replace(match, path=undo.restored_to), checked=False)
        self.last_move = []
        self.undo_button.configure(state="disabled")
        self._update_checked_label()
        back = "video" if restored == 1 else "videos"
        self.status_var.set(f"Moved {restored} {back} back.")
        if failures:
            messagebox.showwarning(
                "Some videos were not moved back",
                "\n".join(failures[:8]),
                parent=self,
            )

    def open_selected_video(self) -> None:
        path = self._preview_path
        if path is None or not path.exists():
            messagebox.showinfo("Video is not there", "That file is no longer in this location.", parent=self)
            return
        open_with_system(path)

    def _search_thread(self, folder: Path, query: str, recursive: bool, mode: str) -> None:
        try:
            result = search_videos(
                folder,
                query,
                recursive,
                self.embedder,
                self.cache,
                mode=mode,
                cancel_event=self.cancel_event,
                progress=lambda done, total, message: self.queue.put(("progress", done, total, message)),
            )
        except SearchCancelled:
            self.queue.put(("cancelled",))
        except ModelError as error:
            self.queue.put(("error", str(error)))
        except Exception as error:
            logger.exception("Search failed")
            self.queue.put(("error", f"Something went wrong while searching.\n\n{error}"))
        else:
            self.queue.put(("done", result))

    def _drain_queue(self) -> None:
        finished = False
        try:
            while True:
                message = self.queue.get_nowait()
                if self._handle_message(message):
                    finished = True
        except queue.Empty:
            pass
        worker_alive = self.worker is not None and self.worker.is_alive()
        if worker_alive:
            self._empty_polls = 0
            self.after(100, self._drain_queue)
            return
        if self.searching and not finished:
            self._empty_polls += 1
            if self._empty_polls < 10:
                self.after(100, self._drain_queue)
                return
            self.searching = False
            self._set_busy(False)
            self.status_var.set("The search stopped unexpectedly.")

    def _handle_message(self, message: tuple) -> bool:
        kind = message[0]
        if kind == "progress":
            _kind, done, total, text = message
            self._show_progress(done, total, text)
            return False
        if kind == "done":
            self.searching = False
            self._set_busy(False)
            self.show_matches(message[1])
            return True
        if kind == "cancelled":
            self.searching = False
            self._set_busy(False)
            self._reset_progress()
            self.status_var.set("Search stopped. You can start it again.")
            return True
        if kind == "error":
            self.searching = False
            self._set_busy(False)
            self._reset_progress()
            self.status_var.set("The search did not finish.")
            messagebox.showerror("Could not search", message[1], parent=self)
            return True
        return False

    def _show_progress(self, done: int, total: int, text: str) -> None:
        self.status_var.set(text)
        if total <= 0:
            if str(self.progress.cget("mode")) != "indeterminate":
                self.progress.configure(mode="indeterminate")
                self.progress.start(12)
            return
        if str(self.progress.cget("mode")) != "determinate":
            self.progress.stop()
            self.progress.configure(mode="determinate")
        self.progress.configure(maximum=max(total, 1))
        self.progress["value"] = done

    def _finish_progress(self) -> None:
        if str(self.progress.cget("mode")) != "determinate":
            self.progress.stop()
            self.progress.configure(mode="determinate")
        self.progress.configure(maximum=100)
        self.progress["value"] = 100

    def _reset_progress(self) -> None:
        if str(self.progress.cget("mode")) != "determinate":
            self.progress.stop()
            self.progress.configure(mode="determinate")
        self.progress.configure(maximum=100)
        self.progress["value"] = 0

    def _insert_match(self, match: VideoMatch, checked: bool) -> None:
        iid = file_identity(match.path)
        if self.tree.exists(iid):
            self.tree.delete(iid)
        self.matches[iid] = match
        label = "Could not read" if match.error else match.label
        self.tree.insert(
            "",
            "end",
            iid=iid,
            values=(_box(checked), label, match.path.name, str(match.path.parent)),
            tags=(_tag_for(match),),
        )

    def _clear_results(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self.matches.clear()
        self._show_preview(None)
        self._update_checked_label()

    def _checked_items(self) -> list[tuple[str, VideoMatch]]:
        selected = []
        for iid in self.tree.get_children():
            if self.tree.set(iid, "move") == CHECKED_BOX and iid in self.matches:
                selected.append((iid, self.matches[iid]))
        return selected

    def _checked_count(self) -> int:
        return sum(1 for iid in self.tree.get_children() if self.tree.set(iid, "move") == CHECKED_BOX)

    def _update_checked_label(self) -> None:
        total = len(self.tree.get_children())
        checked = self._checked_count()
        self.checked_var.set(f"{checked} checked of {total}")
        if not self.searching:
            self.move_button.configure(state="normal" if checked else "disabled")

    def _toggle(self, iid: str) -> None:
        if not self.tree.exists(iid):
            return
        current = self.tree.set(iid, "move")
        self.tree.set(iid, "move", UNCHECKED_BOX if current == CHECKED_BOX else CHECKED_BOX)
        self._update_checked_label()

    def _set_all(self, checked: bool) -> None:
        value = _box(checked)
        for iid in self.tree.get_children():
            self.tree.set(iid, "move", value)
        self._update_checked_label()

    def _check_suggested(self) -> None:
        if self.result is None:
            return
        cutoff = suggested_percent([match.score for match in self.result.matches])
        for match in self.result.matches:
            iid = file_identity(match.path)
            if not self.tree.exists(iid):
                continue
            yes = cutoff is not None and match.error is None and match_percent(match.score) >= cutoff
            self.tree.set(iid, "move", _box(yes))
        self._update_checked_label()

    def _apply_move_results(self, selected: list[tuple[str, VideoMatch]], results: list[MoveResult]) -> None:
        moved = 0
        failures: list[str] = []
        history: list[tuple[MoveResult, VideoMatch]] = []
        for (iid, match), result in zip(selected, results):
            if not result.moved or result.destination is None:
                failures.append(f"{match.path.name}: {result.detail}")
                continue
            moved += 1
            history.append((result, match))
            self.cache.relocate(result.source, result.destination)
            if self.tree.exists(iid):
                self.tree.delete(iid)
            self.matches.pop(iid, None)
        self.last_move = history
        self.undo_button.configure(state="normal" if history else "disabled")
        self._update_checked_label()
        if moved and not failures:
            folder = history[0][0].destination.parent if history[0][0].destination is not None else ""
            noun = "video" if moved == 1 else "videos"
            if self.tree.get_children():
                self.status_var.set(
                    f"Moved {moved} {noun} to {folder}. They are off the list. "
                    "Check more videos to move those somewhere else."
                )
            else:
                self.status_var.set(f"Moved {moved} {noun} to {folder}. The list is clear.")
        elif moved:
            self.status_var.set(f"Moved {moved}. {len(failures)} were left in place.")
            messagebox.showwarning("Some videos were not moved", "\n".join(failures[:8]), parent=self)
        else:
            self.status_var.set("Nothing was moved.")
            messagebox.showinfo("Nothing was moved", "\n".join(failures[:8]) or "No files were moved.", parent=self)

    def _on_select(self, _event=None) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        match = self.matches.get(selected[0])
        if match is not None:
            self._show_preview(match)

    def _on_tree_click(self, event) -> None:
        if self.tree.identify_region(event.x, event.y) != "cell":
            return
        if self.tree.identify_column(event.x) != "#1":
            return
        row = self.tree.identify_row(event.y)
        if row:
            self._toggle(row)

    def _on_space(self, _event=None):
        for row in self.tree.selection():
            self._toggle(row)
        return "break"

    def _on_double_click(self, _event=None) -> None:
        self.open_selected_video()

    def _on_open_key(self, _event=None):
        self.open_selected_video()
        return "break"

    def _on_preview_click(self, _event=None) -> None:
        if self._preview_path is not None:
            self.open_selected_video()

    def _preview_canvas(self, image: Image.Image | None) -> ImageTk.PhotoImage:
        canvas = Image.new("RGB", (300, 130), PANEL)
        drawing = ImageDraw.Draw(canvas)
        if image is None:
            drawing.multiline_text(
                (24, 48),
                "Select a video to preview it.",
                fill=MUTED,
            )
        else:
            frame = image.convert("RGB")
            frame.thumbnail((300, 130), Image.Resampling.LANCZOS)
            x = (300 - frame.width) // 2
            y = (130 - frame.height) // 2
            canvas.paste(frame, (x, y))
        drawing.rectangle((0, 0, 299, 129), outline="#d9dee7")
        return ImageTk.PhotoImage(canvas)

    def _show_preview(self, match: VideoMatch | None) -> None:
        self._stop_preview()
        picture = None
        if match is not None and match.thumbnail:
            with Image.open(io.BytesIO(match.thumbnail)) as image:
                picture = image.convert("RGB")
                picture.load()
        self.preview_photo = self._preview_canvas(picture)
        self.preview_image.configure(image=self.preview_photo)
        if match is None:
            self.preview_title.configure(text="")
            self.preview_detail.configure(text="")
            self.open_button.configure(state="disabled")
            self.footer_open_button.configure(state="disabled")
            self.preview_image.configure(cursor="arrow")
            self._preview_path = None
            return
        self.preview_title.configure(text=match.path.name)
        self.preview_detail.configure(text=_detail_text(match))
        can_open = match.path.is_file()
        self.open_button.configure(state="normal" if can_open else "disabled")
        self.footer_open_button.configure(state="normal" if can_open else "disabled")
        self.preview_image.configure(cursor="hand2" if can_open else "arrow")
        self._preview_path = match.path
        if can_open and match.error is None:
            self._start_preview(match.path)

    def _start_preview(self, path: Path) -> None:
        generation = self._preview_generation
        self._preview_stop = threading.Event()
        self._preview_queue = queue.Queue(maxsize=2)
        reader = PreviewReader(path)
        self._preview_reader = reader
        thread = threading.Thread(
            target=_read_preview_frames,
            args=(reader, self._preview_stop, self._preview_queue),
            daemon=True,
        )
        self._preview_thread = thread
        thread.start()
        self._preview_job = self.after(160, self._advance_preview, generation)

    def _advance_preview(self, generation: int) -> None:
        self._preview_job = None
        if generation != self._preview_generation:
            return
        try:
            jpeg = self._preview_queue.get_nowait()
        except queue.Empty:
            jpeg = None
        if jpeg is not None:
            self._show_jpeg(jpeg)
        self._preview_job = self.after(160, self._advance_preview, generation)

    def _show_jpeg(self, jpeg: bytes) -> None:
        try:
            with Image.open(io.BytesIO(jpeg)) as image:
                picture = image.convert("RGB")
                picture.load()
        except (OSError, ValueError):
            return
        self.preview_photo = self._preview_canvas(picture)
        self.preview_image.configure(image=self.preview_photo)

    def _stop_preview(self) -> None:
        self._preview_generation += 1
        self._preview_stop.set()
        reader = self._preview_reader
        self._preview_reader = None
        if reader is not None:
            reader.close()
        thread = self._preview_thread
        self._preview_thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2)
        job = self._preview_job
        self._preview_job = None
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass

    def _set_busy(self, busy: bool) -> None:
        state = "disabled" if busy else "normal"
        for widget in (
            self.folder_entry,
            self.browse_button,
            self.query_entry,
            self.find_button,
            self.recursive_check,
            self.custom_model_entry,
            self.model_folder_button,
            self.custom_weights_entry,
            self.weights_button,
        ):
            widget.configure(state=state)
        self.model_combo.configure(state="disabled" if busy else "readonly")
        for radio in self.mode_radios:
            radio.configure(state=state)
        self.cancel_button.configure(state="normal" if busy else "disabled")
        if busy:
            self.move_button.configure(state="disabled")
            self.undo_button.configure(state="disabled")
        else:
            self._update_checked_label()
            self.undo_button.configure(state="normal" if self.last_move else "disabled")

    def _load_settings(self) -> None:
        try:
            data = json.loads(Path(self.settings_file).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            return
        if not isinstance(data, dict):
            return
        folder = data.get("folder")
        if isinstance(folder, str):
            self.folder_var.set(folder)
        query = data.get("query")
        if isinstance(query, str):
            self.query_var.set(query)
        self.recursive_var.set(bool(data.get("recursive", True)))
        mode = data.get("mode")
        if mode in {"mostly", "once"}:
            self.mode_var.set(mode)
        model = data.get("model")
        if isinstance(model, str) and model in {preset.label for preset in PRESETS} | {CUSTOM_MODEL}:
            self.model_var.set(model)
        custom_model = data.get("custom_model")
        if isinstance(custom_model, str):
            self.custom_model_var.set(custom_model)
        custom_weights = data.get("custom_weights")
        if isinstance(custom_weights, str):
            self.custom_weights_var.set(custom_weights)
        self._toggle_custom_model()
        destination = data.get("destination")
        if isinstance(destination, str):
            self.last_destination = destination

    def _save_settings(self) -> None:
        data = {
            "folder": self.folder_var.get().strip(),
            "query": self.query_var.get().strip(),
            "recursive": bool(self.recursive_var.get()),
            "mode": self.mode_var.get(),
            "model": self.model_var.get(),
            "custom_model": self.custom_model_var.get().strip(),
            "custom_weights": self.custom_weights_var.get().strip(),
            "destination": self.last_destination,
        }
        try:
            path = Path(self.settings_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError:
            logger.warning("Could not save settings", exc_info=True)

    def _clear_cache(self) -> None:
        agreed = messagebox.askyesno(
            "Clear saved frame data",
            "The next search will read every video again.",
            parent=self,
        )
        if not agreed:
            return
        self.cache.clear()
        self.status_var.set("Cleared the saved frame data. The next search will read the videos again.")

    def _on_model_selected(self, _event=None) -> None:
        self._toggle_custom_model()

    def _toggle_custom_model(self) -> None:
        if self.model_var.get() == CUSTOM_MODEL:
            self.custom_row.grid()
        else:
            self.custom_row.grid_remove()

    def _browse_model_folder(self) -> None:
        current = self.custom_model_var.get().strip().removeprefix("local-dir:")
        start = current if current and Path(current).expanduser().is_dir() else str(Path.home())
        chosen = filedialog.askdirectory(
            title="Choose a local model folder",
            initialdir=start,
            parent=self,
        )
        if not chosen:
            return
        model_text, weights_text = apply_browse(self.custom_model_var.get(), self.custom_weights_var.get(), chosen, "folder")
        self.custom_model_var.set(model_text)
        self.custom_weights_var.set(weights_text)
        self.model_var.set(CUSTOM_MODEL)
        self._toggle_custom_model()

    def _browse_weights(self) -> None:
        selected = filedialog.askopenfilename(
            parent=self,
            title="Choose model weights",
            filetypes=[
                ("GGUF model", "*.gguf"),
                ("Model weights", "*.pt *.bin *.pth *.safetensors *.ckpt"),
                ("All files", "*.*"),
            ],
        )
        if not selected:
            return
        model_text, weights_text = apply_browse(
            self.custom_model_var.get(),
            self.custom_weights_var.get(),
            selected,
            "file",
        )
        self.custom_model_var.set(model_text)
        self.custom_weights_var.set(weights_text)
        self.model_var.set(CUSTOM_MODEL)
        self._toggle_custom_model()

    def _prepare_embedder(self) -> None:
        if self._fixed_embedder is not None:
            self.embedder = self._fixed_embedder
            return
        choice = resolve_model(
            self.model_var.get(),
            self.custom_model_var.get(),
            self.custom_weights_var.get(),
        )
        current = self.embedder
        closer = getattr(current, "close", None)
        same_clip = isinstance(current, ClipMatcher) and current.model_id == choice.model_id
        same_gguf = isinstance(current, GgufMatcher) and current.base_model_id == choice.model_id
        if same_clip or same_gguf:
            current.label = choice.label
            return
        if closer is not None and current is not None:
            closer()
        if choice.model_name.startswith("gguf:"):
            self.embedder = GgufMatcher(
                choice.model_name.removeprefix("gguf:"),
                choice.pretrained,
                label=choice.label,
            )
            return
        self.embedder = ClipMatcher(
            model_cache_dir(),
            choice.model_name,
            choice.pretrained,
            label=choice.label,
        )

    def _show_help(self) -> None:
        messagebox.showinfo("How matching works", HELP_TEXT, parent=self)

    def _on_close(self) -> None:
        self.cancel_event.set()
        self.destroy()

    def destroy(self) -> None:
        try:
            self._stop_preview()
        except Exception:
            logger.warning("Could not stop the preview", exc_info=True)
        super().destroy()


def _box(checked: bool) -> str:
    return CHECKED_BOX if checked else UNCHECKED_BOX


def _tag_for(match: VideoMatch) -> str:
    if match.error:
        return "error"
    percent = match_percent(match.score)
    if percent >= 70:
        return "strong"
    if percent >= 50:
        return "possible"
    if percent >= 40:
        return "weak"
    return "unlikely"


def _detail_text(match: VideoMatch) -> str:
    if match.error:
        return f"Could not read this file.\n{match.error}"
    return f"{match.label} match\n{match.path.parent}"


def _read_preview_frames(reader: PreviewReader, stop: threading.Event, frames: queue.Queue[bytes]) -> None:
    try:
        for jpeg in reader.frames(stop):
            if stop.is_set():
                return
            while not stop.is_set():
                try:
                    frames.put(jpeg, timeout=0.2)
                    break
                except queue.Full:
                    continue
    except Exception:
        logger.warning("Could not play a preview", exc_info=True)


def open_with_system(path: Path) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except OSError:
        logger.warning("Could not open %s", path, exc_info=True)


def run() -> None:
    import shutil

    app = App()
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing:
        names = " and ".join(missing)
        app.after(
            200,
            lambda: messagebox.showerror(
                "FFmpeg is required",
                f"Install {names}, then open Video Sorter again.\n\n"
                "FFmpeg is used to look at frames from each video.",
                parent=app,
            ),
        )
    app.mainloop()
