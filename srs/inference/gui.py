"""A chat window for the Thinker: type questions, open a PDF, switch back to Wikipedia.

Run from the project root:
    python -m srs.inference.gui

tkinter comes with Python (nothing to install). The model works in a background thread, so
the window stays responsive while it loads or generates; results come back through a queue,
because tkinter widgets may only be touched from the main thread.
"""
import queue
import threading
import tkinter as tk
from tkinter import filedialog, scrolledtext

from srs.inference.inference import WIKI

POLL_MS = 100              # how often the window checks for results from the worker

# chat colours: light text on a dark background, fixed so they don't depend on the macOS theme
CHAT_BG = "#1e1e1e"
COLORS = {
    "you":     "#6cb6ff",  # "You:" and your question
    "bot":     "#f2f2f2",  # the answer
    "botname": "#7ee787",  # "Thinker:"
    "source":  "#9a9a9a",  # sources under an answer
    "info":    "#8a8a8a",  # status messages
    "error":   "#ff6b6b",
}
PREVIEW_CHARS = 90         # characters of each source shown under an answer


class ThinkerWindow:
    def __init__(self, root):
        self.root = root
        self.thinker = None                  # created in the background, loading takes a while
        self.results = queue.Queue()         # (callback, value) pairs from the worker thread
        self.busy = False

        root.title("Thinker")
        root.geometry("980x680")
        root.minsize(520, 400)
        self._build_widgets()
        self._set_busy(True)

        self._run(self._create_thinker, self._on_ready, "Loading the model...")
        root.after(POLL_MS, self._poll)

    # ------------------------------------------------------------ layout

    def _build_widgets(self):
        top = tk.Frame(self.root, padx=8, pady=6)
        top.pack(fill=tk.X)
        self.pdf_button = tk.Button(top, text="Open PDF…", command=self.open_pdf)
        self.pdf_button.pack(side=tk.LEFT)
        self.wiki_button = tk.Button(top, text="Wikipedia", command=self.use_wiki)
        self.wiki_button.pack(side=tk.LEFT, padx=(6, 0))
        self.clear_button = tk.Button(top, text="Clear chat", command=self.clear)
        self.clear_button.pack(side=tk.LEFT, padx=(6, 0))
        self.rag_var = tk.BooleanVar(value=True)
        self.rag_check = tk.Checkbutton(top, text="Use knowledge base", variable=self.rag_var,
                                        command=self.toggle_rag)
        self.rag_check.pack(side=tk.LEFT, padx=(12, 0))
        self.exit_button = tk.Button(top, text="Exit", command=self.exit)
        self.exit_button.pack(side=tk.RIGHT)
        self.kb_label = tk.Label(top, text="", fg="#555")
        self.kb_label.pack(side=tk.RIGHT, padx=(0, 10))

        self.chat = scrolledtext.ScrolledText(self.root, wrap=tk.WORD, state=tk.DISABLED,
                                              padx=10, pady=8, font=("Helvetica", 14),
                                              bg=CHAT_BG, fg=COLORS["bot"],
                                              insertbackground=COLORS["bot"])
        self.chat.pack(fill=tk.BOTH, expand=True, padx=8)
        self.chat.tag_configure("you", foreground=COLORS["you"], font=("Helvetica", 14, "bold"))
        self.chat.tag_configure("question", foreground=COLORS["you"])
        self.chat.tag_configure("bot", foreground=COLORS["bot"])
        self.chat.tag_configure("botname", foreground=COLORS["botname"], font=("Helvetica", 14, "bold"))
        self.chat.tag_configure("source", foreground=COLORS["source"], font=("Helvetica", 11))
        self.chat.tag_configure("info", foreground=COLORS["info"], font=("Helvetica", 12, "italic"))
        self.chat.tag_configure("error", foreground=COLORS["error"])

        bottom = tk.Frame(self.root, padx=8, pady=8)
        bottom.pack(fill=tk.X)
        self.entry = tk.Entry(bottom, font=("Helvetica", 14))
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.entry.bind("<Return>", lambda _event: self.send())
        self.send_button = tk.Button(bottom, text="Send", command=self.send)
        self.send_button.pack(side=tk.LEFT, padx=(6, 0))

    def _write(self, text, tag):
        self.chat.configure(state=tk.NORMAL)
        self.chat.insert(tk.END, text, tag)
        self.chat.configure(state=tk.DISABLED)
        self.chat.see(tk.END)

    def _info(self, text):
        self._write(text + "\n", "info")

    def _set_busy(self, busy):
        self.busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        for widget in (self.pdf_button, self.wiki_button, self.clear_button,
                       self.rag_check, self.send_button, self.entry):
            widget.configure(state=state)
        if not busy:
            self.entry.focus_set()

    def _update_kb_label(self):
        if self.thinker is None:
            return
        rag = "on" if self.thinker.rag_on else "off"
        self.kb_label.configure(text=f"{self.thinker.kb_name}  ·  RAG {rag}")
        self.rag_var.set(self.thinker.rag_on)

    # ------------------------------------------------------------ background work

    def _run(self, work, on_done, message=None):
        """Run work() in a thread; on_done(result) runs in the main thread afterwards.
        An exception from work() is shown in the chat instead."""
        if message:
            self._info(message)
        self._set_busy(True)

        def target():
            try:
                self.results.put((on_done, work()))
            except Exception as e:                       # shown in the window, not lost
                self.results.put((self._on_error, e))

        threading.Thread(target=target, daemon=True).start()

    def _poll(self):
        try:
            while True:
                callback, value = self.results.get_nowait()
                callback(value)
                self._update_kb_label()
                if callback is not self._log_from_thread:
                    self._set_busy(False)
        except queue.Empty:
            pass
        self.root.after(POLL_MS, self._poll)

    def _log_from_thread(self, text):
        self._info(text)

    def _thread_log(self, text):
        """Thinker's progress messages arrive from the worker thread -> go through the queue."""
        self.results.put((self._log_from_thread, text))

    def _create_thinker(self):
        from srs.inference.thinker import Thinker
        return Thinker(log=self._thread_log)

    def _on_ready(self, thinker):
        self.thinker = thinker
        self._info("Ready. Ask a question, or open a PDF to answer from it.\n")

    def _on_error(self, error):
        self._write(f"Error: {error}\n\n", "error")

    # ------------------------------------------------------------ actions

    def send(self):
        question = self.entry.get().strip()
        if not question or self.busy or self.thinker is None:
            return
        self.entry.delete(0, tk.END)
        self._write("You: ", "you")
        self._write(question + "\n", "question")
        self._run(lambda: self.thinker.ask(question), self._show_reply, "Thinking...")

    def _show_reply(self, reply):
        self._write("Bot: ", "botname")
        self._write(reply.answer + "\n", "bot")
        for i, source in enumerate(reply.sources, start=1):
            preview = source.text[:PREVIEW_CHARS].replace("\n", " ")
            self._write(f"   [{i}] {source.chunk_id} ({source.score:.3f})  {preview}…\n", "source")
        self._write("\n", "bot")

    def open_pdf(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(title="Open a PDF",
                                          filetypes=[("PDF files", "*.pdf"), ("All files", "*")])
        if not path:                                     # dialog cancelled
            return
        self._run(lambda: self.thinker.load_pdf(path), self._on_pdf_loaded, "Reading the PDF...")

    def _on_pdf_loaded(self, name):
        self._info(f"Now answering from {name}. The chat history was cleared.\n")

    def use_wiki(self):
        if self.busy or self.thinker.kb == WIKI:
            return
        self._run(self.thinker.use_wiki,
                  lambda _: self._info("Now answering from Wikipedia. The chat history was cleared.\n"))

    def toggle_rag(self):
        on = self.rag_var.get()
        self._run(lambda: self.thinker.set_rag(on),
                  lambda _: self._info(f"Knowledge base {'on' if on else 'off'}.\n"))

    def exit(self):
        """Close the window. Works even while the model is busy: the worker thread is a
        daemon thread, so it stops together with the program."""
        self.root.destroy()

    def clear(self):
        self.thinker.clear()
        self.chat.configure(state=tk.NORMAL)
        self.chat.delete("1.0", tk.END)
        self.chat.configure(state=tk.DISABLED)
        self._info("Chat cleared.\n")


def main():
    root = tk.Tk()
    window = ThinkerWindow(root)
    root.protocol("WM_DELETE_WINDOW", window.exit)      # the red close button does the same
    root.mainloop()


if __name__ == "__main__":
    main()
