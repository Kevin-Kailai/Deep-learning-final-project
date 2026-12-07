import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

from .data import RESULTS
from .retrieval import DEFAULT_THRESHOLDS, METHODS, Engine, available_methods, choose_answer


# 本地运行配置
def settings(methods, preferred):
    path = RESULTS / "comparison.json"
    experiment = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    thresholds = {**DEFAULT_THRESHOLDS}
    thresholds.update({key: value["threshold"] for key, value in experiment.get("methods", {}).items()})
    selected = preferred or experiment.get("selected_by_validation", methods[-1])
    if selected not in methods:
        selected = methods[-1]
    return selected, thresholds, experiment.get("top_k", 5)


def launch(engine, methods, selected, thresholds, top_k):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("购物客服")
    root.geometry("1120x680")
    root.minsize(820, 520)
    app = Application(root, tk, ttk, engine, methods, selected, thresholds, top_k)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()


# 桌面界面
class Application:
    def __init__(self, root, tk, ttk, engine, methods, selected, thresholds, top_k):
        self.root = root
        self.engine = engine
        self.thresholds = thresholds
        self.top_k = top_k
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.methods = {METHODS[method]: method for method in methods}
        self.method = tk.StringVar(value=METHODS[selected])
        self.status = tk.StringVar(value="就绪")
        self.question = tk.StringVar()

        background, panel, ink, subdued, accent = "#eef2f1", "#ffffff", "#142a28", "#506762", "#1b6658"
        root.configure(background=background)
        root.option_add("*Font", ("Microsoft YaHei UI", 10))
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Workspace.TFrame", background=background)
        style.configure("Panel.TFrame", background=panel)
        style.configure("Heading.TLabel", background=background, foreground=ink, font=("Microsoft YaHei UI", 22, "bold"))
        style.configure("Panel.TLabel", background=panel, foreground=ink, font=("Microsoft YaHei UI", 11, "bold"))
        style.configure("Status.TLabel", background=background, foreground=subdued)
        style.configure("Send.TButton", background=accent, foreground=panel, padding=(12, 8))
        style.map("Send.TButton", background=[("active", "#18554b"), ("disabled", "#748b85")])
        style.configure("Treeview", rowheight=35, fieldbackground=panel, foreground=ink, background=panel)
        style.configure("TEntry", padding=(7, 7), fieldbackground=panel)

        frame = ttk.Frame(root, padding=20, style="Workspace.TFrame")
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=3)
        frame.columnconfigure(1, weight=2)
        frame.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(frame, style="Workspace.TFrame")
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 16))
        ttk.Label(toolbar, text="购物客服", style="Heading.TLabel").pack(side="left")
        self.method_picker = ttk.Combobox(
            toolbar, textvariable=self.method, values=list(self.methods), state="readonly", width=25,
        )
        self.method_picker.pack(side="right", pady=8)
        ttk.Label(toolbar, text="检索方案", style="Status.TLabel").pack(side="right", padx=8)

        conversation = ttk.Frame(frame, padding=14, style="Panel.TFrame")
        conversation.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        conversation.rowconfigure(0, weight=1)
        conversation.columnconfigure(0, weight=1)
        self.transcript = tk.Text(
            conversation, wrap="word", borderwidth=0, background=panel, foreground=ink,
            font=("Microsoft YaHei UI", 11), padx=10, pady=8, spacing2=4,
            state="disabled", highlightthickness=0, width=44,
        )
        self.transcript.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(conversation, command=self.transcript.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.transcript.configure(yscrollcommand=scrollbar.set)
        self.transcript.tag_configure("user", foreground=accent, spacing1=13, font=("Microsoft YaHei UI", 10, "bold"))
        self.transcript.tag_configure("assistant", foreground=ink, spacing1=10, font=("Microsoft YaHei UI", 10, "bold"))
        self.transcript.tag_configure("text", lmargin1=2, lmargin2=2, spacing3=11)

        shortcuts = ttk.Frame(conversation, style="Panel.TFrame")
        shortcuts.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 7))
        for label, example in (
            ("查物流", "在哪里看快递单号？"),
            ("查退款", "审核通过后几天退款到账？"),
            ("库外问题", "明天北京的天气怎么样？"),
        ):
            ttk.Button(shortcuts, text=label, command=lambda prompt=example: self.set_question(prompt)).pack(side="left", padx=(0, 7))

        form = ttk.Frame(conversation, style="Panel.TFrame")
        form.grid(row=2, column=0, columnspan=2, sticky="ew")
        form.columnconfigure(0, weight=1)
        self.entry = ttk.Entry(form, textvariable=self.question)
        self.entry.grid(row=0, column=0, sticky="ew")
        self.entry.bind("<Return>", self.submit)
        self.send = ttk.Button(form, text="发送", style="Send.TButton", command=self.submit)
        self.send.grid(row=0, column=1, padx=(8, 0))

        candidates = ttk.Frame(frame, padding=14, style="Panel.TFrame")
        candidates.grid(row=1, column=1, sticky="nsew")
        ttk.Label(candidates, text="候选标准问题", style="Panel.TLabel").pack(anchor="w", pady=(0, 10))
        self.candidates = ttk.Treeview(candidates, columns=("question", "score"), show="headings", selectmode="none")
        self.candidates.heading("question", text="标准问题")
        self.candidates.heading("score", text="匹配分")
        self.candidates.column("question", width=280, minwidth=175)
        self.candidates.column("score", width=70, minwidth=65, stretch=False, anchor="e")
        self.candidates.pack(fill="both", expand=True)
        ttk.Label(frame, textvariable=self.status, style="Status.TLabel").grid(row=2, column=0, columnspan=2, sticky="w", pady=(10, 0))

        self.append("客服", "你好。可以问我订单、物流、退换货、优惠券和发票相关问题。", "assistant")
        self.entry.focus_set()
        if selected != "bm25":
            self.begin_request(engine.faqs[0].question, selected, warming_up=True)

    def set_question(self, prompt):
        self.question.set(prompt)
        self.entry.focus_set()

    def append(self, speaker, text, tag):
        self.transcript.configure(state="normal")
        self.transcript.insert("end", f"{speaker}\n", tag)
        self.transcript.insert("end", f"{text}\n", "text")
        self.transcript.configure(state="disabled")
        self.transcript.see("end")

    def submit(self, event=None):
        question = self.question.get().strip()
        if self.future is not None or not question:
            return
        method = self.methods[self.method.get()]
        self.append("你", question, "user")
        self.question.set("")
        self.begin_request(question, method)

    def begin_request(self, question, method, warming_up=False):
        self.status.set("正在加载检索模型…" if warming_up else "正在检索…")
        self.send.state(["disabled"])
        self.method_picker.state(["disabled"])
        started = time.perf_counter()
        self.future = self.executor.submit(self.engine.rank, question, method, self.top_k)
        self.root.after(25, self.poll, method, started, warming_up)

    def poll(self, method, started, warming_up):
        if not self.future.done():
            self.root.after(25, self.poll, method, started, warming_up)
            return
        try:
            matches = self.future.result()
            if warming_up:
                self.status.set(f"{METHODS[method]}  ·  就绪")
                return
            self.candidates.delete(*self.candidates.get_children())
            answer = choose_answer(matches, self.thresholds[method])
            self.append(
                "客服", answer.answer if answer else "暂未找到对应的标准答案。你可以补充问题，或通过订单详情联系人工客服。",
                "assistant",
            )
            for match in matches:
                self.candidates.insert("", "end", values=(match.faq.question, f"{match.score:.3f}"))
            elapsed = (time.perf_counter() - started) * 1000
            self.status.set(f"{METHODS[method]}  ·  {elapsed:.0f} ms  ·  阈值 {self.thresholds[method]:.3f}")
        except Exception as error:
            self.status.set(f"{'加载' if warming_up else '检索'}失败  ·  {error}")
        finally:
            self.future = None
            self.send.state(["!disabled"])
            self.method_picker.state(["!disabled"])
            self.entry.focus_set()

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


# 命令行入口
def main():
    methods = available_methods()
    parser = argparse.ArgumentParser(description="启动本地购物 FAQ 系统")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--method", choices=methods)
    parser.add_argument("--ask", help="在命令行提交一条问句")
    args = parser.parse_args()
    engine = Engine(device=args.device)
    method, thresholds, top_k = settings(methods, args.method)
    if args.ask is None:
        launch(engine, methods, method, thresholds, top_k)
        return
    matches = engine.rank(args.ask, method, top_k)
    answer = choose_answer(matches, thresholds[method])
    print(json.dumps({
        "method": method, "answer": answer.answer if answer else None, "faq_id": answer.id if answer else None,
        "candidates": [{"id": match.faq.id, "question": match.faq.question, "score": match.score} for match in matches],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
