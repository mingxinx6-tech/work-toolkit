import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import openpyxl
from googletrans import Translator
import re
import time
import tkinter as tk
from tkinter import filedialog, ttk

# ===================== 语言映射 =====================

LANG_MAP = {
    "en": "英文",
    "ko": "韩文",
    "ja": "日文",
    "id": "印尼语"
}

# ===================== 语言选择窗口 =====================

def choose_language():
    lang_window = tk.Tk()
    lang_window.title("选择语言")
    lang_window.geometry("300x250")
    lang_window.resizable(False, False)

    selected_lang = tk.StringVar()

    def set_lang(code):
        selected_lang.set(code)
        lang_window.destroy()

    tk.Label(lang_window, text="请选择目标语言：", font=("Arial", 12)).pack(pady=10)

    for code, name in LANG_MAP.items():
        tk.Button(lang_window, text=name, width=10, command=lambda c=code: set_lang(c)).pack(pady=3)

    lang_window.mainloop()
    return selected_lang.get()

# ===================== 判断是否需要翻译 =====================

def contains_chinese(text):
    return re.search(r'[\u4e00-\u9fff]', text)

def is_translatable(text):
    return contains_chinese(text) and not re.fullmatch(r'[\d\s\W]+', text)

# ===================== 主程序 =====================

def main():
    # 语言选择
    target_lang = choose_language()
    if not target_lang:
        print("❗ 未选择语言，程序结束")
        return
    lang_name = LANG_MAP.get(target_lang, target_lang)

    # 文件选择
    root = tk.Tk()
    root.withdraw()
    input_path = filedialog.askopenfilename(
        title="请选择要翻译的 Excel 文件",
        filetypes=[("Excel 文件", "*.xlsx")]
    )
    if not input_path:
        print("❗ 未选择文件，程序结束")
        return

    output_path = input_path.replace(".xlsx", f"_翻译_{lang_name}.xlsx")

    # 打开工作簿
    wb = openpyxl.load_workbook(input_path)
    translator = Translator()
    cache = {}

    # 统计总翻译项
    total = 0
    for sheet in wb.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                value = str(cell.value).strip() if cell.value else ''
                if is_translatable(value):
                    total += 1

    # 初始化进度窗口
    progress_win = tk.Tk()
    progress_win.title("翻译进行中")
    progress_win.geometry("420x270")
    progress_win.resizable(False, False)

    progress_label = tk.Label(progress_win, text="正在初始化...", font=("Arial", 11))
    progress_label.pack(pady=10)

    progress_bar = ttk.Progressbar(progress_win, length=350, mode="determinate")
    progress_bar.pack(pady=5)
    progress_bar["maximum"] = total

    fail_label = tk.Label(progress_win, text="翻译失败内容（含位置）：", font=("Arial", 10))
    fail_label.pack()
    fail_box = tk.Text(progress_win, height=10, width=48, font=("Consolas", 9))
    fail_box.pack(pady=(0, 5))
    fail_box.config(state="disabled")

    footer = tk.Label(progress_win, text="打赏支付宝：15512948054", font=("微软雅黑", 10), fg="gray")
    footer.pack(side="bottom", pady=3)

    progress_win.update()

    # 开始翻译
    done = 0
    for sheet in wb.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                value = str(cell.value).strip() if cell.value else ''
                if is_translatable(value):
                    try:
                        if value in cache:
                            translated = cache[value]
                        else:
                            translated = translator.translate(value, src='zh-cn', dest=target_lang).text
                            cache[value] = translated
                            time.sleep(0.3)
                        cell.value = f"{value}（{translated}）"
                        done += 1
                        progress_label.config(text=f"正在翻译第 {done} / {total} 条")
                        progress_bar["value"] = done
                        progress_win.update()
                    except Exception as e:
                        print(f"❌ 翻译失败：{value} -> {e}")
                        fail_box.config(state="normal")
                        fail_box.insert(tk.END, f"[{sheet.title}!{cell.coordinate}] {value}\n")
                        fail_box.config(state="disabled")
                        fail_box.see(tk.END)

    # 保存结果
    wb.save(output_path)
    progress_label.config(text=f"✅ 翻译完成，文件已保存！")
    progress_win.update()
    time.sleep(2)
    progress_win.destroy()
    print(f"✅ 翻译完成，输出文件：{output_path}")

if __name__ == "__main__":
    main()
