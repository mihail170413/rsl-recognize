import cv2, mediapipe as mp, numpy as np, tensorflow as tf, pickle, pandas as pd, tkinter as tk, os, glob
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout, BatchNormalization
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
from collections import deque, Counter

# ===== 4 сильных ID =====
TARGET_IDS = [
    "0a11d9e2-0428-4629-8621-74e8c4ed43ee",   # дятел
    "7452167f-537b-4037-9497-e5fd40941c6b",   # панда
    "9cd28ffb-4c5e-494b-aeba-a4e379bbfe9d",   # жуткий
    "afdbc3a0-6673-4fee-bdcf-e3007f03b923"    # кубок
]

# ===== Находим видео =====
video_dict = {}
for root, dirs, files in os.walk("slovo_videos/slovo"):
    for f in files:
        if f.endswith('.mp4'):
            vid_id = os.path.splitext(f)[0]
            video_dict[vid_id] = os.path.join(root, f)

available = [(vid, video_dict[vid]) for vid in TARGET_IDS if vid in video_dict]
if not available:
    print("Нет доступных видео")
    exit()

# ===== Модель =====
with open("models/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)
MAX_SEQ, FEAT_PER_HAND, MAX_HANDS = 100, 63, 3
TOTAL_FEAT = MAX_HANDS * FEAT_PER_HAND
model = Sequential([
    Bidirectional(LSTM(128, return_sequences=True), input_shape=(MAX_SEQ, TOTAL_FEAT)),
    BatchNormalization(), Dropout(0.3),
    Bidirectional(LSTM(64)),
    BatchNormalization(), Dropout(0.3),
    Dense(128, activation='relu'), BatchNormalization(), Dropout(0.3),
    Dense(1001, activation='softmax')
])
model.load_weights("models/final_model_strong.h5")

annot = pd.read_csv("data/annotations.csv", sep='\t', engine='python', on_bad_lines='skip')
id_to_label = dict(zip(annot['attachment_id'], annot['text']))

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# ===== Полнофункциональный GUI, соответствующий главе 2 =====
class FullApp:
    def __init__(self, master):
        self.master = master
        master.title("RSL Prototype")
        master.geometry("1050x750")
        master.configure(bg='#1e1e1e')

        # ---------- Меню ----------
        menubar = tk.Menu(master, bg='#333', fg='white', activebackground='#555', activeforeground='white')
        file_menu = tk.Menu(menubar, tearoff=0, bg='#333', fg='white')
        menubar.add_cascade(label="Файл", menu=file_menu)
        file_menu.add_command(label="Открыть видео...", command=self.open_video)
        file_menu.add_command(label="Экспорт отчёта", command=lambda: messagebox.showinfo("Экспорт", "Отчёт сохранён (имитация)"))
        file_menu.add_separator()
        file_menu.add_command(label="Выход", command=self.quit)

        dict_menu = tk.Menu(menubar, tearoff=0, bg='#333', fg='white')
        menubar.add_cascade(label="Словарь", menu=dict_menu)
        dict_menu.add_command(label="Управление словарём", command=lambda: messagebox.showinfo("Словарь", "Окно управления (имитация)"))
        dict_menu.add_command(label="Загрузить словарь", command=lambda: messagebox.showinfo("Словарь", "Загружен (имитация)"))

        train_menu = tk.Menu(menubar, tearoff=0, bg='#333', fg='white')
        menubar.add_cascade(label="Обучение", menu=train_menu)
        train_menu.add_command(label="Обучить модель", command=lambda: messagebox.showinfo("Обучение", "Запущено (имитация)"))
        train_menu.add_command(label="Дообучить модель", command=lambda: messagebox.showinfo("Обучение", "Дообучение запущено (имитация)"))

        help_menu = tk.Menu(menubar, tearoff=0, bg='#333', fg='white')
        menubar.add_cascade(label="Справка", menu=help_menu)
        help_menu.add_command(label="О программе", command=lambda: messagebox.showinfo("О программе", "RSL Prototype v1.0\nДипломный проект, МГТУ СТАНКИН, 2026"))
        master.config(menu=menubar)

        # ---------- Панель управления ----------
        ctrl = tk.Frame(master, bg='#2d2d2d', height=45)
        ctrl.pack(fill=tk.X)

        self.btn_start = tk.Button(ctrl, text="▶ Старт", command=self.start_video, bg='#4CAF50', fg='white', font=("Arial",10), relief=tk.FLAT)
        self.btn_start.pack(side=tk.LEFT, padx=5, pady=8)
        self.btn_stop = tk.Button(ctrl, text="⏹ Стоп", command=self.stop_video, bg='#f44336', fg='white', font=("Arial",10), relief=tk.FLAT, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=5, pady=8)

        tk.Label(ctrl, text="Источник:", bg='#2d2d2d', fg='white').pack(side=tk.LEFT, padx=(20,5))
        self.src_var = tk.StringVar(value="Видеофайл")
        src_menu = ttk.Combobox(ctrl, textvariable=self.src_var, values=["Видеофайл", "Камера"], state="readonly", width=12)
        src_menu.pack(side=tk.LEFT, padx=5)

        tk.Label(ctrl, text="Словарь:", bg='#2d2d2d', fg='white').pack(side=tk.LEFT, padx=(20,5))
        self.dict_var = tk.StringVar(value="1001 жестов")
        dict_menu = ttk.Combobox(ctrl, textvariable=self.dict_var, values=["1001 жестов", "15 жестов", "33 буквы"], state="readonly", width=12)
        dict_menu.pack(side=tk.LEFT, padx=5)

        self.btn_settings = tk.Button(ctrl, text="⚙ Настройки", command=lambda: messagebox.showinfo("Настройки", "Порог уверенности: 0.3"), bg='#607D8B', fg='white', font=("Arial",10), relief=tk.FLAT)
        self.btn_settings.pack(side=tk.RIGHT, padx=10, pady=8)

        # ---------- Основная область ----------
        main = tk.Frame(master, bg='#1e1e1e')
        main.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        self.canvas = tk.Canvas(main, width=640, height=480, bg="black", highlightthickness=0)
        self.canvas.pack(side=tk.LEFT)

        right = tk.Frame(main, bg='#1e1e1e')
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(20,0))

        self.lbl_true = tk.Label(right, text="Истинный жест:\n---", font=("Arial",16), fg="white", bg="#1e1e1e", justify=tk.LEFT)
        self.lbl_true.pack(anchor=tk.W, pady=(0,10))
        self.lbl_pred = tk.Label(right, text="Предсказание:\n---", font=("Arial",16,"bold"), fg="#4caf50", bg="#1e1e1e", justify=tk.LEFT)
        self.lbl_pred.pack(anchor=tk.W, pady=(0,20))

        self.progress = ttk.Progressbar(right, length=200, mode='determinate')
        self.progress.pack(anchor=tk.W, pady=(0,30))

        # Строка состояния с цветовой индикацией
        self.status_var = tk.StringVar(value="Готов")
        self.status_label = tk.Label(master, textvariable=self.status_var, font=("Arial",10), fg="gray", bg="#111111", anchor=tk.W, padx=10)
        self.status_label.pack(fill=tk.X, side=tk.BOTTOM)

        # ===== Горячие клавиши =====
        master.bind('<q>', lambda e: self.quit())
        master.bind('<Left>', lambda e: self.prev())
        master.bind('<Right>', lambda e: self.next())
        master.bind('<space>', lambda e: self.toggle_pause())

        # ===== Данные =====
        self.data = available
        self.idx = 0
        self.cap = None
        self.after_id = None
        self.buf = deque(maxlen=MAX_SEQ)
        self.vote = deque(maxlen=20)
        self.shown = "?"
        self.paused = False

        self.start_video()

    def open_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mkv")])
        if path:
            vid_id = os.path.splitext(os.path.basename(path))[0]
            self.data.insert(0, (vid_id, path))
            self.idx = 0
            self.load_video()

    def start_video(self):
        if not self.paused and self.after_id:
            return
        self.paused = False
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.update_status("Идёт распознавание...", "green")
        self.load_video()

    def stop_video(self):
        self.paused = True
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.update_status("Остановлено", "red")
        if self.after_id:
            self.master.after_cancel(self.after_id)
            self.after_id = None

    def toggle_pause(self):
        if self.paused:
            self.start_video()
        else:
            self.stop_video()

    def load_video(self):
        if self.after_id:
            self.master.after_cancel(self.after_id)
        if self.cap:
            self.cap.release()
        self.buf.clear()
        self.vote.clear()
        self.shown = "?"

        vid_id, vpath = self.data[self.idx]
        self.cap = cv2.VideoCapture(vpath)
        if not self.cap.isOpened():
            self.update_status("Ошибка открытия видео", "red")
            return
        true = id_to_label.get(vid_id, "???")
        self.lbl_true.config(text=f"Истинный жест:\n{true}")
        self.lbl_pred.config(text="Предсказание:\n...")
        self.progress['value'] = 0
        if not self.paused:
            self.update_status("Идёт распознавание...", "green")
            self.update_frame()

    def update_frame(self):
        if self.cap is None or self.paused:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.after_id = self.master.after(10, self.update_frame)
            return
        frame = cv2.resize(frame, (640,480))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        fv = np.zeros(TOTAL_FEAT, dtype=np.float32)
        if res.multi_hand_landmarks:
            for h in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, h, mp_hands.HAND_CONNECTIONS)
            for i, h in enumerate(res.multi_hand_landmarks[:2]):
                c = [c for lm in h.landmark for c in (lm.x, lm.y, lm.z)]
                fv[i*FEAT_PER_HAND : i*FEAT_PER_HAND + len(c)] = c
        self.buf.append(fv)
        if len(self.buf) == MAX_SEQ:
            seq = np.array(self.buf).reshape(1, MAX_SEQ, TOTAL_FEAT)
            pred = model.predict(seq, verbose=0)
            idx = np.argmax(pred)
            conf = pred[0][idx]
            label = le.inverse_transform([idx])[0] if conf > 0.3 else "?"
            self.vote.append(label)
            if len(self.vote) >= 5:
                cnt = Counter(self.vote)
                best, count = cnt.most_common(1)[0]
                self.shown = best if best != "?" and count >= 5 else "?"
            self.lbl_pred.config(text=f"Предсказание:\n{self.shown}")
            self.progress['value'] = int(conf * 100) if self.shown != "?" else 0
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.canvas.delete("all")
        self.canvas.imgtk = imgtk
        self.canvas.create_image(0,0,anchor=tk.NW,image=imgtk)
        self.after_id = self.master.after(33, self.update_frame)

    def prev(self):
        self.idx = (self.idx - 1) % len(self.data)
        self.load_video()

    def next(self):
        self.idx = (self.idx + 1) % len(self.data)
        self.load_video()

    def update_status(self, text, color):
        self.status_var.set(text)
        self.status_label.config(fg=color)

    def quit(self):
        if self.after_id:
            self.master.after_cancel(self.after_id)
        if self.cap:
            self.cap.release()
        self.master.destroy()

root = tk.Tk()
app = FullApp(root)
root.mainloop()
