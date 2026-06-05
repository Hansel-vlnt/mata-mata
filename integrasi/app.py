import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from torchvision.models import EfficientNet_B0_Weights
from PIL import Image, ImageTk
import os
import sys
import math
import torch.nn.functional as F


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "efficientnet_fold4_best.pth")
NAMES_PATH = os.path.join(BASE_DIR, "class_names.txt")


RIGHT_EYE_LANDMARKS = [
    33,
    7,
    163,
    144,
    145,
    153,
    154,
    155,
    133,
    173,
    157,
    158,
    159,
    160,
    161,
    246,
]


#  MODEL


class ArcFace(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.50):
        super(ArcFace, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))

    def forward(self, input, label=None):
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        if label is None:
            return cosine * self.s
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        phi = cosine * math.cos(self.m) - sine * math.sin(self.m)
        phi = torch.where(cosine > math.cos(math.pi - self.m), phi, cosine - self.m * math.pi)
        one_hot = torch.zeros(cosine.size(), device=input.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s
        return output

class IrisMetricModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512)
        )
        self.arcface = ArcFace(512, num_classes)

    def forward(self, x, labels=None):
        embeddings = self.backbone(x)
        return self.arcface(embeddings, labels)
        
    def get_embedding(self, x):
        return F.normalize(self.backbone(x))

def build_model(num_classes: int) -> nn.Module:
    """Bangun arsitektur IrisMetricModel untuk Cosine Similarity."""
    return IrisMetricModel(num_classes)


def load_class_names() -> list:
    """Baca class_names.txt dan kembalikan list nama kelas."""
    if not os.path.exists(NAMES_PATH):
        return []
    with open(NAMES_PATH, "r") as f:
        return [ln.strip() for ln in f if ln.strip()]


#  PREPROCESSING (sama persis dengan pre_process.py)


def crop_and_resize_iris(image_bgr: np.ndarray, target_size=(224, 224)) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    scale = 500.0 / width
    small = cv2.resize(image_bgr, (int(width * scale), int(height * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.medianBlur(gray, 5)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        1,
        20,
        param1=50,
        param2=30,
        minRadius=5,
        maxRadius=int(100 * scale),
    )
    best_c, min_dist = None, float("inf")

    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0]:
            cx, cy = int(i[0]), int(i[1])
            dist = (cx - (width * scale) / 2) ** 2 + (cy - (height * scale) / 2) ** 2
            if dist < 150**2:
                y1_ = max(0, cy - 2)
                y2_ = min(int(height * scale), cy + 3)
                x1_ = max(0, cx - 2)
                x2_ = min(int(width * scale), cx + 3)
                brightness = np.mean(gray[y1_:y2_, x1_:x2_])
                if brightness < 120 and dist < min_dist:
                    min_dist = dist
                    best_c = i

    if best_c is not None:
        cx, cy, r = int(best_c[0]), int(best_c[1]), int(best_c[2])
        center_x = int(cx / scale)
        center_y = int(cy / scale)
        iris_r = int((r / scale) * 3.5)
    else:
        center_x, center_y = width // 2, height // 2
        iris_r = min(height, width) // 6

    max_r = min(min(center_x, width - center_x), min(center_y, height - center_y))
    if iris_r > max_r or iris_r < 50:
        iris_r = max_r

    side = iris_r * 2
    x1 = max(0, center_x - iris_r)
    y1 = max(0, center_y - iris_r)
    x2 = x1 + side
    y2 = y1 + side

    if x2 > width:
        x2 = width
        x1 = x2 - side
    if y2 > height:
        y2 = height
        y1 = y2 - side
    if x1 < 0 or y1 < 0 or side <= 0:
        side = min(width, height)
        x1 = (width - side) // 2
        y1 = (height - side) // 2
        x2 = x1 + side
        y2 = y1 + side

    cropped = image_bgr[y1:y2, x1:x2]
    return cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)


VAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


#  APLIKASI UTAMA


class IrisApp:
    # ---- Warna & Font ----
    BG_DARK = "#0d1117"
    BG_PANEL = "#161b22"
    BG_CARD = "#21262d"
    ACCENT = "#58a6ff"
    SUCCESS = "#3fb950"
    DANGER = "#f85149"
    TEXT = "#c9d1d9"
    TEXT_DIM = "#8b949e"
    FONT_H1 = ("Helvetica", 16, "bold")
    FONT_H2 = ("Helvetica", 11, "bold")
    FONT_MD = ("Helvetica", 10)
    FONT_LG = ("Helvetica", 30, "bold")
    FONT_MONO = ("Courier", 9)

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Iris Biometric Recognition")
        self.root.configure(bg=self.BG_DARK)

        # State
        self.camera_running = False
        self.cap: cv2.VideoCapture | None = None
        self.model: nn.Module | None = None
        self.anchors: dict | None = None
        self.class_names: list = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # MediaPipe Face Mesh
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        base_options = mp_python.BaseOptions(model_asset_path=os.path.join(BASE_DIR, "models", "face_landmarker.task"))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1)
        self.face_mesh = vision.FaceLandmarker.create_from_options(options)

        self._build_ui()
        self._load_model_async()

    #  UI BUILDER

    def _build_ui(self):
        # ---- Header ----
        hdr = tk.Frame(self.root, bg=self.BG_PANEL, pady=12)
        hdr.pack(fill="x")
        tk.Label(
            hdr,
            text="👁  IRIS BIOMETRIC RECOGNITION",
            font=self.FONT_H1,
            fg=self.ACCENT,
            bg=self.BG_PANEL,
        ).pack()
        tk.Label(
            hdr,
            text="EfficientNet-B0  ·  MediaPipe Face Mesh  ·  Pupil Detection",
            font=self.FONT_MD,
            fg=self.TEXT_DIM,
            bg=self.BG_PANEL,
        ).pack()

        # Separator
        tk.Frame(self.root, bg=self.ACCENT, height=2).pack(fill="x")

        # ---- Content Row ----
        content = tk.Frame(self.root, bg=self.BG_DARK)
        content.pack(fill="both", expand=True, padx=12, pady=12)

        # LEFT: Camera feed
        left = tk.Frame(content, bg=self.BG_PANEL, bd=0, relief="flat")
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        tk.Label(
            left,
            text="📷  LIVE KAMERA / GAMBAR",
            font=self.FONT_H2,
            fg=self.TEXT_DIM,
            bg=self.BG_PANEL,
        ).pack(pady=6)

        self.lbl_camera = tk.Label(
            left,
            bg=self.BG_CARD,
            text="Tekan  'Mulai Kamera'  atau  'Upload Gambar'",
            fg=self.TEXT_DIM,
            width=62,
            height=22,
        )
        self.lbl_camera.pack(padx=8, pady=8, fill="both", expand=True)

        # RIGHT: Info panel
        right = tk.Frame(content, bg=self.BG_DARK, width=300)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        # — Zoomed eye card —
        eye_card = tk.Frame(right, bg=self.BG_PANEL, pady=6)
        eye_card.pack(fill="x", pady=(0, 8))
        tk.Label(
            eye_card,
            text="👁  MATA KANAN (ZOOM)",
            font=self.FONT_H2,
            fg=self.TEXT_DIM,
            bg=self.BG_PANEL,
        ).pack(pady=4)
        self.lbl_eye = tk.Label(eye_card, bg=self.BG_CARD, width=36, height=10)
        self.lbl_eye.pack(padx=8, pady=6)
        self.lbl_pupil = tk.Label(
            eye_card,
            text="⚪  Pupil: Menunggu…",
            font=self.FONT_MD,
            fg=self.TEXT_DIM,
            bg=self.BG_PANEL,
        )
        self.lbl_pupil.pack(pady=4)

        # — Result card —
        res_card = tk.Frame(right, bg=self.BG_PANEL, pady=6)
        res_card.pack(fill="x", pady=(0, 8))
        tk.Label(
            res_card,
            text="📊  HASIL IDENTIFIKASI",
            font=self.FONT_H2,
            fg=self.TEXT_DIM,
            bg=self.BG_PANEL,
        ).pack(pady=4)
        self.lbl_name = tk.Label(
            res_card, text="---", font=self.FONT_LG, fg=self.ACCENT, bg=self.BG_PANEL
        )
        self.lbl_name.pack()
        self.lbl_conf = tk.Label(
            res_card,
            text="Confidence: --%",
            font=self.FONT_H2,
            fg=self.SUCCESS,
            bg=self.BG_PANEL,
        )
        self.lbl_conf.pack(pady=4)

        # Progress bar style
        style = ttk.Style()
        style.theme_use("default")
        style.configure(
            "Iris.Horizontal.TProgressbar",
            troughcolor=self.BG_CARD,
            background=self.ACCENT,
            thickness=12,
        )
        self.conf_bar = ttk.Progressbar(
            res_card,
            length=270,
            mode="determinate",
            style="Iris.Horizontal.TProgressbar",
        )
        self.conf_bar.pack(pady=6, padx=10)

        # — Probability breakdown —
        prob_card = tk.Frame(right, bg=self.BG_PANEL, pady=6)
        prob_card.pack(fill="x")
        tk.Label(
            prob_card,
            text="📈  SEMUA PROBABILITAS",
            font=self.FONT_H2,
            fg=self.TEXT_DIM,
            bg=self.BG_PANEL,
        ).pack(pady=4)
        self.txt_prob = tk.Text(
            prob_card,
            height=7,
            width=32,
            bg=self.BG_CARD,
            fg=self.TEXT,
            font=self.FONT_MONO,
            relief="flat",
            state="disabled",
            cursor="arrow",
        )
        self.txt_prob.pack(padx=8, pady=6)

        # ---- Button Row ----
        btn_row = tk.Frame(self.root, bg=self.BG_PANEL, pady=10)
        btn_row.pack(fill="x")

        btn_cfg = dict(
            font=("Helvetica", 11, "bold"),
            relief="flat",
            pady=8,
            padx=22,
            cursor="hand2",
            bd=0,
        )

        self.btn_start = tk.Button(
            btn_row,
            text="📷  Mulai Kamera",
            bg=self.ACCENT,
            fg=self.BG_DARK,
            command=self.start_camera,
            **btn_cfg,
        )
        self.btn_start.pack(side="left", padx=10)

        self.btn_stop = tk.Button(
            btn_row,
            text="⏹  Stop",
            bg=self.BG_CARD,
            fg=self.TEXT,
            command=self.stop_camera,
            state="disabled",
            **btn_cfg,
        )
        self.btn_stop.pack(side="left", padx=4)

        tk.Button(
            btn_row,
            text="📁  Upload Gambar",
            bg=self.BG_CARD,
            fg=self.TEXT,
            command=self.upload_image,
            **btn_cfg,
        ).pack(side="left", padx=10)

        # ---- Status Bar ----
        self.var_status = tk.StringVar(value="⏳  Memuat model…")
        tk.Label(
            self.root,
            textvariable=self.var_status,
            bg=self.BG_DARK,
            fg=self.TEXT_DIM,
            anchor="w",
            font=("Helvetica", 9),
            padx=12,
            pady=4,
        ).pack(fill="x", side="bottom")

    #  MODEL LOADING (background thread agar UI tidak freeze)

    def _load_model_async(self):
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        self.class_names = load_class_names()
        if not self.class_names:
            self.root.after(
                0,
                lambda: messagebox.showwarning(
                    "Peringatan",
                    f"File class_names.txt tidak ditemukan di:\n{NAMES_PATH}",
                ),
            )
            return

        if not os.path.exists(MODEL_PATH):
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "Error", f"Model tidak ditemukan:\n{MODEL_PATH}"
                ),
            )
            return

        try:
            mdl = build_model(len(self.class_names))
            mdl.load_state_dict(
                torch.load(MODEL_PATH, map_location=self.device, weights_only=True)
            )
            mdl.to(self.device)
            mdl.eval()
            self.model = mdl
            
            # Load Reference Embeddings (Anchors)
            anchors_path = os.path.join(BASE_DIR, "models", "anchors.pt")
            if os.path.exists(anchors_path):
                self.anchors = torch.load(anchors_path, map_location=self.device)
            else:
                self.anchors = None
                
            msg = (
                f"✅  Model siap  |  {len(self.class_names)} kelas: "
                f"{', '.join(self.class_names)}  |  Device: {self.device}"
            )
            self.root.after(0, lambda: self.var_status.set(msg))
        except Exception as exc:
            err_msg = str(exc)
            self.root.after(
                0, lambda m=err_msg: messagebox.showerror("Error Memuat Model", m)
            )

    #  HELPERS: Ekstraksi mata & pupil

    @staticmethod
    def _extract_right_eye(frame_bgr: np.ndarray, landmarks, w: int, h: int):
        """Crop area mata kanan dari frame berdasarkan landmark MediaPipe."""
        pts = [
            (int(landmarks[i].x * w), int(landmarks[i].y * h))
            for i in RIGHT_EYE_LANDMARKS
        ]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        pad = 25
        x1 = max(0, min(xs) - pad)
        x2 = min(w, max(xs) + pad)
        y1 = max(0, min(ys) - pad)
        y2 = min(h, max(ys) + pad)
        return frame_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)

    @staticmethod
    def _check_pupil(eye_bgr: np.ndarray) -> bool:
        """Kembalikan True jika pupil terdeteksi di dalam gambar mata."""
        if eye_bgr is None or eye_bgr.size == 0:
            return False
        gray = cv2.cvtColor(eye_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            1,
            20,
            param1=50,
            param2=20,
            minRadius=3,
            maxRadius=60,
        )
        return circles is not None

    #  PREDIKSI

    def _predict(self, eye_bgr: np.ndarray):
        """Kembalikan (nama, confidence, array_probs)."""
        processed = crop_and_resize_iris(eye_bgr)
        rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        tensor = VAL_TRANSFORM(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            # Jika ada anchors, gunakan Cosine Similarity dengan embeddings
            if self.anchors is not None:
                query_emb = self.model.get_embedding(tensor) # (1, 512)
                best_score = -1.0
                best_name = "Unknown"
                
                for name, anchor_emb in self.anchors.items():
                    # Hitung kemiripan cosine
                    score = F.cosine_similarity(query_emb, anchor_emb.unsqueeze(0)).item()
                    if score > best_score:
                        best_score = score
                        best_name = name
                
                # Threshold
                THRESHOLD = 0.60
                if best_score < THRESHOLD:
                    best_name = "Unknown"
                    
                # Pseudo-probs for UI (just to show the max score)
                probs = np.zeros(len(self.class_names))
                if best_name in self.class_names:
                    probs[self.class_names.index(best_name)] = best_score
                    
                return best_name, best_score, probs
            else:
                # Fallback: gunakan klasifikasi biasa (jika anchors belum dibuat)
                logits = self.model(tensor)
                probs = torch.nn.functional.softmax(logits, dim=1)[0]
                conf, idx = torch.max(probs, 0)
                return self.class_names[idx.item()], conf.item(), probs.cpu().numpy()

    #  UI UPDATE (harus dipanggil dari main thread via root.after)

    def _update_ui(
        self, frame_rgb, eye_bgr=None, pred=None, conf=None, probs=None, pupil_ok=False
    ):
        # Kamera feed
        img = Image.fromarray(frame_rgb).resize((530, 390), Image.LANCZOS)
        ph = ImageTk.PhotoImage(img)
        self.lbl_camera.config(image=ph, text="")
        self.lbl_camera.image = ph

        # Zoom mata
        if eye_bgr is not None and eye_bgr.size > 0:
            eye_rgb = cv2.cvtColor(eye_bgr, cv2.COLOR_BGR2RGB)
            eye_img = Image.fromarray(eye_rgb).resize((270, 155), Image.LANCZOS)
            eye_ph = ImageTk.PhotoImage(eye_img)
            self.lbl_eye.config(image=eye_ph, text="")
            self.lbl_eye.image = eye_ph

        # Status pupil
        if pupil_ok:
            self.lbl_pupil.config(text="🟢  Pupil: Terdeteksi  ✓", fg=self.SUCCESS)
        else:
            self.lbl_pupil.config(text="🔴  Pupil: Tidak terdeteksi", fg=self.DANGER)

        # Hasil prediksi
        if pred and conf is not None:
            self.lbl_name.config(text=pred)
            self.lbl_conf.config(text=f"Confidence:  {conf * 100:.1f}%")
            self.conf_bar["value"] = conf * 100

            if probs is not None:
                self.txt_prob.config(state="normal")
                self.txt_prob.delete("1.0", "end")
                for name, p in sorted(
                    zip(self.class_names, probs), key=lambda x: -x[1]
                ):
                    bar = "█" * int(p * 22) + "░" * (22 - int(p * 22))
                    self.txt_prob.insert("end", f"{name:<10} {p * 100:5.1f}%  {bar}\n")
                self.txt_prob.config(state="disabled")

    #  KAMERA

    def start_camera(self):
        if self.camera_running:
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror(
                "Error",
                "Tidak dapat membuka kamera!\n"
                "Pastikan kamera tidak dipakai aplikasi lain.",
            )
            return
        self.camera_running = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.var_status.set("📷  Kamera aktif — Arahkan mata kanan ke kamera…")
        threading.Thread(target=self._camera_loop, daemon=True).start()

    def _camera_loop(self):
        frame_count = 0
        last_pred = (None, None, None)  # cache hasil prediksi

        while self.camera_running:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # mirror agar natural
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = self.face_mesh.detect(mp_image)
            display = frame.copy()
            eye_bgr = None
            pupil_ok = False

            if results.face_landmarks:
                lm = results.face_landmarks[0]
                eye_bgr, (ex1, ey1, ex2, ey2) = self._extract_right_eye(frame, lm, w, h)

                # Kotak & label di atas frame
                cv2.rectangle(display, (ex1, ey1), (ex2, ey2), (88, 166, 255), 2)
                cv2.putText(
                    display,
                    "Mata Kanan",
                    (ex1, max(0, ey1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (88, 166, 255),
                    2,
                )

                pupil_ok = self._check_pupil(eye_bgr)

                # Prediksi setiap 15 frame
                if frame_count % 15 == 0 and self.model and eye_bgr.size > 0:
                    try:
                        last_pred = self._predict(eye_bgr)
                        self.root.after(
                            0,
                            lambda n=last_pred[0], c=last_pred[1]: self.var_status.set(
                                f"🎯  {n}  —  {c * 100:.1f}%"
                            ),
                        )
                    except Exception as exc:
                        print(f"Prediction error: {exc}")
            else:
                self.root.after(
                    0,
                    lambda: self.var_status.set(
                        "👁️  Wajah tidak terdeteksi — Hadapkan wajah ke kamera."
                    ),
                )

            disp_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            self.root.after(0, self._update_ui, disp_rgb, eye_bgr, *last_pred, pupil_ok)
            frame_count += 1

        if self.cap:
            self.cap.release()
        self.camera_running = False
        self.root.after(0, lambda: self.btn_start.config(state="normal"))
        self.root.after(0, lambda: self.btn_stop.config(state="disabled"))
        self.root.after(0, lambda: self.var_status.set("⏹  Kamera dihentikan."))

    def stop_camera(self):
        self.camera_running = False

    #  UPLOAD GAMBAR

    def upload_image(self):
        self.stop_camera()
        path = filedialog.askopenfilename(
            title="Pilih Gambar Mata",
            filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not path:
            return

        img_bgr = cv2.imread(path)
        if img_bgr is None:
            messagebox.showerror("Error", "Gagal membaca gambar!")
            return

        self.var_status.set(f"📁  Memproses: {os.path.basename(path)}")

        # Coba deteksi wajah dulu
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.face_mesh.detect(mp_image)
        h, w = img_bgr.shape[:2]

        eye_bgr = None
        pupil_ok = False

        if results.face_landmarks:
            lm = results.face_landmarks[0]
            eye_bgr, _ = self._extract_right_eye(img_bgr, lm, w, h)
            pupil_ok = self._check_pupil(eye_bgr)
        else:
            # Gambar raw mata (close-up) → pakai seluruh gambar
            eye_bgr = img_bgr
            pupil_ok = self._check_pupil(eye_bgr)
            self.var_status.set(
                "⚠️  Wajah tidak terdeteksi — gambar diproses sebagai gambar mata langsung."
            )

        pred, conf, probs = None, None, None
        if self.model and eye_bgr is not None and eye_bgr.size > 0:
            try:
                pred, conf, probs = self._predict(eye_bgr)
                self.var_status.set(f"✅  Hasil: {pred}  ({conf * 100:.1f}%)")
            except Exception as exc:
                err_msg = str(exc)
                messagebox.showerror("Error Prediksi", err_msg)
                return

        disp_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        self._update_ui(disp_rgb, eye_bgr, pred, conf, probs, pupil_ok)

    #  CLOSE

    def on_closing(self):
        self.camera_running = False
        self.root.destroy()


#  ENTRY POINT

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("960x720")
    root.minsize(860, 600)
    root.resizable(True, True)
    app = IrisApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
