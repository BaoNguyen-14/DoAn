import tkinter as tk
from tkinter import ttk, messagebox
import cv2
from PIL import Image, ImageTk
import threading
import asyncio
import os
import csv
from datetime import datetime
import json
import logging

import main_desktop

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('GUI')

class ParkingApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Smart Parking Dashboard (Raspberry Pi)")
        self.geometry("1024x768")
        self.configure(bg='#2c3e50')
        
        # Style
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure('TFrame', background='#2c3e50')
        self.style.configure('TLabel', background='#2c3e50', foreground='white', font=('Helvetica', 12))
        self.style.configure('Header.TLabel', font=('Helvetica', 20, 'bold'), foreground='#ecf0f1')
        self.style.configure('Stats.TLabel', font=('Helvetica', 14, 'bold'), foreground='#f1c40f')
        self.style.configure('Gate.TLabel', font=('Helvetica', 12, 'bold'), foreground='#2ecc71')
        self.style.configure('TButton', font=('Helvetica', 12, 'bold'), padding=10)
        
        self.setup_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        
    def setup_ui(self):
        # Header
        hdr = ttk.Label(self, text="HỆ THỐNG BÃI ĐẬU XE THÔNG MINH", style='Header.TLabel')
        hdr.pack(pady=6)
        
        # Stats
        self.stats_frame = ttk.Frame(self)
        self.stats_frame.pack(fill=tk.X, padx=20, pady=2)
        
        self.lbl_stats = ttk.Label(self.stats_frame, text="Đang tải dữ liệu...", style='Stats.TLabel')
        self.lbl_stats.pack(side=tk.TOP, pady=2)
        
        # Gate Status
        self.gate_frame = ttk.Frame(self)
        self.gate_frame.pack(fill=tk.X, padx=20, pady=2)
        
        self.lbl_entry_status = ttk.Label(self.gate_frame, text="CỔNG VÀO: Đang cập nhật", style='Gate.TLabel')
        self.lbl_entry_status.pack(side=tk.LEFT, expand=True)
        
        self.lbl_exit_status = ttk.Label(self.gate_frame, text="CỔNG RA: Đang cập nhật", style='Gate.TLabel')
        self.lbl_exit_status.pack(side=tk.RIGHT, expand=True)
        
        # ── Cameras Frame ────────────────────────────────────────────────────
        self._cam_w = 320
        self._cam_h = 200
        self._cam_size_measured = False

        self.cam_frame = tk.Frame(self, bg='#2c3e50')
        self.cam_frame.pack(fill=tk.X, expand=False, padx=20, pady=4)
        self.cam_frame.columnconfigure(0, weight=1)
        self.cam_frame.columnconfigure(1, weight=1)
        self.cam_frame.columnconfigure(2, weight=1)

        # Placeholder đen 320×200 — label có kích thước đúng ngay từ khi khởi động
        _black = ImageTk.PhotoImage(image=Image.new('RGB', (self._cam_w, self._cam_h), (0, 0, 0)))

        self.lbl_cam_entry = tk.Label(self.cam_frame, image=_black, bg='black')
        self.lbl_cam_entry.imgtk = _black
        self.lbl_cam_entry.grid(row=0, column=0, padx=4)
        ttk.Label(self.cam_frame, text="Camera Cổng Vào").grid(row=1, column=0)

        self.lbl_cam_exit = tk.Label(self.cam_frame, image=_black, bg='black')
        self.lbl_cam_exit.imgtk = _black
        self.lbl_cam_exit.grid(row=0, column=1, padx=4)
        ttk.Label(self.cam_frame, text="Camera Cổng Ra").grid(row=1, column=1)

        self.lbl_cam_parking = tk.Label(self.cam_frame, image=_black, bg='black')
        self.lbl_cam_parking.imgtk = _black
        self.lbl_cam_parking.grid(row=0, column=2, padx=4)
        ttk.Label(self.cam_frame, text="Camera Bãi Đậu").grid(row=1, column=2)

        # Recognized Plates Frame
        self.plate_frame = ttk.LabelFrame(self, text="Biển Số Gần Nhất")
        self.plate_frame.pack(fill=tk.X, padx=20, pady=3)
        self.plate_frame.columnconfigure(0, weight=1)
        self.plate_frame.columnconfigure(1, weight=1)
        
        self.lbl_plate_img_entry = tk.Label(self.plate_frame, bg='#34495e', width=20, height=4)
        self.lbl_plate_img_entry.grid(row=0, column=0, padx=5, pady=3)
        self.lbl_plate_txt_entry = ttk.Label(self.plate_frame, text="Cổng Vào: --", font=('Helvetica', 13, 'bold'))
        self.lbl_plate_txt_entry.grid(row=1, column=0, pady=2)
        
        self.lbl_plate_img_exit = tk.Label(self.plate_frame, bg='#34495e', width=20, height=4)
        self.lbl_plate_img_exit.grid(row=0, column=1, padx=5, pady=3)
        self.lbl_plate_txt_exit = ttk.Label(self.plate_frame, text="Cổng Ra: --", font=('Helvetica', 13, 'bold'))
        self.lbl_plate_txt_exit.grid(row=1, column=1, pady=2)

        # ── 3 Nút điều khiển ───────────────────────────────────────────
        self.btn_frame = ttk.Frame(self)
        self.btn_frame.pack(fill=tk.X, padx=20, pady=5)
        btn_style = dict(font=('Helvetica', 11, 'bold'), pady=7, padx=12,
                         relief=tk.RAISED, bd=2, cursor='hand2')
        tk.Button(self.btn_frame, text="🚪 Mở Cổng Vào", bg='#27ae60', fg='white',
                  command=lambda: self.open_gate('entry'), **btn_style
                  ).pack(side=tk.LEFT, padx=8, expand=True, fill=tk.X)
        tk.Button(self.btn_frame, text="🚗 Mở Cổng Ra", bg='#2980b9', fg='white',
                  command=lambda: self.open_gate('exit'), **btn_style
                  ).pack(side=tk.LEFT, padx=8, expand=True, fill=tk.X)
        tk.Button(self.btn_frame, text="📊 Xuất Báo Cáo & Reset", bg='#8e44ad', fg='white',
                  command=self.export_reset, **btn_style
                  ).pack(side=tk.LEFT, padx=8, expand=True, fill=tk.X)
        # ── Lịch sử xe ra vào (4 hàng) ──────────────────────────────────
        hist_outer = ttk.LabelFrame(self, text="📋 Lịch Sử Xe Ra Vào")
        hist_outer.pack(fill=tk.BOTH, expand=True, padx=20, pady=3)
        cols = ('Biển số vào', 'Giờ vào', 'Biển số ra', 'Giờ ra', 'Thời gian (ph)', 'Chi phí (VND)', 'Trạng thái')
        self.history_tree = ttk.Treeview(hist_outer, columns=cols, show='headings', height=4)
        col_widths = [120, 80, 120, 80, 90, 110, 110]
        for col, w in zip(cols, col_widths):
            self.history_tree.heading(col, text=col)
            self.history_tree.column(col, width=w, anchor='center')
        self.history_tree.tag_configure('even',   background='#2c3e50', foreground='white')
        self.history_tree.tag_configure('odd',    background='#34495e', foreground='white')
        self.history_tree.tag_configure('active', background='#1a5276', foreground='#f9e79f')
        sb2 = ttk.Scrollbar(hist_outer, orient=tk.VERTICAL, command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=sb2.set)
        self.history_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb2.pack(side=tk.RIGHT, fill=tk.Y)

        # ── Log nhỏ gọn (3 dòng) ─────────────────────────────────────
        self.log_text = tk.Text(self, height=3, bg='#34495e', fg='white',
                                font=('Consolas', 9))
        self.log_text.pack(fill=tk.X, padx=20, pady=4)
        self.log("Giao diện đã khởi động...")
        
    def process_broadcast(self, msg):
        msg_type = msg.get('type')
        payload = msg.get('payload', {})
        
        if msg_type == 'stats_update':
            t_in = payload.get('totalIn', 0)
            t_out = payload.get('totalOut', 0)
            a_slots = payload.get('availableSlots', 0)
            t_slots = payload.get('totalSlots', 0)
            cost = payload.get('lastCost')
            cost_str = f"{cost} VND" if cost is not None else "--"
            self.lbl_stats.config(text=f"Số xe vào: {t_in}  |  Số xe ra: {t_out}  |  Chỗ trống: {a_slots}/{t_slots}  |  Phí thu gần nhất: {cost_str}")
            
        elif msg_type == 'gate_status':
            gt = payload.get('gateType')
            sv = payload.get('servo')
            ir = payload.get('ir')
            st_text = f"CỔNG {'VÀO' if gt=='entry' else 'RA'}: Barrier {'MỞ' if sv=='open' else 'ĐÓNG'} | IR: {'CÓ XE' if ir=='detected' else 'TRỐNG'}"
            if gt == 'entry':
                self.lbl_entry_status.config(text=st_text)
            else:
                self.lbl_exit_status.config(text=st_text)
                
        elif msg_type == 'plate_recognized':
            gt = payload.get('gateType')
            plate = payload.get('plateText')
            conf = payload.get('confidence', 0)
            img_url = payload.get('imageUrl', '')
            self.log(f"[{gt.upper()}] Nhận diện biển số: {plate} (Độ tin cậy: {conf}%)")
            
            if img_url:
                filename = img_url.split('/')[-1]
                filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'captures', filename)
                if os.path.exists(filepath):
                    try:
                        img = Image.open(filepath)
                        # Tỉ lệ chung của biển số là khoảng 160x50 hoặc tương đương
                        img = img.resize((160, 60))
                        imgtk = ImageTk.PhotoImage(image=img)
                        if gt == 'entry':
                            self.lbl_plate_img_entry.imgtk = imgtk
                            self.lbl_plate_img_entry.configure(image=imgtk, width=160, height=60)
                            self.lbl_plate_txt_entry.config(text=f"Cổng Vào: {plate}")
                        else:
                            self.lbl_plate_img_exit.imgtk = imgtk
                            self.lbl_plate_img_exit.configure(image=imgtk, width=160, height=60)
                            self.lbl_plate_txt_exit.config(text=f"Cổng Ra: {plate}")
                    except Exception as e:
                        logger.error(f"Cannot load plate image: {e}")
            
        elif msg_type == 'buzzer_feedback':
            self.log(f"[{payload.get('gateType').upper()}] Phản hồi: {payload.get('type')}")

        elif msg_type == 'session_update':
            self.update_history()

    def log(self, msg):
        now = datetime.now().strftime('%H:%M:%S')
        self.log_text.insert(tk.END, f"[{now}] {msg}\n")
        self.log_text.see(tk.END)

    def update_history(self):
        """Làm mới bảng lịch sử xe ra vào từ state.history_sessions."""
        # Xóa toàn bộ rows cũ
        for row in self.history_tree.get_children():
            self.history_tree.delete(row)

        sessions = list(main_desktop.state.history_sessions)
        for i, s in enumerate(reversed(sessions)):  # mới nhất ở trên
            plate_in  = s.get('plateIn', '--') or '--'
            time_in   = s.get('timeIn', '')
            time_in   = time_in[11:19] if len(time_in) >= 19 else time_in
            plate_out = s.get('plateOut', '') or ''
            time_out  = s.get('timeOut', '') or ''
            time_out  = time_out[11:19] if len(time_out) >= 19 else time_out
            duration  = str(s.get('durationMinutes', '')) if s.get('durationMinutes') is not None else ''
            cost_val  = s.get('cost')
            cost      = f"{cost_val:,}".replace(',', '.') if cost_val is not None else ''
            if not s.get('timeOut'):
                status = '⏳ Đang trong bãi'
                tag = 'active'
            elif s.get('matched') is True:
                status = '✅ Đã ra'
                tag = 'even' if i % 2 == 0 else 'odd'
            else:
                status = '⚠️ Lỗi'
                tag = 'odd'

            self.history_tree.insert('', tk.END,
                values=(plate_in, time_in, plate_out or '--', time_out or '--',
                        duration, cost, status),
                tags=(tag,))

    def ask_plate_manual(self, gate_type: str, result_event, result_holder: list):
        """Hiện hộp thoại nhập biển số thủ công khi camera thất bại."""
        gate_name = "Cổng Vào" if gate_type == "entry" else "Cổng Ra"
        self.log(f"⚠️ [{gate_type.upper()}] Camera không nhận diện được, chờ nhập thủ công...")

        dialog = tk.Toplevel(self)
        dialog.title(f"Nhập Biển Số Thủ Công – {gate_name}")
        dialog.geometry("420x220")
        dialog.configure(bg='#2c3e50')
        dialog.resizable(False, False)
        dialog.grab_set()   # Modal – chặn input cửa sổ chính
        dialog.focus_set()

        # Căn giữa màn hình
        dialog.update_idletasks()
        sw = dialog.winfo_screenwidth()
        sh = dialog.winfo_screenheight()
        x = (sw - 420) // 2
        y = (sh - 220) // 2
        dialog.geometry(f"420x220+{x}+{y}")

        tk.Label(dialog,
                 text=f"⚠️ Camera không nhận diện được biển số\n{gate_name} – Vui lòng nhập thủ công:",
                 bg='#2c3e50', fg='#f39c12',
                 font=('Helvetica', 11, 'bold')).pack(pady=14)

        entry_var = tk.StringVar()
        entry = tk.Entry(dialog, textvariable=entry_var,
                         font=('Helvetica', 18, 'bold'), width=14, justify='center')
        entry.pack(pady=4)
        entry.focus_set()

        def _confirm():
            plate = entry_var.get().strip().upper()
            result_holder.append(plate if plate else None)
            result_event.set()
            self.log(f"✏️  [{gate_type.upper()}] Nhập thủ công: {plate or '(bỏ qua)'}")
            dialog.destroy()

        def _skip():
            result_holder.append(None)
            result_event.set()
            self.log(f"⏭  [{gate_type.upper()}] Bỏ qua nhập thủ công")
            dialog.destroy()

        entry.bind('<Return>', lambda e: _confirm())

        btn_frame = tk.Frame(dialog, bg='#2c3e50')
        btn_frame.pack(pady=10)
        tk.Button(btn_frame, text="✅ Xác nhận", command=_confirm,
                  bg='#27ae60', fg='white',
                  font=('Helvetica', 11, 'bold'), padx=14).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="⏭ Bỏ qua", command=_skip,
                  bg='#e74c3c', fg='white',
                  font=('Helvetica', 11, 'bold'), padx=14).pack(side=tk.LEFT, padx=10)
        
    def open_gate(self, gate_type):
        if main_desktop.bg_loop:
            async def _open():
                await main_desktop.open_barrier_async(gate_type)
                await main_desktop.handle_barrier_auto_close(gate_type)
            asyncio.run_coroutine_threadsafe(_open(), main_desktop.bg_loop)
            self.log(f"Đã gửi lệnh mở cổng {gate_type}")
            
    def export_reset(self):
        if messagebox.askyesno("Xác nhận", "Bạn có chắc chắn muốn xuất báo cáo và reset hệ thống?"):
            self.log("Bắt đầu xuất dữ liệu và reset...")
            
            if not os.path.exists('exports'):
                os.makedirs('exports')
            
            filename = f"exports/History_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            try:
                with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
                    f.write("sep=,\n")
                    writer = csv.writer(f)
                    writer.writerow(['Session ID', 'UID The', 'Bien so vao', 'Gio vao', 'Bien so ra', 'Gio ra', 'Thoi gian (phut)', 'Chi phi (VND)', 'Trang thai'])
                    for s in main_desktop.state.history_sessions:
                        status = 'Da ra' if s.get('timeOut') else 'Dang trong bai'
                        writer.writerow([
                            s.get('id', ''),
                            s.get('cardUID', ''),
                            s.get('plateIn', ''),
                            s.get('timeIn', ''),
                            s.get('plateOut', ''),
                            s.get('timeOut', ''),
                            s.get('durationMinutes', ''),
                            s.get('cost', ''),
                            status
                        ])
                self.log(f"Đã xuất file: {filename}")
            except Exception as e:
                self.log(f"Lỗi xuất file: {e}")
            
            # Reset
            main_desktop.state.total_in = 0
            main_desktop.state.total_out = 0
            main_desktop.state.last_cost = None
            main_desktop.state.history_sessions = []
            
            if main_desktop.bg_loop:
                asyncio.run_coroutine_threadsafe(main_desktop.send_stats(), main_desktop.bg_loop)
                self.log("Hệ thống đã được reset cho ca làm việc mới.")
            
    def _measure_cam_size(self):
        """Chỉ đo khi chưa đo lần nào — tránh feedback loop phóng to."""
        if self._cam_size_measured:
            return
        w = self.lbl_cam_entry.winfo_width()
        h = self.lbl_cam_entry.winfo_height()
        if w > 10 and h > 10:
            self._cam_w = w
            self._cam_h = h
            self._cam_size_measured = True
            logger.info(f"Camera label size: {w}×{h}")

    def _to_imgtk(self, frame, bgr: bool = False):
        """
        Chuyển frame → ImageTk vừa ô camera.
        - bgr=False : frame đã là RGB (PiCamera2 quirk RGB888) — truyền thẳng vào PIL.
        - bgr=True  : frame từ OpenCV/webcam (BGR) — cần đảo kênhchan trước khi hiển thị.
        """
        resized = cv2.resize(frame, (self._cam_w, self._cam_h))
        if bgr:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return ImageTk.PhotoImage(image=Image.fromarray(resized))

    def update_video(self):
        # Đo kích thước thực 1 lần sau khi render
        self._measure_cam_size()

        # Entry Camera — màu gốc, không xử lý thêm
        if main_desktop.camera_mgr and main_desktop.camera_mgr.available:
            frame = main_desktop.camera_mgr.capture_frame()
            if frame is not None:
                imgtk = self._to_imgtk(frame)
                self.lbl_cam_entry.imgtk = imgtk
                self.lbl_cam_entry.configure(image=imgtk)
                # Cổng ra dùng chung camera (1 camera)
                self.lbl_cam_exit.imgtk = imgtk
                self.lbl_cam_exit.configure(image=imgtk)

        # Parking Webcam — OpenCV trả BGR, cần convert sang RGB cho PIL
        try:
            from webcam_manager import get_webcam
            webcam = get_webcam()
            if webcam:
                wframe = webcam.read_frame()
                if wframe is not None:
                    imgtkw = self._to_imgtk(wframe, bgr=True)
                    self.lbl_cam_parking.imgtk = imgtkw
                    self.lbl_cam_parking.configure(image=imgtkw)
        except Exception:
            pass

        self.after(100, self.update_video)
        
    def on_closing(self):
        self.destroy()
        os._exit(0)

if __name__ == '__main__':
    def start_backend():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(main_desktop.main())
        except Exception as e:
            logger.error(f"Backend error: {e}")

    # Start Backend Thread
    t = threading.Thread(target=start_backend, daemon=True)
    t.start()
    
    # Start GUI
    app = ParkingApp()
    main_desktop.app_instance = app
    
    # Init video update loop
    app.after(2000, app.update_video)
    
    app.mainloop()
