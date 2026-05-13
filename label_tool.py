"""
label_tool.py
────────────────────────────────────────────────────────────────────────────
Web app dán nhãn ảnh ký tự thu thập được.

Cách dùng:
  python3 label_tool.py

Truy cập http://<IP>:5002
  - Ảnh ký tự hiện lên từng cái một
  - Nhấn phím A-Z / 0-9 để dán nhãn → tự động chuyển ảnh kế
  - Nhấn Space / Delete để bỏ qua (xóa ảnh nhiễu)
  - Nhấn Z để quay lại ảnh trước (undo)

Ảnh sau khi dán nhãn sẽ chuyển vào:
  collected_chars/labeled/<ký_tự>/<tên_file>.png
"""

import os
import shutil
from flask import Flask, jsonify, render_template_string, request

# ── Thư mục ──────────────────────────────────────────────────────────────────
UNLABELED_DIR = "collected_chars/unlabeled"
LABELED_DIR   = "collected_chars/labeled"
TRASH_DIR     = "collected_chars/trash"

for d in [UNLABELED_DIR, LABELED_DIR, TRASH_DIR]:
    os.makedirs(d, exist_ok=True)

app = Flask(__name__)


def get_files():
    return sorted([
        f for f in os.listdir(UNLABELED_DIR)
        if f.endswith(".png")
    ])


HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>Dán nhãn ký tự</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin:0; padding:0; }
  body {
    background: #0f172a; color: #e2e8f0;
    font-family: 'Segoe UI', Arial, sans-serif;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    min-height: 100vh; gap: 18px; padding: 20px;
  }
  h2 { color: #38bdf8; font-size: 1.3rem; }

  .card {
    background: #1e293b; border: 1px solid #334155;
    border-radius: 16px; padding: 28px 36px;
    display: flex; flex-direction: column;
    align-items: center; gap: 18px;
    min-width: 320px;
  }

  /* Ảnh ký tự — phóng to 4× để dễ nhìn */
  #char-img {
    width: 256px; height: 256px;
    image-rendering: pixelated;
    border: 3px solid #475569;
    border-radius: 8px;
    background: #000;
  }

  #filename {
    font-size: .75rem; color: #64748b;
    word-break: break-all; text-align: center;
  }

  #label-display {
    font-size: 3.5rem; font-weight: 900;
    color: #fbbf24; min-height: 56px;
    letter-spacing: 4px;
  }

  .progress-bar-wrap {
    width: 100%; background: #334155;
    border-radius: 99px; height: 8px; overflow: hidden;
  }
  .progress-bar {
    height: 100%; background: #38bdf8;
    border-radius: 99px; transition: width .2s;
  }
  #progress-text { font-size: .8rem; color: #94a3b8; }

  .stats {
    display: flex; gap: 24px; flex-wrap: wrap;
    justify-content: center;
  }
  .stat-item { text-align: center; }
  .stat-num  { font-size: 1.6rem; font-weight: 700; color: #22c55e; }
  .stat-lbl  { font-size: .72rem; color: #64748b; }

  .hint {
    font-size: .8rem; color: #64748b; text-align: center;
    line-height: 1.7;
  }
  .hint kbd {
    background: #334155; border-radius: 4px;
    padding: 1px 6px; font-size: .8rem; color: #e2e8f0;
  }

  #flash {
    position: fixed; top: 20px; left: 50%; transform: translateX(-50%);
    background: #22c55e; color: #fff; font-weight: 700;
    padding: 8px 24px; border-radius: 8px;
    font-size: 1.1rem; display: none;
    transition: opacity .2s;
  }
  #flash.error { background: #ef4444; }
  #flash.skip  { background: #f97316; }

  #done-banner {
    display: none; font-size: 1.4rem; color: #22c55e;
    font-weight: 700; text-align: center;
  }
</style>
</head>
<body>
<h2>🏷️ Dán nhãn ký tự biển số</h2>

<div id="flash"></div>

<div class="card">
  <img id="char-img" src="" alt="char">
  <div id="filename">—</div>
  <div id="label-display">?</div>

  <div class="progress-bar-wrap">
    <div class="progress-bar" id="progress-bar" style="width:0%"></div>
  </div>
  <div id="progress-text">0 / 0</div>
</div>

<div class="stats">
  <div class="stat-item">
    <div class="stat-num" id="cnt-labeled">0</div>
    <div class="stat-lbl">Đã dán nhãn</div>
  </div>
  <div class="stat-item">
    <div class="stat-num" id="cnt-remain" style="color:#fbbf24">0</div>
    <div class="stat-lbl">Còn lại</div>
  </div>
  <div class="stat-item">
    <div class="stat-num" id="cnt-trash" style="color:#ef4444">0</div>
    <div class="stat-lbl">Đã bỏ qua</div>
  </div>
</div>

<div class="hint">
  Nhấn <kbd>A–Z</kbd> / <kbd>0–9</kbd> để dán nhãn &nbsp;|&nbsp;
  <kbd>Space</kbd> hoặc <kbd>Del</kbd> để bỏ qua ảnh nhiễu &nbsp;|&nbsp;
  <kbd>Backspace</kbd> để undo
</div>

<div id="done-banner">🎉 Dán nhãn xong! Chạy <code>retrain_knn.py</code> để train lại.</div>

<script>
let current = null;
let history = [];

async function loadNext() {
  const res  = await fetch('/api/next');
  const data = await res.json();

  if (data.done) {
    document.getElementById('char-img').style.opacity = '.3';
    document.getElementById('label-display').innerText = '✓';
    document.getElementById('done-banner').style.display = 'block';
    return;
  }

  current = data.filename;
  document.getElementById('char-img').src = '/img/' + encodeURIComponent(data.filename) + '?t=' + Date.now();
  document.getElementById('filename').innerText   = data.filename;
  document.getElementById('label-display').innerText = '?';
  document.getElementById('progress-bar').style.width = data.progress + '%';
  document.getElementById('progress-text').innerText  =
    data.labeled + ' / ' + data.total + ' (còn ' + data.remaining + ')';
  document.getElementById('cnt-labeled').innerText = data.labeled;
  document.getElementById('cnt-remain').innerText  = data.remaining;
  document.getElementById('cnt-trash').innerText   = data.trash;
}

async function sendLabel(label) {
  if (!current) return;
  const res  = await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({filename: current, label: label})
  });
  const data = await res.json();
  if (data.ok) {
    history.push(current);
    showFlash(label === '__skip__' ? 'Bỏ qua' : '→ ' + label,
              label === '__skip__' ? 'skip' : '');
    loadNext();
  }
}

async function undoLast() {
  if (history.length === 0) return;
  const res  = await fetch('/api/undo', {method:'POST'});
  const data = await res.json();
  if (data.ok) {
    history.pop();
    showFlash('↩ Undo', 'skip');
    loadNext();
  }
}

function showFlash(msg, cls='') {
  const el = document.getElementById('flash');
  el.innerText  = msg;
  el.className  = cls;
  el.style.display = 'block';
  el.style.opacity = '1';
  setTimeout(() => { el.style.opacity='0'; }, 600);
  setTimeout(() => { el.style.display='none'; }, 800);
}

document.addEventListener('keydown', e => {
  if (e.repeat) return;
  const key = e.key.toUpperCase();

  if (e.key === 'Backspace') { undoLast(); return; }
  if (e.key === ' ' || e.key === 'Delete') { sendLabel('__skip__'); return; }

  if (/^[A-Z0-9]$/.test(key)) {
    document.getElementById('label-display').innerText = key;
    sendLabel(key);
  }
});

// Khởi động
loadNext();
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/img/<filename>")
def serve_img(filename):
    path = os.path.join(UNLABELED_DIR, filename)
    if not os.path.exists(path):
        return "", 404
    from flask import send_file
    return send_file(path, mimetype="image/png")


@app.route("/api/next")
def api_next():
    files     = get_files()
    labeled   = sum(len(os.listdir(os.path.join(LABELED_DIR, c)))
                    for c in os.listdir(LABELED_DIR)
                    if os.path.isdir(os.path.join(LABELED_DIR, c)))
    trash     = len(os.listdir(TRASH_DIR))
    total     = labeled + len(files) + trash
    remaining = len(files)

    if not files:
        return jsonify({"done": True, "labeled": labeled,
                        "remaining": 0, "trash": trash, "total": total})

    progress = round((labeled + trash) / total * 100, 1) if total > 0 else 0
    return jsonify({
        "done": False, "filename": files[0],
        "labeled": labeled, "remaining": remaining,
        "trash": trash, "total": total, "progress": progress
    })


@app.route("/api/label", methods=["POST"])
def api_label():
    data     = request.get_json()
    filename = data.get("filename", "")
    label    = data.get("label", "").strip().upper()
    src      = os.path.join(UNLABELED_DIR, filename)

    if not os.path.exists(src):
        return jsonify({"ok": False, "error": "file not found"})

    if label == "__SKIP__":
        shutil.move(src, os.path.join(TRASH_DIR, filename))
    else:
        # Chỉ chấp nhận ký tự thực sự có trên biển số xe Việt Nam
        VALID = set("0123456789ABCDEFGHKLMNPSTUVXYZ")
        if not label or label[0] not in VALID:
            return jsonify({"ok": False, "error": "invalid label"})
        dest_dir = os.path.join(LABELED_DIR, label)
        os.makedirs(dest_dir, exist_ok=True)
        shutil.move(src, os.path.join(dest_dir, filename))

    return jsonify({"ok": True})


@app.route("/api/undo", methods=["POST"])
def api_undo():
    """Lấy ảnh cuối cùng từ labeled/ hoặc trash/ về lại unlabeled/."""
    # Tìm file mới nhất trong labeled + trash
    candidates = []
    for char_dir in os.listdir(LABELED_DIR):
        d = os.path.join(LABELED_DIR, char_dir)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            candidates.append((os.path.getmtime(os.path.join(d, f)),
                                os.path.join(d, f)))
    for f in os.listdir(TRASH_DIR):
        fp = os.path.join(TRASH_DIR, f)
        candidates.append((os.path.getmtime(fp), fp))

    if not candidates:
        return jsonify({"ok": False})

    _, last_file = sorted(candidates, reverse=True)[0]
    shutil.move(last_file, os.path.join(UNLABELED_DIR, os.path.basename(last_file)))
    return jsonify({"ok": True})


if __name__ == "__main__":
    files = get_files()
    print(f"📂 Tìm thấy {len(files)} ảnh chưa dán nhãn.")
    print(f"🌐 Truy cập http://<IP>:5002 để bắt đầu dán nhãn.")
    app.run(host="0.0.0.0", port=5002, debug=False)
