import gc
import io
from datetime import datetime, timezone, timedelta
import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request, Response
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter

app = FastAPI()

# Chạy 1 luồng & tắt mem_pattern để giữ RAM thấp trên Render Free 512MB
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.inter_op_num_threads = 1
opts.enable_mem_pattern = False
session = ort.InferenceSession(
    "/app/u2netp.onnx",
    sess_options=opts,
    providers=["CPUExecutionProvider"],
)
INPUT_NAME = session.get_inputs()[0].name

# Bộ nhận diện khuôn mặt siêu nhẹ (có sẵn trong OpenCV, không cần tải thêm)
FACE_FRONT = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
FACE_PROFILE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_profileface.xml"
)

WEEKDAYS_VI = {
    0: "THỨ HAI",
    1: "THỨ BA",
    2: "THỨ TƯ",
    3: "THỨ NĂM",
    4: "THỨ SÁU",
    5: "THỨ BẢY",
    6: "CHỦ NHẬT",
}

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def has_human_face(pil_img: Image.Image) -> bool:
    gray = np.asarray(pil_img.convert("L").resize((480, 480), Image.Resampling.BILINEAR))
    gray = cv2.equalizeHist(gray)

    faces = FACE_FRONT.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(45, 45))
    if len(faces) > 0:
        return True

    profiles = FACE_PROFILE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(45, 45))
    if len(profiles) > 0:
        return True

    flipped = cv2.flip(gray, 1)
    profiles_r = FACE_PROFILE.detectMultiScale(flipped, scaleFactor=1.1, minNeighbors=5, minSize=(45, 45))
    return len(profiles_r) > 0


def get_person_mask(pil_img: Image.Image) -> Image.Image:
    small = pil_img.convert("RGB").resize((320, 320), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    tensor = np.expand_dims(arr.transpose(2, 0, 1), axis=0)

    pred = session.run(None, {INPUT_NAME: tensor})[0][0, 0]
    pmin, pmax = float(pred.min()), float(pred.max())
    if pmax - pmin > 1e-6:
        pred = (pred - pmin) / (pmax - pmin)
    else:
        pred = np.zeros_like(pred)

    # Làm sạch vùng bóng mờ nhạt để viền tách nét, không làm xám chữ
    pred = np.clip((pred - 0.35) / 0.45, 0.0, 1.0)
    mask_small = Image.fromarray((pred * 255).astype(np.uint8), mode="L")
    return mask_small.resize((1080, 1080), Image.Resampling.BILINEAR)


@app.api_route("/", methods=["GET", "HEAD"])
def health():
    return {"status": "ok", "service": "locket-weekday-depth"}


@app.post("/weekday-depth")
async def weekday_depth(request: Request):
    raw_bytes = await request.body()
    if not raw_bytes:
        return Response(content="Empty body", status_code=400)

    # 1. Đọc ảnh, giữ đúng chiều EXIF iPhone và cắt vuông 1080x1080
    bg = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGBA")
    bg = ImageOps.fit(bg, (1080, 1080), method=Image.Resampling.LANCZOS)

    # 2. Lấy thứ & ngày theo giờ Việt Nam (UTC+7)
    now_vn = datetime.now(timezone(timedelta(hours=7)))
    day_text = WEEKDAYS_VI[now_vn.weekday()]
    date_text = now_vn.strftime("%d.%m.%Y")

    # 3. Vẽ chữ lớn + bóng mờ
    text_layer = Image.new("RGBA", (1080, 1080), (0, 0, 0, 0))
    shadow_layer = Image.new("RGBA", (1080, 1080), (0, 0, 0, 0))

    font_size = 165
    font = ImageFont.truetype(FONT_PATH, font_size)
    draw_tmp = ImageDraw.Draw(text_layer)
    while draw_tmp.textbbox((0, 0), day_text, font=font)[2] > 980 and font_size > 80:
        font_size -= 5
        font = ImageFont.truetype(FONT_PATH, font_size)

    bbox = draw_tmp.textbbox((0, 0), day_text, font=font)
    tx = (1080 - (bbox[2] - bbox[0])) // 2 - bbox[0]
    ty = 115

    sd = ImageDraw.Draw(shadow_layer)
    sd.text((tx, ty + 8), day_text, font=font, fill=(0, 0, 0, 145))
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=10))

    td = ImageDraw.Draw(text_layer)
    sub_font = ImageFont.truetype(FONT_PATH, 42)
    sb = td.textbbox((0, 0), date_text, font=sub_font)
    sx = (1080 - (sb[2] - sb[0])) // 2 - sb[0]
    td.text((sx, 55), date_text, font=sub_font, fill=(255, 255, 255, 225))
    td.text((tx, ty), day_text, font=font, fill=(255, 255, 255, 250))

    # 4. Ghép ảnh gốc + bóng + chữ
    out = Image.alpha_composite(bg, shadow_layer)
    out = Image.alpha_composite(out, text_layer)

    # 5. Chỉ tách nền đè lên chữ khi CÓ NGƯỜI và không che quá 55% vùng chữ
    if has_human_face(bg):
        mask = get_person_mask(bg)
        mask_arr = np.asarray(mask)
        # Kiểm tra tỷ lệ vùng chữ (y=50..290) bị che
        text_band = mask_arr[50:290, 60:1020]
        cover_ratio = float((text_band > 128).mean())
        if cover_ratio < 0.55:
            fg = bg.copy()
            fg.putalpha(mask)
            out = Image.alpha_composite(out, fg)
            del fg
        del mask, mask_arr, text_band

    out_rgb = out.convert("RGB")
    buf = io.BytesIO()
    out_rgb.save(buf, format="JPEG", quality=90)
    result = buf.getvalue()

    del bg, text_layer, shadow_layer, out, out_rgb, buf
    gc.collect()
    return Response(content=result, media_type="image/jpeg")
