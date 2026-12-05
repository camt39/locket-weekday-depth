import gc
import io
from datetime import datetime, timezone, timedelta
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request, Response
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter

app = FastAPI()

# Ép chạy 1 luồng & tắt mem_pattern để tiết kiệm tối đa RAM trên Render Free 512MB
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

    mask_small = Image.fromarray((pred * 255).clip(0, 255).astype(np.uint8), mode="L")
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

    # 2. Tách mặt nạ người trực tiếp bằng ONNX (siêu nhẹ RAM)
    mask = get_person_mask(bg)
    fg = bg.copy()
    fg.putalpha(mask)

    # 3. Lấy thứ & ngày theo giờ Việt Nam (UTC+7)
    now_vn = datetime.now(timezone(timedelta(hours=7)))
    day_text = WEEKDAYS_VI[now_vn.weekday()]
    date_text = now_vn.strftime("%d.%m.%Y")

    # 4. Vẽ chữ lớn phía sau lưng + bóng mờ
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
    td.text((sx, 55), date_text, font=sub_font, fill=(255, 255, 255, 215))
    td.text((tx, ty), day_text, font=font, fill=(255, 255, 255, 245))

    # 5. Ghép 3 lớp: Ảnh gốc -> Bóng & Chữ -> Người tách nền
    out = Image.alpha_composite(bg, shadow_layer)
    out = Image.alpha_composite(out, text_layer)
    out = Image.alpha_composite(out, fg).convert("RGB")

    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=90)
    result = buf.getvalue()

    del bg, fg, mask, text_layer, shadow_layer, out, buf
    gc.collect()
    return Response(content=result, media_type="image/jpeg")
