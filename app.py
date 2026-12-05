import io
from datetime import datetime, timezone, timedelta
from fastapi import FastAPI, Request, Response
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter
from rembg import remove, new_session

app = FastAPI()
session = new_session("u2netp")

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

@app.api_route("/", methods=["GET", "HEAD"])
def health():
    return {"status": "ok", "service": "locket-weekday-depth"}

@app.post("/weekday-depth")
async def weekday_depth(request: Request):
    raw_bytes = await request.body()
    if not raw_bytes:
        return Response(content="Empty body", status_code=400)

    # 1. Cắt vuông 1080x1080
    bg = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    bg = ImageOps.fit(bg, (1080, 1080), method=Image.Resampling.LANCZOS)

    # 2. Tách mặt nạ người ở 512x512 để chạy nhanh & tiết kiệm RAM trên Render Free
    small = bg.resize((512, 512), Image.Resampling.LANCZOS)
    mask = remove(small, session=session, only_mask=True).convert("L")
    mask = mask.resize((1080, 1080), Image.Resampling.LANCZOS)
    fg = bg.copy()
    fg.putalpha(mask)

    # 3. Lấy thứ & ngày theo giờ Việt Nam (UTC+7)
    now_vn = datetime.now(timezone(timedelta(hours=7)))
    day_text = WEEKDAYS_VI[now_vn.weekday()]
    date_text = now_vn.strftime("%d.%m.%Y")

    # 4. Vẽ chữ lớn phía sau lưng + bóng mờ nhẹ
    text_layer = Image.new("RGBA", (1080, 1080), (0, 0, 0, 0))
    shadow_layer = Image.new("RGBA", (1080, 1080), (0, 0, 0, 0))

    font_size = 165
    font = ImageFont.truetype(FONT_PATH, font_size)
    draw_tmp = ImageDraw.Draw(text_layer)
    while draw_tmp.textbbox((0, 0), day_text, font=font)[2] > 980 and font_size > 80:
        font_size -= 5
        font = ImageFont.truetype(FONT_PATH, font_size)

    bbox = draw_tmp.textbbox((0, 0), day_text, font=font)
    tw = bbox[2] - bbox[0]
    tx = (1080 - tw) // 2 - bbox[0]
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

    # 5. Ghép 3 lớp: Nền gốc -> Bóng & Chữ thứ -> Người tách nền nét gốc
    out = Image.alpha_composite(bg, shadow_layer)
    out = Image.alpha_composite(out, text_layer)
    out = Image.alpha_composite(out, fg).convert("RGB")

    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=90)
    return Response(content=buf.getvalue(), media_type="image/jpeg")
