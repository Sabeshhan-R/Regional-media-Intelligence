"""Generate a 4-page Tamil regional newspaper demo PDF with positive & negative stories for monitored brands."""

import textwrap
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = Path("C:/Windows/Fonts/Nirmala.ttc")
OUT_PDF = Path("samples/tamil_demo_newspaper.pdf")

PAGES = [
    {
        "page_label": "பக்கம் 1 | சென்னைப் பதிப்பு | 17-12-2026",
        "headline": "பேயூ (PayU) கட்டணத் தளத்தில் 4 மணி நேர கோளாறு: RBI நோட்டீஸ்",
        "body": (
            "சென்னை: டிஜிட்டல் கட்டண நிறுவனமான பேயூ (PayU) தளத்தில் நேற்று நான்கு மணி நேரம் "
            "ஏற்பட்ட தொழில்நுட்பக் கோளாறால் தமிழ்நாடு முழுவதும் ஆயிரக்கணக்கான ஆன்லைன் வணிகர்களின் "
            "பரிவர்த்தனைகள் முற்றிலும் நிறுத்தப்பட்டன. பண்டிகை கால விற்பனை பாதிக்கப்பட்டதாக வணிகர் "
            "சங்கங்கள் கடும் கண்டனம் தெரிவித்துள்ளன. இது குறித்து இந்திய ரிசர்வ் வங்கி (RBI) "
            "உடனடி விளக்கம் கேட்டு பேயூ நிறுவனத்திற்கு நோட்டீஸ் அனுப்பியுள்ளது."
        ),
        "side_headline": "வானிலை அறிக்கை",
        "side_body": "சென்னை மற்றும் புறநகர் பகுதிகளில் மாலை நேரத்தில் லேசான மழை பெய்ய வாய்ப்புள்ளது.",
    },
    {
        "page_label": "பக்கம் 2 | கோவைப் பதிப்பு | 17-12-2026",
        "headline": "சொமேட்டோ (Zomato) நிறுவனம் 42% லாப வளர்ச்சி: உணவகங்கள் வரவேற்பு",
        "body": (
            "கோயம்புத்தூர்: உணவு விநியோக நிறுவனமான சொமேட்டோ (Zomato) இரண்டாவது காலாண்டில் "
            "42 சதவீத நிகர லாப வளர்ச்சியைப் பதிவு செய்துள்ளது. தமிழ்நாட்டின் சிறு மற்றும் "
            "நடுத்தர உணவகங்களுக்கு விரைவான கட்டணத் தீர்வு மற்றும் குறைந்த கமிஷன் திட்டத்தை "
            "அறிமுகப்படுத்தியதற்கு உணவக உரிமையாளர்கள் சங்கம் பாராட்டு தெரிவித்துள்ளது. "
            "இதனால் டெலிவரி ஊழியர்களின் வருமானமும் உயர்ந்துள்ளது."
        ),
        "side_headline": "தொழில் செய்திகள்",
        "side_body": "கோவை ஜவுளிச் சந்தையில் ஏற்றுமதி ஆர்டர்கள் இந்த மாதம் 12 சதவீதம் அதிகரித்துள்ளன.",
    },
    {
        "page_label": "பக்கம் 3 | மதுரைப் பதிப்பு | 17-12-2026",
        "headline": "எச்டிஎஃப்சி வங்கி (HDFC Bank) செயலி முடக்கம்: வாடிக்கையாளர்கள் அவதி",
        "body": (
            "மதுரை: எச்டிஎஃப்சி வங்கி (HDFC Bank) மொபைல் பேங்கிங் மற்றும் யுபிஐ சேவைகள் "
            "நேற்று காலை முதல் சுமார் மூன்று மணி நேரம் செயல்படாததால் வாடிக்கையாளர்கள் "
            "பணப் பரிமாற்றம் செய்ய முடியாமல் பெரும் சிரமத்திற்கு உள்ளாகினர். வங்கியின் "
            "வாடிக்கையாளர் சேவை மையத்திலும் சரியான பதில் கிடைக்காததால் சமூக வலைதளங்களில் "
            "கடும் விமர்சனங்கள் எழுந்துள்ளன."
        ),
        "side_headline": "வேளாண் தகவல்",
        "side_body": "மதுரை மாவட்டத்தில் நெல் அறுவடைப் பணிகள் தீவிரமாக நடைபெற்று வருகின்றன.",
    },
    {
        "page_label": "பக்கம் 4 | திருச்சிப் பதிப்பு | 17-12-2026",
        "headline": "பேயூ (PayU) நிறுவனத்திற்கு ஃபின்டெக் விருது 2026: சிறு வணிகர்களுக்குப் பலன்",
        "body": (
            "திருச்சி: சிறு வணிகர்களுக்கான உடனடி பணப் பரிவர்த்தனை (Instant Settlement) சேவையைத் "
            "தொடங்கியதற்காக பேயூ (PayU) நிறுவனத்திற்கு 2026-ஆம் ஆண்டின் சிறந்த ஃபின்டெக் விருது "
            "வழங்கப்பட்டது. கடந்த காலாண்டில் மட்டும் தமிழ்நாட்டில் 50,000 புதிய கடைகள் பேயூ "
            "நெட்வொர்க்கில் இணைந்துள்ளதாகவும், பரிவர்த்தனை வெற்றி விகிதம் 99.4% ஆக உயர்ந்துள்ளதாகவும் "
            "நிறுவனம் தெரிவித்துள்ளது."
        ),
        "side_headline": "கல்விச் செய்திகள்",
        "side_body": "அரசுப் பள்ளிகளில் அறிவியல் கண்காட்சி அடுத்த வாரம் நடைபெறவுள்ளது.",
    },
]


def _load_font(size: int, index: int = 0) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if FONT_PATH.is_file():
        return ImageFont.truetype(str(FONT_PATH), size=size, index=index)
    return ImageFont.load_default()


def render_page_image(spec: dict[str, str], out_png: Path) -> Path:
    w, h = 1240, 1754
    img = Image.new("RGB", (w, h), color=(250, 248, 242))
    draw = ImageDraw.Draw(img)

    font_masthead = _load_font(44, index=1)
    font_sub = _load_font(22, index=0)
    font_headline = _load_font(34, index=1)
    font_body = _load_font(25, index=0)

    # Masthead banner
    draw.rectangle([40, 35, w - 40, 130], fill=(20, 34, 62))
    draw.text((65, 58), "தினத்தந்தி டெமோ செய்தித்தாள் (TAMIL DEMO)", font=font_masthead, fill=(255, 255, 255))
    draw.text((65, 145), spec["page_label"], font=font_sub, fill=(60, 60, 60))
    draw.line([(40, 185), (w - 40, 185)], fill=(30, 30, 30), width=3)

    # Main article column (left)
    draw.rectangle([50, 210, 810, 1080], outline=(100, 100, 100), width=2)
    y = 235
    for line in textwrap.wrap(spec["headline"], width=34):
        draw.text((75, y), line, font=font_headline, fill=(15, 15, 15))
        y += 46

    y += 18
    draw.line([(75, y), (785, y)], fill=(180, 180, 180), width=2)
    y += 22

    for line in textwrap.wrap(spec["body"], width=48):
        draw.text((75, y), line, font=font_body, fill=(35, 35, 35))
        y += 38

    # Side column (right) - decoy/general news
    draw.rectangle([840, 210, w - 50, 1080], outline=(150, 150, 150), width=2)
    draw.text((865, 235), spec["side_headline"], font=font_headline, fill=(40, 40, 40))
    sy = 300
    for line in textwrap.wrap(spec["side_body"], width=22):
        draw.text((865, sy), line, font=font_body, fill=(60, 60, 60))
        sy += 36

    img.save(str(out_png))
    return out_png


def main() -> int:
    tmp_dir = Path("samples/tmp_tamil_pages")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()
    for idx, spec in enumerate(PAGES, start=1):
        png_path = tmp_dir / f"page_{idx}.png"
        render_page_image(spec, png_path)
        page = doc.new_page(width=595, height=842)
        page.insert_image(fitz.Rect(0, 0, 595, 842), filename=str(png_path))

    doc.save(str(OUT_PDF))
    doc.close()
    print(f"Generated {OUT_PDF} ({len(PAGES)} pages, {OUT_PDF.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
