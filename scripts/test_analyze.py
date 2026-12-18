"""Test script for pipeline.analyze on 3 sample articles (positive, negative, neutral)."""

import json
import sys

from pipeline.analyze import analyze_article

SAMPLES = [
    {
        "label": "POSITIVE (Hindi - award & expansion)",
        "brand": "PayU",
        "aliases": ("PayU", "पेयू", "பேயூ"),
        "language": "hi",
        "text": (
            "मुंबई: डिजिटल भुगतान कंपनी पेयू (PayU) को छोटे व्यापारियों के लिए त्वरित "
            "सेटलमेंट सेवा शुरू करने पर 'फिनटेक इनोवेशन अवार्ड 2026' से सम्मानित किया गया। "
            "कंपनी ने बताया कि पिछले तिमाही में उसके नेटवर्क से 2 लाख नए दुकानदार जुड़े हैं "
            "और लेनदेन की सफलता दर 99.4 प्रतिशत तक पहुंच गई है।"
        ),
    },
    {
        "label": "NEGATIVE (Tamil - outage & regulatory warning)",
        "brand": "PayU",
        "aliases": ("PayU", "पेयू", "பேயூ"),
        "language": "ta",
        "text": (
            "சென்னை: பேயூ (PayU) கட்டணத் தளத்தில் நேற்று நான்கு மணி நேரம் ஏற்பட்ட "
            "தொழில்நுட்பக் கோளாறால் ஆயிரக்கணக்கான ஆன்லைன் வணிகர்களின் பரிவர்த்தனைகள் "
            "நிறுத்தப்பட்டன. இது குறித்து இந்திய ரிசர்வ் வங்கி (RBI) விளக்கம் கேட்டு "
            "நோட்டீஸ் அனுப்பியுள்ளதாகத் தகவல்கள் தெரிவிக்கின்றன."
        ),
    },
    {
        "label": "NEUTRAL (Hindi - tangential mention in broader market report)",
        "brand": "PayU",
        "aliases": ("PayU", "पेयू", "பேயூ"),
        "language": "hi",
        "text": (
            "नई दिल्ली: त्योहारी सीजन के दौरान देश में ऑनलाइन खरीदारी में 18 प्रतिशत की वृद्धि "
            "दर्ज की गई। उद्योग रिपोर्ट के अनुसार उपभोक्ताओं ने यूपीआई और कार्ड से भुगतान किया, "
            "जिनमें रेजरपे, पेयू (PayU) और कैशफ्री जैसे पेमेंट गेटवे शामिल थे। विशेषज्ञों का "
            "मानना है कि अगले वर्ष ई-कॉमर्स बाजार और बढ़ेगा।"
        ),
    },
]


def main() -> int:
    for sample in SAMPLES:
        print("=" * 80)
        print(f"SAMPLE: {sample['label']}")
        print("=" * 80)
        try:
            result = analyze_article(
                text=sample["text"],
                brand=sample["brand"],
                aliases=sample["aliases"],
                language=sample["language"],
            )
            if result is None:
                print("Analysis failed and was routed to review queue.", file=sys.stderr)
                return 1
            print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
        except Exception as exc:
            print(f"Error running sample '{sample['label']}': {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
