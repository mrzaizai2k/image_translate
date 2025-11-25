from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont
import os
import requests
import statistics


class GoogleTranslator:
    def __init__(self):
        pass

    def translate(self, text, to_lang, max_input_length=4900):
        url = 'https://translate.googleapis.com/translate_a/single'

        def get_translation_chunk(chunk):
            params = {
                'client': 'gtx',
                'sl': 'auto',
                'tl': to_lang,
                'dt': ['t', 'bd'],
                'dj': '1',
                'source': 'popup5',
                'q': chunk
            }
            response = requests.get(url, params=params, verify=False).json()
            sentences = response['sentences']
            translated_chunk = "".join(sentence['trans'] for sentence in sentences)
            return translated_chunk

        if len(text) <= max_input_length:
            return get_translation_chunk(text)

        translated_text = ""
        for i in range(0, len(text), max_input_length):
            chunk = text[i:i + max_input_length]
            translated_text += get_translation_chunk(chunk) + "\n"

        return translated_text.strip()


def initialize_ocr():
    """Initialize the new PaddleOCR model."""
    return PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )


def read_image_text(ocr_model, image_path):
    """Perform OCR using new predict() method and return extracted text with positions."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    result = ocr_model.predict(image_path)[0]
    extracted_text = []

    texts = result['rec_texts']
    boxes = result['rec_polys']  # polygon points for each text
    for text, box in zip(texts, boxes):
        extracted_text.append({"text": text, "box": box.tolist()})

    return extracted_text


def translate_text(text_list, translator, target_lang="en"):
    """Translate a list of texts into the target language."""
    translated = []
    for item in text_list:
        translated_text = translator.translate(item["text"], to_lang=target_lang)
        translated.append({"text": translated_text, "box": item["box"]})
    return translated


def calculate_font_size_from_texts(texts):
    """Calculate font size based on median height of OCR bounding boxes."""
    heights = []
    for item in texts:
        box = item["box"]
        y_coords = [point[1] for point in box]
        height = max(y_coords) - min(y_coords)
        heights.append(height)

    if not heights:
        return 40

    median_height = statistics.median(heights)
    return int(median_height)


def create_translated_image(original_image_path, translated_texts, output_path="translated_image.jpg"):
    """Overlay translated text on image with white background."""
    image = Image.open(original_image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    font_size = calculate_font_size_from_texts(translated_texts)
    font = ImageFont.load_default(size = font_size)

    for item in translated_texts:
        box = item["box"]
        text = item["text"]
        x, y = box[0]  # top-left corner

        text_width = draw.textlength(text, font=font)
        text_height = font_size

        padding = 4
        draw.rectangle(
            [x - padding, y - padding, x + text_width + padding, y + text_height + padding],
            fill=(255, 255, 255)
        )
        draw.text((x, y), text, fill=(0, 0, 0), font=font)

    image.save(output_path)
    return output_path


if __name__ == "__main__":
    image_path = "docs/sample_text.png"  # Replace with your image path
    ocr_model = initialize_ocr()
    texts = read_image_text(ocr_model, image_path)

    translator = GoogleTranslator()
    translated_texts = translate_text(texts, translator, target_lang="en")

    output_image = create_translated_image(image_path, translated_texts)
    print(f"Translated image saved at: {output_image}")
 