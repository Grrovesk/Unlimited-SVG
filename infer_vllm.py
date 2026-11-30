import base64
import io
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

from openai import OpenAI
from PIL import Image, ImageOps


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


buffer = io.BytesIO()
with Image.open(sys.argv[1]) as image:
    ImageOps.pad(
        flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
        method=Image.Resampling.BICUBIC, color=(127, 127, 127),
    ).save(buffer, format="PNG")
url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
client = OpenAI(base_url="http://127.0.0.1:10000/v1", api_key="EMPTY", timeout=6000)
raw_path = Path("output-vllm.txt")
with client.chat.completions.create(
    model="Unlimited-SVG",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "<image> SVG:"},
    ]}],
    temperature=0, top_p=1, max_tokens=30000, stream=True,
    extra_body={"top_k": 0, "repetition_penalty": 1},
) as stream, raw_path.open("w", encoding="utf-8") as output:
    for chunk in stream:
        if chunk.choices:
            output.write(chunk.choices[0].delta.content or "")

match = re.search(r"<svg\b.*?</svg>", raw_path.read_text(encoding="utf-8"), re.DOTALL)
if match is None:
    raise RuntimeError("Incomplete SVG. See output-vllm.txt.")
svg = match.group()
ElementTree.fromstring(svg)
Path("output-vllm.svg").write_text(svg, encoding="utf-8")
