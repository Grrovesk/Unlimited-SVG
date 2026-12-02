
import queue
import re
import threading
import time
import traceback
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
import gradio as gr

from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer, TextStreamer


# ==================================================
# CONFIGURATION
# ==================================================

MODEL_NAME = "baidu/Unlimited-SVG"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

INPUT_SIZE = 2048

MAX_NEW_TOKENS = 30000

MODEL = None
TOKENIZER = None
GENERATION_STATE = threading.local()

RECORDING_JS = r"""
() => {
    window.startSvgRecording = () => {
        const preview = document.getElementById("svg-preview");
        const downloadArea = document.getElementById("recording-download");

        if (!preview || !downloadArea) {
            return;
        }

        if (!window.MediaRecorder || !HTMLCanvasElement.prototype.captureStream) {
            downloadArea.textContent = "Video recording is not supported by this browser.";
            return;
        }

        if (window.liveSvgRecording &&
            window.liveSvgRecording.recorder.state === "recording") {
            window.liveSvgRecording.recorder.stop();
        }

        downloadArea.textContent = "Recording the live preview...";

        const canvas = document.createElement("canvas");
        canvas.width = 1024;
        canvas.height = 1024;
        const context = canvas.getContext("2d");
        context.fillStyle = "#ffffff";
        context.fillRect(0, 0, canvas.width, canvas.height);

        const stream = canvas.captureStream(2);
        const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
            ? "video/webm;codecs=vp9"
            : "video/webm";

        let recorder;
        try {
            recorder = new MediaRecorder(stream, {
                mimeType,
                videoBitsPerSecond: 300000
            });
        } catch (error) {
            stream.getTracks().forEach(track => track.stop());
            downloadArea.textContent = `Could not start video recording: ${error.message}`;
            return;
        }

        const chunks = [];
        let revision = 0;

        const drawPreview = () => {
            const status = document.querySelector(
                "#conversion-status textarea, #conversion-status input"
            );
            if (!status || status.value === initialStatus) {
                return;
            }

            const svg = preview.querySelector("svg");
            if (!svg) {
                return;
            }

            const currentRevision = ++revision;
            const copy = svg.cloneNode(true);
            copy.setAttribute("xmlns", "http://www.w3.org/2000/svg");
            const imageUrl = URL.createObjectURL(
                new Blob([new XMLSerializer().serializeToString(copy)], {
                    type: "image/svg+xml;charset=utf-8"
                })
            );
            const image = new Image();
            image.onload = () => {
                if (currentRevision === revision) {
                    context.fillStyle = "#ffffff";
                    context.fillRect(0, 0, canvas.width, canvas.height);
                    context.drawImage(image, 0, 0, canvas.width, canvas.height);
                }
                URL.revokeObjectURL(imageUrl);
            };
            image.onerror = () => URL.revokeObjectURL(imageUrl);
            image.src = imageUrl;
        };

        const observer = new MutationObserver(drawPreview);
        observer.observe(preview, {
            childList: true,
            subtree: true,
            attributes: true
        });

        recorder.ondataavailable = event => {
            if (event.data.size > 0) {
                chunks.push(event.data);
            }
        };

        recorder.onstop = () => {
            clearInterval(statusTimer);
            observer.disconnect();
            stream.getTracks().forEach(track => track.stop());

            if (chunks.length === 0) {
                downloadArea.textContent = "No video frames were recorded.";
                return;
            }

            const video = new Blob(chunks, { type: recorder.mimeType || "video/webm" });
            const url = URL.createObjectURL(video);
            const link = document.createElement("a");
            const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
            link.href = url;
            link.download = `unlimited-svg-making-${timestamp}.webm`;
            link.textContent = `Download making video (${(video.size / 1048576).toFixed(1)} MB)`;
            downloadArea.replaceChildren(link);
        };

        const statusElement = document.querySelector(
            "#conversion-status textarea, #conversion-status input"
        );
        const initialStatus = statusElement ? statusElement.value : "";
        const statusTimer = setInterval(() => {
            const status = document.querySelector(
                "#conversion-status textarea, #conversion-status input"
            );
            if (status && status.value !== initialStatus &&
                /conversion completed|conversion failed/i.test(status.value)) {
                setTimeout(() => {
                    if (recorder.state === "recording") {
                        recorder.stop();
                    }
                }, 1000);
            }
        }, 500);

        window.liveSvgRecording = { recorder, observer, stream };
        recorder.start(1000);
        drawPreview();
    };
}
"""

RECORDING_START_JS = (
    "(image) => { "
    "if (image && typeof window.startSvgRecording === 'function') "
    "window.startSvgRecording(); "
    "return image; "
    "}"
)


# ==================================================
# IMAGE PREPARATION
# ==================================================

def flatten_alpha(image):
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")

    rgba = image.convert("RGBA")

    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))

    return white


def prepare_image(image_path, output_path):

    with Image.open(image_path) as image:

        image = ImageOps.exif_transpose(image)
        image = flatten_alpha(image)

        image = ImageOps.pad(
            image,
            (INPUT_SIZE, INPUT_SIZE),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127)
        )

        image.save(output_path)


# ==================================================
# GPU INFORMATION
# ==================================================

def gpu_information():

    if not torch.cuda.is_available():
        return "CUDA unavailable"

    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3

    free, total = torch.cuda.mem_get_info()

    return (
        f"Allocated: {allocated:.2f} GB | "
        f"Reserved: {reserved:.2f} GB | "
        f"Free: {free / 1024**3:.2f} GB | "
        f"Total: {total / 1024**3:.2f} GB"
    )


# ==================================================
# MODEL LOADING
# ==================================================

def load_model():

    global MODEL, TOKENIZER

    if MODEL is not None:
        return

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Check your NVIDIA driver."
        )

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "Your GPU does not report BF16 support."
        )

    print("=" * 55, flush=True)
    print("DOWNLOADING / CHECKING MODEL", flush=True)

    model_path = snapshot_download(MODEL_NAME)

    print("Loading tokenizer...", flush=True)

    TOKENIZER = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    options = {
        "low_cpu_mem_usage": True
    }

    weights = list(
        Path(model_path).glob("model*.safetensors")
    )

    if len(weights) == 1:

        with safe_open(
            weights[0],
            framework="pt",
            device="cpu"
        ) as shard:

            metadata = shard.metadata()

        if metadata is None:

            print(
                "Safetensors metadata missing. "
                "Using explicit state dictionary.",
                flush=True
            )

            options = {
                "low_cpu_mem_usage": False,
                "state_dict": load_file(weights[0])
            }

    print("Loading Unlimited-SVG onto GPU...", flush=True)

    MODEL = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        **options
    ).eval().cuda()

    # ----------------------------------------------
    # GENERATION WRAPPER
    # ----------------------------------------------

    original_generate = MODEL.generate

    class QueueTextStreamer(TextStreamer):

        def __init__(self, output_queue):
            super().__init__(
                TOKENIZER,
                skip_prompt=True,
                skip_special_tokens=True
            )
            self.output_queue = output_queue

        def on_finalized_text(self, text, stream_end=False):
            if text:
                self.output_queue.put(text)

    def generate(*args, **kwargs):

        kwargs.pop("temperature", None)

        output_queue = getattr(GENERATION_STATE, "output_queue", None)
        if output_queue is not None and "streamer" not in kwargs:
            kwargs["streamer"] = QueueTextStreamer(output_queue)

        kwargs.update(
            max_new_tokens=MAX_NEW_TOKENS,
            no_repeat_ngram_size=0,
            do_sample=False,
            repetition_penalty=1
        )

        print("\n" + "=" * 55, flush=True)
        print("GENERATION STARTED", flush=True)
        print(
            "MAX NEW TOKENS:",
            kwargs.get("max_new_tokens"),
            flush=True
        )

        if args and hasattr(args[0], "shape"):
            print(
                "INPUT SHAPE:",
                args[0].shape,
                flush=True
            )

        print("GPU:", gpu_information(), flush=True)

        start = time.time()

        result = original_generate(
            *args,
            **kwargs
        )

        elapsed = time.time() - start

        print("\nGENERATION FINISHED", flush=True)
        print(
            "GENERATION TIME:",
            round(elapsed, 2),
            "seconds",
            flush=True
        )

        print("GPU:", gpu_information(), flush=True)
        print("=" * 55, flush=True)

        return result

    MODEL.generate = generate

    print("\nUnlimited-SVG loaded successfully!", flush=True)
    print("GPU:", gpu_information(), flush=True)
    print("=" * 55, flush=True)


# ==================================================
# SVG EXTRACTION AND VALIDATION
# ==================================================

def extract_svg(raw):

    if not raw:
        raise RuntimeError("Model returned an empty response.")

    match = re.search(
        r"<svg\b.*?</svg>",
        raw,
        re.DOTALL | re.IGNORECASE
    )

    if match is None:
        raise RuntimeError(
            "No complete SVG element was found. "
            "Check the raw output download."
        )

    svg = match.group()

    root = ElementTree.fromstring(svg)

    if root.tag.split("}")[-1].lower() != "svg":
        raise RuntimeError("Generated XML is not an SVG document.")

    return svg


def complete_svg_prefix(raw):

    match = re.search(r"<svg\b", raw, re.IGNORECASE)
    if match is None:
        return None

    source = raw[match.start():]
    complete_svg = re.search(r"</svg\s*>", source, re.IGNORECASE)
    if complete_svg is not None:
        source = source[:complete_svg.end()]

    stack = []
    position = 0
    last_complete = 0

    while True:
        start = source.find("<", position)
        if start < 0:
            break

        if source.startswith("<!--", start):
            end = source.find("-->", start + 4)
            if end < 0:
                break
            last_complete = end + 3
            position = last_complete
            continue

        if source.startswith("<![CDATA[", start):
            end = source.find("]]>", start + 9)
            if end < 0:
                break
            last_complete = end + 3
            position = last_complete
            continue

        quote = None
        end = start + 1
        while end < len(source):
            character = source[end]
            if quote is not None:
                if character == quote:
                    quote = None
            elif character in ("'", '"'):
                quote = character
            elif character == ">":
                break
            end += 1

        if end == len(source):
            break

        tag = source[start:end + 1]
        tag_match = re.match(r"<\s*(/?)\s*([A-Za-z_][\w:.-]*)", tag)
        if tag_match is not None:
            closing, name = tag_match.groups()
            if closing:
                if name in stack:
                    stack = stack[:len(stack) - stack[::-1].index(name) - 1]
            elif not re.search(r"/\s*>$", tag):
                stack.append(name)

        last_complete = end + 1
        position = last_complete

    if last_complete == 0:
        return None

    prefix = source[:last_complete]
    prefix += "".join(f"</{name}>" for name in reversed(stack))

    try:
        root = ElementTree.fromstring(prefix)
    except ElementTree.ParseError:
        return None

    if root.tag.split("}")[-1].lower() != "svg":
        return None

    return prefix


def preview_html(svg):

    return f"""
    <div style="
        background:#e9e9e9;
        padding:12px;
        border-radius:12px;
        overflow:auto;
        text-align:center;
        min-height:300px;
    ">
        <div class="svg-preview-frame" style="
            background:white;
            display:flex;
            align-items:center;
            justify-content:center;
            width:100%;
            max-width:420px;
            height:420px;
            margin:0 auto;
            padding:8px;
            box-sizing:border-box;
            border-radius:8px;
            overflow:hidden;
        ">
            <style>
                .svg-preview-frame > svg {{
                    display:block;
                    width:auto !important;
                    height:auto !important;
                    max-width:100% !important;
                    max-height:100% !important;
                }}
            </style>
            {svg}
        </div>
    </div>
    """


# ==================================================
# IMAGE TO SVG
# ==================================================

def convert_image(image_path, progress=gr.Progress()):

    job_id = uuid.uuid4().hex[:10]

    svg_path = OUTPUT_DIR / f"unlimited_svg_{job_id}.svg"
    txt_path = OUTPUT_DIR / f"unlimited_svg_{job_id}.txt"
    live_preview = preview_html("<div>Preparing image...</div>")
    streamed_raw = ""

    try:

        if not image_path:
            raise RuntimeError("Please upload an image first.")

        if MODEL is None:
            raise RuntimeError("Model is not loaded.")

        print("\n" + "=" * 55, flush=True)
        print("NEW CONVERSION", flush=True)
        print("INPUT:", image_path, flush=True)

        yield (
            live_preview,
            None,
            None,
            "",
            "Preparing image..."
        )

        progress(0.1, desc="Preparing image...")

        with TemporaryDirectory() as directory:

            prepared = Path(directory) / "input.png"

            prepare_image(
                image_path,
                prepared
            )

            progress(0.2, desc="Generating SVG...")

            print("Prepared image:", prepared, flush=True)
            print("Starting MODEL.infer()...", flush=True)

            start = time.time()
            updates = queue.Queue()
            inference_result = {}

            def run_inference():
                GENERATION_STATE.output_queue = updates
                try:
                    with torch.inference_mode():
                        inference_result["raw"] = MODEL.infer(
                            TOKENIZER,
                            prompt="<image> SVG:",
                            image_file=str(prepared),
                            output_path=directory,
                            base_size=INPUT_SIZE,
                            image_size=INPUT_SIZE,
                            crop_mode=False,
                            eval_mode=True
                        )
                except Exception as error:
                    inference_result["error"] = error
                finally:
                    GENERATION_STATE.output_queue = None
                    updates.put(None)

            worker = threading.Thread(target=run_inference, daemon=True)
            worker.start()

            streamed_parts = []
            live_preview = preview_html("<div>Waiting for SVG output...</div>")
            last_update = time.monotonic()

            try:
                while True:
                    try:
                        chunk = updates.get(timeout=0.25)
                    except queue.Empty:
                        if not worker.is_alive():
                            break
                        continue

                    if chunk is None:
                        break

                    streamed_parts.append(chunk)
                    now = time.monotonic()
                    if now - last_update < 0.5:
                        continue

                    streamed_raw = "".join(streamed_parts)
                    partial_svg = complete_svg_prefix(streamed_raw)
                    if partial_svg is not None:
                        live_preview = preview_html(partial_svg)

                    yield (
                        live_preview,
                        None,
                        None,
                        streamed_raw,
                        f"Generating SVG... {len(streamed_raw):,} characters received."
                    )
                    last_update = now
            finally:
                worker.join()

            if "error" in inference_result:
                raise inference_result["error"]

            raw = inference_result.get("raw")

            elapsed = time.time() - start

            print(
                "MODEL.infer() returned after",
                round(elapsed, 2),
                "seconds",
                flush=True
            )

            progress(0.8, desc="Saving raw model output...")

            if not isinstance(raw, str):
                raw = str(raw)

            if not streamed_parts:
                streamed_parts.append(raw)

            txt_path.write_text(
                raw,
                encoding="utf-8"
            )

        progress(0.9, desc="Validating SVG...")

        svg = extract_svg(raw)

        svg_path.write_text(
            svg,
            encoding="utf-8"
        )

        preview = preview_html(svg)

        progress(1.0, desc="Completed!")

        print("SVG successfully saved:", svg_path, flush=True)
        print("GPU:", gpu_information(), flush=True)

        yield (
            preview,
            str(svg_path),
            str(txt_path),
            raw,
            "Conversion completed successfully."
        )

    except Exception as error:

        traceback.print_exc()

        if torch.cuda.is_available():
            print("GPU:", gpu_information(), flush=True)

        yield (
            live_preview,
            None,
            None,
            streamed_raw,
            f"Conversion failed ({job_id}): {error}"
        )

        raise gr.Error(
            f"Conversion failed: {error}"
        )


# ==================================================
# GRADIO INTERFACE
# ==================================================

with gr.Blocks(
    title="Unlimited-SVG | AI Image to Vector"
) as demo:

    gr.Markdown(
        """
        # Unlimited-SVG

        ### Convert images into editable SVG graphics

        Powered by Baidu Unlimited-SVG.

        - Local GPU inference
        - No API key required
        - Live SVG preview while generating
        - Download SVG and raw model output
        """
    )

    with gr.Row():

        with gr.Column(scale=1):

            input_image = gr.Image(
                label="Upload Image",
                type="filepath",
                height=400
            )

            convert_button = gr.Button(
                "Convert Image to SVG",
                variant="primary",
                size="lg"
            )

            status = gr.Textbox(
                label="Status",
                value="Model ready",
                interactive=False,
                elem_id="conversion-status"
            )

            gr.Markdown(
                f"""
                **Model:** {MODEL_NAME}

                **Input resolution:** {INPUT_SIZE} × {INPUT_SIZE}

                **Maximum new tokens:** {MAX_NEW_TOKENS}
                """
            )

        with gr.Column(scale=1):

            svg_preview = gr.HTML(
                label="SVG Preview",
                elem_id="svg-preview"
            )

            svg_download = gr.File(
                label="Download SVG"
            )

            raw_download = gr.File(
                label="Download Raw Model Output"
            )

            gr.Markdown("### Making video")

            recording_download = gr.HTML(
                "A WebM download link will appear here when conversion finishes.",
                elem_id="recording-download"
            )

    with gr.Accordion(
        "Live SVG Output",
        open=True
    ):

        raw_text = gr.Textbox(
            label="SVG source as it is generated",
            lines=15
        )

    convert_button.click(
        fn=convert_image,
        inputs=[input_image],
        outputs=[
            svg_preview,
            svg_download,
            raw_download,
            raw_text,
            status
        ],
        show_progress="full",
        js=RECORDING_START_JS
    )

    gr.Markdown(
        """
        ---
        **Unlimited-SVG** | Local AI image-to-vector conversion
        """
    )


# ==================================================
# START APPLICATION
# ==================================================

if __name__ == "__main__":

    print("=" * 55)
    print("Unlimited-SVG Gradio WebUI")
    print("=" * 55)

    load_model()

    demo.queue().launch(
        theme=gr.themes.Soft(),
        js=RECORDING_JS,
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True
    )
