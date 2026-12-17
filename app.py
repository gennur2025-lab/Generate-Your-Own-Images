"""Streamlit web application for generating AI images with Dreamlike Diffusion 1.0."""

import io
import torch
import streamlit as st
from diffusers import StableDiffusionPipeline

MODEL_ID = "dreamlike-art/dreamlike-diffusion-1.0"
DEFAULT_PROMPT = "a futuristic city with flying cars, highly detailed, artstation"


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    """Detect whether CUDA is available and return the corresponding device and dtype."""
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


@st.cache_resource(show_spinner="Loading Dreamlike Diffusion 1.0 model...")
def load_pipeline() -> tuple[StableDiffusionPipeline, str]:
    """Load and cache the Stable Diffusion pipeline once across sessions."""
    device, dtype = get_device_and_dtype()
    pipeline = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    pipeline = pipeline.to(device)
    # Reduce peak memory usage in constrained environments such as Cloud Run.
    pipeline.enable_attention_slicing()
    return pipeline, device


def image_to_png_bytes(image) -> bytes:
    """Serialize a PIL image into PNG bytes for download."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="Dreamlike Diffusion 1.0 Image Generator",
        page_icon="🎨",
        layout="centered",
    )

    st.title("Dreamlike Diffusion 1.0")
    st.write(
        "Generate high-detail AI artwork from text prompts using the "
        "`dreamlike-art/dreamlike-diffusion-1.0` Stable Diffusion model."
    )

    device, dtype = get_device_and_dtype()
    dtype_label = "float16" if dtype == torch.float16 else "float32"
    st.caption(f"Compute device: `{device.upper()}` (`{dtype_label}`)")

    prompt = st.text_input(
        "Image Prompt",
        value=DEFAULT_PROMPT,
        placeholder="Describe the image you want to generate...",
    )

    if st.button("Generate Image", type="primary"):
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            st.warning("Please enter a prompt before generating an image.")
        else:
            try:
                pipeline, active_device = load_pipeline()
                spinner_text = (
                    "Generating image on GPU..."
                    if active_device == "cuda"
                    else "Generating image on CPU (this may take a few minutes)..."
                )
                with st.spinner(spinner_text):
                    with torch.inference_mode():
                        output = pipeline(cleaned_prompt)
                    generated_image = output.images[0]

                st.session_state["generated_image"] = generated_image
                st.session_state["generated_prompt"] = cleaned_prompt
            except Exception as exc:
                st.error(f"Failed to generate image: {exc}")

    if "generated_image" in st.session_state:
        generated_image = st.session_state["generated_image"]
        generated_prompt = st.session_state.get("generated_prompt", "")

        st.image(generated_image, caption=generated_prompt)
        st.download_button(
            label="Download Image",
            data=image_to_png_bytes(generated_image),
            file_name="dreamlike_generated_image.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()
