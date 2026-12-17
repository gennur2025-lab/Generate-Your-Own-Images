"""Production-ready Streamlit AI Image Studio powered by Dreamlike Diffusion 1.0."""

from __future__ import annotations

import copy
from datetime import datetime
import inspect
import io
import json
import os
import random
import time

from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    PNDMScheduler,
    StableDiffusionPipeline,
)
import streamlit as st
import torch

MODEL_ID = "dreamlike-art/dreamlike-diffusion-1.0"
DEFAULT_PROMPT = "a futuristic city with flying cars, highly detailed, artstation"
DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, lowres, distorted, deformed, watermark, text, signature, ugly"
)

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "Square (512 x 512)": (512, 512),
    "Landscape (768 x 512)": (768, 512),
    "Portrait (512 x 768)": (512, 768),
    "Balanced HD (640 x 640)": (640, 640),
}

STYLE_PRESETS: dict[str, str] = {
    "None (Raw Prompt)": "",
    "Cinematic": "cinematic lighting, dramatic atmosphere, ultra detailed, 8k",
    "Digital Concept Art": "digital painting, artstation, sharp focus, intricate details",
    "Photorealistic": "photorealistic, natural lighting, 35mm lens, shallow depth of field",
    "Fantasy Illustration": "fantasy art, ethereal lighting, vibrant colors, masterpiece",
    "Cyberpunk": "cyberpunk aesthetic, neon reflections, volumetric fog, futuristic",
}

EXAMPLE_PROMPTS: list[tuple[str, str]] = [
    (
        "Futuristic City",
        "a futuristic city with flying cars, highly detailed, artstation",
    ),
    (
        "Enchanted Forest",
        "bioluminescent enchanted forest at twilight, glowing mushrooms, volumetric mist, fantasy art",
    ),
    (
        "Astronaut Oasis",
        "an astronaut standing in a serene desert oasis under two moons, cinematic lighting, ultra detailed",
    ),
    (
        "Cozy Workshop",
        "isometric steampunk clockmaker workshop filled with brass gears and warm lantern light, detailed",
    ),
]

SCHEDULER_OPTIONS: dict[str, str] = {
    "DPM++ 2M Karras (Fast & Sharp)": "dpm",
    "Euler Ancestral (Creative)": "euler_a",
    "DDIM (Balanced)": "ddim",
    "Default (PNDM)": "pndm",
}

MAX_HISTORY_ITEMS = 8


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    """Detect CUDA availability and return the appropriate device and precision."""
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


@st.cache_resource(show_spinner="Loading Dreamlike Diffusion 1.0 model weights...")
def load_pipeline() -> tuple[StableDiffusionPipeline, str, dict]:
    """Load and cache the Stable Diffusion pipeline once across sessions."""
    device, dtype = get_device_and_dtype()
    hf_token = os.getenv("HF_TOKEN") or None

    load_kwargs: dict = {
        "torch_dtype": dtype,
        "use_safetensors": True,
    }
    if hf_token:
        load_kwargs["token"] = hf_token

    pipeline = StableDiffusionPipeline.from_pretrained(MODEL_ID, **load_kwargs)
    pipeline = pipeline.to(device)
    pipeline.enable_attention_slicing()

    # Keep a clean copy of the base scheduler config for stateless switching.
    base_scheduler_config = copy.deepcopy(pipeline.scheduler.config)
    return pipeline, device, base_scheduler_config


def configure_scheduler(
    pipeline: StableDiffusionPipeline,
    base_config: dict,
    scheduler_key: str,
) -> None:
    """Apply the selected noise scheduler without mutating cached base config."""
    if scheduler_key == "dpm":
        pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
            base_config, use_karras_sigmas=True
        )
    elif scheduler_key == "euler_a":
        pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(base_config)
    elif scheduler_key == "ddim":
        pipeline.scheduler = DDIMScheduler.from_config(base_config)
    else:
        pipeline.scheduler = PNDMScheduler.from_config(base_config)


def build_final_prompt(user_prompt: str, style_label: str) -> str:
    """Combine the user's prompt with an optional style modifier."""
    suffix = STYLE_PRESETS.get(style_label, "").strip()
    if not suffix:
        return user_prompt
    return f"{user_prompt}, {suffix}"


def image_to_png_bytes(image) -> bytes:
    """Serialize a PIL image to PNG bytes."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults = {
        "prompt_input": DEFAULT_PROMPT,
        "negative_prompt_input": DEFAULT_NEGATIVE_PROMPT,
        "history": [],
        "selected_history_idx": 0,
        "use_random_seed": True,
        "seed_input": 42,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_example_prompt(prompt_text: str) -> None:
    """Populate the prompt input from a quick preset chip."""
    st.session_state["prompt_input"] = prompt_text


def reuse_history_settings(item: dict) -> None:
    """Load prompt, negative prompt, and seed from a previous generation."""
    st.session_state["prompt_input"] = item["raw_prompt"]
    st.session_state["negative_prompt_input"] = item["negative_prompt"]
    st.session_state["use_random_seed"] = False
    st.session_state["seed_input"] = item["seed"]


def select_history_item(index: int) -> None:
    """Switch the active preview to a selected gallery item."""
    st.session_state["selected_history_idx"] = index


def clear_history() -> None:
    """Clear generated image history for the current session."""
    st.session_state["history"] = []
    st.session_state["selected_history_idx"] = 0


def inject_custom_css() -> None:
    """Apply clean, modern studio styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(109, 40, 217, 0.18), rgba(14, 165, 233, 0.12));
            border: 1px solid rgba(139, 92, 246, 0.28);
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .hero-title {
            font-size: 1.9rem;
            font-weight: 700;
            margin: 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            margin: 0.4rem 0 0.75rem 0;
            opacity: 0.88;
            font-size: 0.98rem;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .studio-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.14);
        }
        .placeholder-box {
            border: 1.5px dashed rgba(148, 163, 184, 0.35);
            border-radius: 16px;
            padding: 3rem 1.5rem;
            text-align: center;
            background: rgba(15, 23, 42, 0.25);
        }
        .meta-pill {
            display: inline-block;
            padding: 0.2rem 0.55rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
            border-radius: 8px;
            font-size: 0.78rem;
            background: rgba(148, 163, 184, 0.14);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(device: str, dtype: torch.dtype) -> None:
    """Render the top studio banner with model and hardware badges."""
    dtype_label = "float16" if dtype == torch.float16 else "float32"
    device_badge = (
        f"GPU · CUDA ({dtype_label})"
        if device == "cuda"
        else f"CPU Mode ({dtype_label})"
    )
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">Dreamlike Diffusion Studio</div>
            <p class="hero-subtitle">
                Enter any prompt to generate rich AI artwork using
                <code>{MODEL_ID}</code>.
            </p>
            <div class="badge-row">
                <span class="studio-badge">{device_badge}</span>
                <span class="studio-badge">Safetensors</span>
                <span class="studio-badge">PNG Export</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(device: str) -> dict:
    """Render generation controls in the sidebar and return selected parameters."""
    with st.sidebar:
        st.header("Generation Settings")

        aspect_label = st.selectbox(
            "Image Size",
            options=list(ASPECT_RATIOS.keys()),
            index=0,
            help="512x512 is fastest on CPU; 768x512 or 512x768 work great on GPU.",
        )
        width, height = ASPECT_RATIOS[aspect_label]

        default_steps = 25 if device == "cuda" else 20
        steps = st.slider(
            "Inference Steps",
            min_value=10,
            max_value=50,
            value=default_steps,
            step=1,
            help="More steps add detail but take longer, especially on CPU.",
        )

        guidance_scale = st.slider(
            "Guidance Scale (CFG)",
            min_value=1.0,
            max_value=15.0,
            value=7.5,
            step=0.5,
            help="Higher values follow your prompt more strictly.",
        )

        scheduler_label = st.selectbox(
            "Sampler / Scheduler",
            options=list(SCHEDULER_OPTIONS.keys()),
            index=0,
        )

        st.divider()
        st.subheader("Reproducibility")
        use_random_seed = st.toggle(
            "Random Seed",
            key="use_random_seed",
            help="Disable to lock a seed and reproduce variations.",
        )
        seed_value = st.number_input(
            "Seed",
            min_value=0,
            max_value=2_147_483_647,
            step=1,
            key="seed_input",
            disabled=use_random_seed,
        )

        st.divider()
        if device == "cpu":
            st.info(
                "Running on **CPU**. Generation can take 1–4 minutes per image. "
                "Keep size at `512x512` and steps around `15–20` for faster results."
            )
        else:
            st.success("NVIDIA **CUDA GPU** detected. Expect fast generation.")

        if st.session_state["history"]:
            st.button(
                "Clear Session Gallery",
                on_click=clear_history,
                use_container_width=True,
            )

    return {
        "width": width,
        "height": height,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "scheduler_label": scheduler_label,
        "scheduler_key": SCHEDULER_OPTIONS[scheduler_label],
        "use_random_seed": use_random_seed,
        "seed_value": int(seed_value),
    }


def generate_image(
    prompt: str,
    negative_prompt: str,
    settings: dict,
    progress_slot,
) -> dict:
    """Run Stable Diffusion inference and return the generated image and metadata."""
    pipeline, active_device, base_config = load_pipeline()
    configure_scheduler(pipeline, base_config, settings["scheduler_key"])

    seed = (
        random.randint(0, 2_147_483_647)
        if settings["use_random_seed"]
        else settings["seed_value"]
    )
    generator = torch.Generator(device=active_device).manual_seed(seed)

    total_steps = settings["steps"]
    progress_bar = progress_slot.progress(0.0, text="Starting diffusion pipeline...")

    call_kwargs: dict = {
        "prompt": prompt,
        "negative_prompt": negative_prompt or None,
        "num_inference_steps": total_steps,
        "guidance_scale": settings["guidance_scale"],
        "width": settings["width"],
        "height": settings["height"],
        "generator": generator,
    }

    # Use live step callbacks when supported by the installed diffusers version.
    sig_params = inspect.signature(pipeline.__call__).parameters
    if "callback_on_step_end" in sig_params:

        def on_step_end(_pipe, step_index: int, _timestep, callback_kwargs: dict):
            completed = step_index + 1
            fraction = min(completed / total_steps, 1.0)
            progress_bar.progress(
                fraction,
                text=f"Generating image: step {completed} of {total_steps}...",
            )
            return callback_kwargs

        call_kwargs["callback_on_step_end"] = on_step_end

    start_time = time.perf_counter()
    with torch.inference_mode():
        output = pipeline(**call_kwargs)
    elapsed = time.perf_counter() - start_time

    progress_bar.progress(1.0, text="Finalizing image...")
    image = output.images[0]

    return {
        "image": image,
        "final_prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": seed,
        "steps": total_steps,
        "guidance": settings["guidance_scale"],
        "width": settings["width"],
        "height": settings["height"],
        "scheduler": settings["scheduler_label"],
        "device": active_device,
        "duration_sec": round(elapsed, 2),
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }


def render_output_panel(active_item: dict | None) -> None:
    """Render the active generated image, metadata, download options, and gallery."""
    if active_item is None:
        st.markdown(
            """
            <div class="placeholder-box">
                <h3>Your artwork will appear here</h3>
                <p style="opacity: 0.8; max-width: 420px; margin: 0.5rem auto 0 auto;">
                    Enter a prompt on the left, choose an optional style preset,
                    and click <strong>Generate Image</strong> to create your image.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.image(
        active_item["image"],
        caption=active_item["raw_prompt"],
        use_container_width=True,
    )

    st.markdown(
        (
            f'<span class="meta-pill">Size: {active_item["width"]}x{active_item["height"]}</span>'
            f'<span class="meta-pill">Steps: {active_item["steps"]}</span>'
            f'<span class="meta-pill">CFG: {active_item["guidance"]}</span>'
            f'<span class="meta-pill">Seed: {active_item["seed"]}</span>'
            f'<span class="meta-pill">Time: {active_item["duration_sec"]}s</span>'
        ),
        unsafe_allow_html=True,
    )

    dl_col1, dl_col2, dl_col3 = st.columns(3)
    with dl_col1:
        st.download_button(
            label="Download PNG",
            data=image_to_png_bytes(active_item["image"]),
            file_name=f"dreamlike_{active_item['seed']}.png",
            mime="image/png",
            use_container_width=True,
        )
    with dl_col2:
        metadata_payload = {
            "model": MODEL_ID,
            "prompt": active_item["final_prompt"],
            "negative_prompt": active_item["negative_prompt"],
            "seed": active_item["seed"],
            "steps": active_item["steps"],
            "guidance_scale": active_item["guidance"],
            "width": active_item["width"],
            "height": active_item["height"],
            "scheduler": active_item["scheduler"],
            "duration_sec": active_item["duration_sec"],
        }
        st.download_button(
            label="Download Metadata",
            data=json.dumps(metadata_payload, indent=2),
            file_name=f"dreamlike_{active_item['seed']}.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl_col3:
        st.button(
            "Reuse Prompt & Seed",
            on_click=reuse_history_settings,
            args=(active_item,),
            use_container_width=True,
        )

    with st.expander("View Full Prompt Details"):
        st.markdown("**Effective Prompt:**")
        st.code(active_item["final_prompt"], language=None)
        if active_item["negative_prompt"]:
            st.markdown("**Negative Prompt:**")
            st.code(active_item["negative_prompt"], language=None)


def render_gallery() -> None:
    """Render recent session generations below the main workspace."""
    history: list[dict] = st.session_state["history"]
    if len(history) <= 1:
        return

    st.divider()
    st.subheader(f"Recent Creations ({len(history)})")
    cols = st.columns(4)
    for idx, item in enumerate(history):
        with cols[idx % 4]:
            st.image(item["image"], use_container_width=True)
            label = f"View #{idx + 1} · {item['seed']}"
            st.button(
                label,
                key=f"history_btn_{idx}",
                on_click=select_history_item,
                args=(idx,),
                use_container_width=True,
            )


def main() -> None:
    st.set_page_config(
        page_title="Dreamlike Diffusion Studio",
        page_icon="🎨",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    inject_custom_css()

    device, dtype = get_device_and_dtype()
    render_header(device, dtype)
    settings = render_sidebar(device)

    left_col, right_col = st.columns([1.0, 1.15], gap="large")

    with left_col:
        st.subheader("Prompt Studio")

        st.caption("Try an example prompt:")
        preset_cols = st.columns(len(EXAMPLE_PROMPTS))
        for col, (label, example_text) in zip(preset_cols, EXAMPLE_PROMPTS):
            with col:
                st.button(
                    label,
                    key=f"preset_{label}",
                    on_click=apply_example_prompt,
                    args=(example_text,),
                    use_container_width=True,
                )

        prompt_text = st.text_area(
            "Describe your image",
            key="prompt_input",
            height=130,
            placeholder="Describe what you want to see (subject, style, lighting, details)...",
        )

        style_choice = st.selectbox(
            "Style Enhancer",
            options=list(STYLE_PRESETS.keys()),
            index=0,
            help="Automatically appends curated style keywords to your prompt.",
        )

        with st.expander("Negative Prompt (What to Avoid)", expanded=False):
            negative_prompt_text = st.text_area(
                "Negative prompt",
                key="negative_prompt_input",
                height=80,
                label_visibility="collapsed",
                placeholder="Elements to exclude from the generated image...",
            )

        generate_clicked = st.button(
            "Generate Image",
            type="primary",
            use_container_width=True,
        )
        progress_slot = st.empty()

    if generate_clicked:
        cleaned_prompt = prompt_text.strip()
        if not cleaned_prompt:
            with left_col:
                st.warning("Please enter a prompt before generating an image.")
        else:
            effective_prompt = build_final_prompt(cleaned_prompt, style_choice)
            cleaned_negative = negative_prompt_text.strip()
            spinner_msg = (
                "Generating image on GPU..."
                if device == "cuda"
                else "Generating image on CPU (this may take a few minutes)..."
            )
            try:
                with right_col:
                    with st.spinner(spinner_msg):
                        result = generate_image(
                            prompt=effective_prompt,
                            negative_prompt=cleaned_negative,
                            settings=settings,
                            progress_slot=progress_slot,
                        )
                result["raw_prompt"] = cleaned_prompt
                st.session_state["history"].insert(0, result)
                st.session_state["history"] = st.session_state["history"][
                    :MAX_HISTORY_ITEMS
                ]
                st.session_state["selected_history_idx"] = 0
                progress_slot.empty()
            except Exception as exc:
                progress_slot.empty()
                with left_col:
                    st.error(f"Failed to generate image: {exc}")

    with right_col:
        st.subheader("Generated Output")
        history = st.session_state["history"]
        selected_idx = st.session_state.get("selected_history_idx", 0)
        active_item = (
            history[selected_idx] if history and 0 <= selected_idx < len(history) else None
        )
        render_output_panel(active_item)

    render_gallery()


if __name__ == "__main__":
    main()
