# app.py — Poem → Picture Generator (Text + Image) using OpenAI's latest APIs
# Updated: Layout changed to show poem on the left and image on the right (side-by-side columns).

import base64
import textwrap
import streamlit as st
from openai import OpenAI, APIError

st.set_page_config(
    page_title="Poem → Picture Generator",
    page_icon="🎨",
)

st.title("✨ Poem → Picture Generator ✨")
st.caption("Type a word, get a whimsical poem and a matching illustration. Uses OpenAI Responses + Images APIs.")

api_key = st.text_input(
    "Enter your OpenAI API key",
    type="password",
    placeholder="sk-...",
    help="Create/manage keys at https://platform.openai.com/api-keys. Your key is used only for this session.",
)

seed_word = st.text_input(
    "Theme word or short phrase",
    placeholder="e.g., moonlight",
)

poem_style = st.selectbox(
    "Poem style",
    [
        "Haiku (3 lines)",
        "Rhyming couplets",
        "Short free verse",
        "Playful limerick",
        "Shakespeare-ish",
    ],
    index=2,
)

art_style = st.selectbox(
    "Illustration style",
    [
        "Black-and-White Line Art",
        "Watercolour Painting",
        "Digital Illustration",
        "Surreal Fantasy Art",
        "Vintage Ink Drawing",
        "Pop Art Style",
    ],
    index=2,
)

col1, col2 = st.columns(2)
with col1:
    text_model = st.selectbox("Text model", ["gpt-4o-mini", "gpt-4o"], index=0)
with col2:
    img_size = st.selectbox("Image size", ["1024x1024", "1536x1536"], index=0)

show_prompts = st.checkbox("Show the exact prompts sent to the models", value=False)


def build_poem_prompt(word: str, style: str) -> str:
    word = (word or "").strip() or "wonder"
    return textwrap.dedent(f"""
    You are a witty, whimsical poet. Write a short poem (3–5 lines) directly inspired by the word/phrase: "{word}".
    Requirements:
    - Tone: whimsical, imaginative, and witty.
    - Keep it vivid and concrete; lean into playful imagery.
    - Use the selected form: {style}.
    - No preface or title; output ONLY the poem lines.
    """).strip()


def art_style_instructions(style: str) -> str:
    s = style.lower()
    if "black" in s:
        return (
            "black-and-white line art, clean outlines, high contrast, no grey, no shading, no text or watermark,"
            " crisp printable lines on pure white background"
        )
    if "watercolour" in s:
        return "soft watercolour painting, dreamy textures, gentle gradients, artistic wash, no text"
    if "digital" in s:
        return "modern digital illustration, clean shapes, bold silhouettes, cohesive color palette, no text"
    if "surreal" in s:
        return "surreal fantasy art, dreamlike composition, imaginative elements, ethereal lighting, no text"
    if "vintage" in s:
        return "vintage ink drawing, hatching and stippling, classic sketchbook feel, minimal shading, no text"
    if "pop art" in s:
        return "pop art style, bold flat colors, comic-inspired shapes, playful composition, no text"
    return "artistic illustration, cohesive style, no text"


def build_image_prompt(word: str, poem: str, style: str) -> str:
    core_style = art_style_instructions(style)
    word_clean = (word or "").strip() or "wonder"
    return textwrap.dedent(f"""
    Create an illustration inspired by this poem (do not include any text in the image):
    {poem}

    Visual requirements:
    - Style: {core_style}.
    - Subject matter should reflect the poem's imagery about "{word_clean}".
    - Strong focal point; balanced composition; visually clear and printable.
    - Avoid text, watermarks, logos, letters, and numbers.

    Output: a square image that represents the poem's mood and motifs.
    """).strip()


if st.button("Generate Poem & Picture", type="primary"):
    if not api_key:
        st.error("Please enter your OpenAI API key.")
        st.stop()
    if not seed_word:
        st.error("Please enter a theme word or phrase.")
        st.stop()

    client = OpenAI(api_key=api_key)

    poem_prompt = build_poem_prompt(seed_word, poem_style)

    if show_prompts:
        with st.expander("Text model prompt"):
            st.code(poem_prompt)

    try:
        text_resp = client.responses.create(
            model=text_model,
            input=poem_prompt,
            max_output_tokens=200,
            temperature=0.9,
        )
        poem = (text_resp.output_text or "").strip()
        if not poem:
            raise APIError("Empty poem returned from model.")

        image_prompt = build_image_prompt(seed_word, poem, art_style)
        if show_prompts:
            with st.expander("Image model prompt"):
                st.code(image_prompt)

        img_resp = client.images.generate(
            model="gpt-image-1",
            prompt=image_prompt,
            size=img_size,
        )
        b64_data = img_resp.data[0].b64_json
        png_bytes = base64.b64decode(b64_data)

        # Side-by-side layout for poem (left) and image (right)
        left, right = st.columns(2)
        with left:
            st.subheader("📝 Your Poem")
            st.text(poem)
            st.download_button(
                label="Download poem (.txt)",
                data=poem.encode("utf-8"),
                file_name=f"poem_{seed_word.strip().replace(' ', '_')}.txt",
                mime="text/plain",
            )
        with right:
            st.subheader("🎨 Illustration")
            st.image(png_bytes, caption=f"{art_style} — {img_size}")
            st.download_button(
                label="Download illustration (.png)",
                data=png_bytes,
                file_name=f"illustration_{seed_word.strip().replace(' ', '_')}_{img_size}.png",
                mime="image/png",
            )

        st.success("Done! Enjoy your poem and picture.")

    except APIError as e:
        st.error(f"OpenAI API error: {e}")
    except Exception as e:
        st.error(f"Something went wrong: {e}")

st.info("Tips: Try whimsical words, switch art styles, and use 1536×1536 for sharper prints. If a size fails, try 1024×1024.")
