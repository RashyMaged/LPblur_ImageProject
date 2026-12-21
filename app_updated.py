from pathlib import Path
import io

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import wiener
from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity,
)

st.set_page_config(
    page_title="License Plate Image Enhancement",
    page_icon="🚘",
    layout="wide",
)

# -----------------------------
# Image enhancement techniques
# -----------------------------
def to_grayscale(image_bytes):
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("The uploaded file could not be read as an image.")
    return image


def histogram_equalization(image):
    return cv2.equalizeHist(image)


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=tile_grid_size,
    )
    return clahe.apply(image)


def gamma_correction(image, gamma=0.7):
    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero.")
    normalized = image.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    return np.uint8(np.clip(corrected * 255.0, 0, 255))


def unsharp_masking(image, sigma=1.0, strength=1.5):
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=float(sigma))
    sharpened = cv2.addWeighted(
        image, 1.0 + float(strength),
        blurred, -float(strength),
        0,
    )
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def gaussian_filtering(image, kernel_size=3, sigma=0.5):
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Gaussian kernel size must be an odd number of at least 3.")
    if sigma <= 0:
        raise ValueError("Gaussian sigma must be greater than zero.")
    return cv2.GaussianBlur(
        image,
        (int(kernel_size), int(kernel_size)),
        sigmaX=float(sigma),
    )


def median_filtering(image, kernel_size=3):
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Median kernel size must be an odd number of at least 3.")
    return cv2.medianBlur(image, int(kernel_size))


def wiener_filtering(image, window_size=5):
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("Wiener window size must be an odd number of at least 3.")
    filtered = wiener(
        image.astype(np.float32),
        mysize=(int(window_size), int(window_size)),
    )
    return np.uint8(np.clip(filtered, 0, 255))


def enhance_image(image, settings):
    return {
        "Histogram Equalization": histogram_equalization(image),
        "CLAHE": apply_clahe(image, clip_limit=settings["clahe_clip"]),
        "Gamma Correction": gamma_correction(image, gamma=settings["gamma"]),
        "Unsharp Masking": unsharp_masking(
            image,
            sigma=settings["unsharp_sigma"],
            strength=settings["unsharp_strength"],
        ),
        "Wiener Filtering": wiener_filtering(
            image,
            window_size=settings["wiener_window"],
        ),
        "Gaussian Filtering": gaussian_filtering(
            image,
            kernel_size=settings["gaussian_kernel"],
            sigma=settings["gaussian_sigma"],
        ),
        "Median Filtering": median_filtering(
            image,
            kernel_size=settings["median_kernel"],
        ),
    }


def calculate_metrics(reference, candidate):
    if reference.shape != candidate.shape:
        candidate = cv2.resize(
            candidate,
            (reference.shape[1], reference.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    return {
        "MSE": mean_squared_error(reference, candidate),
        "PSNR": peak_signal_noise_ratio(reference, candidate, data_range=255),
        "SSIM": structural_similarity(reference, candidate, data_range=255),
    }


def image_download_bytes(image):
    success, encoded = cv2.imencode(".png", image)
    return encoded.tobytes() if success else None


# -----------------------------
# User interface
# -----------------------------
st.title("🚘 License Plate Image Enhancement")
st.write(
    "Upload a blurred license plate image, apply seven classical grayscale "
    "enhancement techniques, and compare their results."
)

with st.sidebar:
    st.header("Enhancement settings")
    st.caption("The default values match the initial settings in the project notebook.")

    clahe_clip = st.slider("CLAHE clip limit", 0.5, 5.0, 2.0, 0.1)
    gamma = st.slider("Gamma correction", 0.2, 2.5, 0.7, 0.05)
    unsharp_sigma = st.slider("Unsharp masking sigma", 0.3, 3.0, 1.0, 0.1)
    unsharp_strength = st.slider("Unsharp masking strength", 0.1, 3.0, 1.5, 0.1)
    wiener_window = st.select_slider(
        "Wiener filter window size",
        options=[3, 5, 7, 9],
        value=5,
    )
    gaussian_kernel = st.select_slider(
        "Gaussian filter kernel size",
        options=[3, 5, 7],
        value=3,
    )
    gaussian_sigma = st.slider(
        "Gaussian filter sigma",
        min_value=0.1,
        max_value=3.0,
        value=0.5,
        step=0.1,
    )
    median_kernel = st.select_slider(
        "Median filter kernel size",
        options=[3, 5, 7],
        value=3,
    )

settings = {
    "clahe_clip": clahe_clip,
    "gamma": gamma,
    "unsharp_sigma": unsharp_sigma,
    "unsharp_strength": unsharp_strength,
    "wiener_window": wiener_window,
    "gaussian_kernel": gaussian_kernel,
    "gaussian_sigma": gaussian_sigma,
    "median_kernel": median_kernel,
}

input_col, reference_col = st.columns(2)
with input_col:
    blurred_upload = st.file_uploader(
        "Upload blurred license plate image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        key="blurred",
    )
with reference_col:
    reference_upload = st.file_uploader(
        "Optional: upload the corresponding sharp reference",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        key="reference",
    )

if blurred_upload is None:
    st.info("Upload a blurred image to begin. The app will convert it to grayscale automatically.")
    st.stop()

try:
    blurred_image = to_grayscale(blurred_upload.getvalue())
    reference_image = (
        to_grayscale(reference_upload.getvalue())
        if reference_upload is not None
        else None
    )
except Exception as error:
    st.error(str(error))
    st.stop()

if reference_image is not None and reference_image.shape != blurred_image.shape:
    st.warning(
        "The reference image dimensions differ from the blurred image. "
        "The reference will be resized for metric calculation."
    )
    reference_image = cv2.resize(
        reference_image,
        (blurred_image.shape[1], blurred_image.shape[0]),
        interpolation=cv2.INTER_AREA,
    )

if st.button("Enhance image", type="primary", use_container_width=True):
    with st.spinner("Applying enhancement techniques..."):
        results = enhance_image(blurred_image, settings)
        st.session_state["enhancement_results"] = results
        st.session_state["enhancement_input_shape"] = blurred_image.shape
        st.session_state["enhancement_input_bytes"] = blurred_upload.getvalue()

# Keep results visible after Streamlit reruns caused by controls.
results = st.session_state.get("enhancement_results")
same_input = (
    results is not None
    and st.session_state.get("enhancement_input_bytes") == blurred_upload.getvalue()
)

if results is not None and same_input:
    st.subheader("Visual comparison")

    display_items = [("Original blurred", blurred_image)]
    display_items.extend(results.items())
    if reference_image is not None:
        display_items.append(("Sharp reference", reference_image))

    columns_per_row = 3
    for start in range(0, len(display_items), columns_per_row):
        cols = st.columns(columns_per_row)
        for col, (title, image) in zip(
            cols, display_items[start:start + columns_per_row]
        ):
            with col:
                st.image(image, caption=title, clamp=True, use_container_width=True)

    st.subheader("Download enhanced images")
    download_cols = st.columns(2)
    for index, (method_name, enhanced_image) in enumerate(results.items()):
        with download_cols[index % 2]:
            safe_name = method_name.lower().replace(" ", "_")
            st.download_button(
                label=f"Download {method_name}",
                data=image_download_bytes(enhanced_image),
                file_name=f"{safe_name}.png",
                mime="image/png",
                key=f"download_{safe_name}",
                use_container_width=True,
            )

    if reference_image is not None:
        st.subheader("Quantitative comparison with the sharp reference")
        metric_rows = [
            {"Method": "Original blurred", **calculate_metrics(reference_image, blurred_image)}
        ]
        for method_name, enhanced_image in results.items():
            metric_rows.append({
                "Method": method_name,
                **calculate_metrics(reference_image, enhanced_image),
            })

        metrics_df = pd.DataFrame(metric_rows).set_index("Method")
        st.dataframe(metrics_df.style.format({
            "MSE": "{:.4f}",
            "PSNR": "{:.4f}",
            "SSIM": "{:.4f}",
        }), use_container_width=True)

        best_mse = metrics_df["MSE"].idxmin()
        best_psnr = metrics_df["PSNR"].idxmax()
        best_ssim = metrics_df["SSIM"].idxmax()

        a, b, c = st.columns(3)
        a.metric("Lowest MSE", best_mse)
        b.metric("Highest PSNR", best_psnr)
        c.metric("Highest SSIM", best_ssim)

        st.caption(
            "MSE: lower is better. PSNR: higher is better. "
            "SSIM: values closer to 1 indicate greater structural similarity. "
            "These metrics measure similarity to the supplied reference, not OCR accuracy."
        )

        csv_data = metrics_df.to_csv().encode("utf-8")
        st.download_button(
            "Download comparison metrics (CSV)",
            data=csv_data,
            file_name="image_comparison_metrics.csv",
            mime="text/csv",
        )
    else:
        st.info(
            "Upload the corresponding sharp reference image to calculate MSE, "
            "PSNR, and SSIM. Without a reference, the app can show visual results "
            "but cannot calculate reference-based metrics."
        )

elif results is not None and not same_input:
    st.info("The uploaded image changed. Click **Enhance image** to process the new image.")

st.divider()
st.caption(
    "Project: Grayscale License Plate Image Enhancement for Improved Character Recognition. "
    "Techniques: Histogram Equalization, CLAHE, Gamma Correction, Unsharp Masking, "
    "Wiener Filtering, Gaussian Filtering, and Median Filtering."
)
