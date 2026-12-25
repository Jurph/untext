[![CircleCI](https://dl.circleci.com/status-badge/img/gh/Jurph/untext/tree/main.svg?style=shield)](https://dl.circleci.com/status-badge/redirect/gh/Jurph/untext/tree/main)
[![codecov](https://codecov.io/gh/Jurph/untext/graph/badge.svg)](https://codecov.io/gh/Jurph/untext)

# untextre

A tool for removing watermarks from images using consensus detection, Figure of Merit color analysis, and GPU-accelerated inpainting. The goal is to mask only the watermark pixels, then use inpainting to fill them in.

## Example

<table align="center">
  <tr>
    <th width="33%">Original</th>
    <th width="34%">Watermarked</th>
    <th width="33%">Cleaned</th>
  </tr>
  <tr>
    <td><img src="docs/images/great-wave-original.jpg" alt="Original" /></td>
    <td><img src="docs/images/great-wave-watermarked.jpg" alt="Watermarked" /></td>
    <td><img src="docs/images/great-wave-cleaned.jpg" alt="Cleaned by untextre" /></td>
  </tr>
  <tr>
    <td align="center"><em>Hokusai, c. 1831</em></td>
    <td align="center"><em>"UkiyoEfans.jp"</em></td>
    <td align="center"><em>untextre + LaMa</em></td>
  </tr>
</table>

## Key Features

* **Text Detection via Three-Model Consensus**: Combines three text detection methods ([EAST](https://arxiv.org/abs/1704.03155), [EasyOCR](https://github.com/JaidedAI/EasyOCR), and a watermark-specific [YOLO11x](https://github.com/ultralytics/ultralytics) fine-tune) to find regions where multiple detectors agree, for higher-confidence text detection
* **Figure of Merit (FOM) Analysis**: Within regions detected as containing text, identifies text-like color clusters using a weighted combination of TF-IDF distinctiveness, border underrepresentation, and connected-component fragmentation
* **Known Watermark Detection via [SIFT](https://doi.org/10.1023/B:VISI.0000029664.99615.94) feature matching** (`-K`): If you have isolated the watermark as a transparent PNG, `untextre` can localize that reusable watermark template in each image and use its alpha channel as the mask instead of the slower text-detection and color-estimation path. Matching is done via SIFT (Scale-Invariant Feature Transform) with affine RANSAC.
* **Automatic Watermark Discovery** (`-U`): Given a directory of at least 3 same-resolution images that all carry the same watermark, automatically discovers the template by finding pixels with near-zero population variance across the full image stack. Discovered templates are saved as RGBA PNGs for future reuse with `-K`. Works best with large, consistent image sets.
* **Inpainting**: [LaMa](https://arxiv.org/abs/2109.07161) (default) or [TELEA](https://doi.org/10.1080/10867651.2004.10487596) inpainting, applied only to masked regions

## How It Works

**untextre** uses the following approach: 

1. **Consensus Detection**: Runs EAST, EasyOCR, and YOLO11x detectors to find text regions where 2+ detectors agree; also runs SIFT against known watermarks that are stored in `/watermarks` to see if there's an obvious match
2. **Color Clustering**: For each consensus region, clusters all colors (inside and surrounding) using K-means
3. **Figure of Merit Scoring**: Evaluates each cluster with a weighted FOM combining TF-IDF score (color distinctiveness vs. background), border ratio (text underrepresented at bbox edges), and connected-component fraction (text is fragmented, not one solid blob)
4. **Adaptive Masking**: Accepts clusters whose FOM exceeds a threshold and whose largest connected component is below a guard value, then applies morphological cleanup
5. **Regional Processing**: Each consensus region gets its own color analysis, allowing different text colors in different areas
6. **Inpainting**: Combines regional masks and applies LaMa or TELEA inpainting to fill in the masked areas

The underlying engine works as a command-line tool or as a web UI. I've tried to strike a careful balance between exposing all of the dials and creating a simple and fast user experience. 

## Installation

### Prerequisites

- **Python 3.10+**
- **GPU (recommended)**: NVIDIA GPU with [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) installed. Verify with `nvidia-smi`. CPU-only works but LaMa inpainting will be slow.

### Recommended: install with uv

```bash
uv sync --extra web
```

This creates the project environment at `.venv/`. On Windows, the project uses CUDA 12.4 PyTorch wheels by default. On Linux/macOS, it uses CPU PyTorch wheels so remote CI stays simple.

For development tools:

```bash
uv sync --extra web --extra dev
```

**Enable the pre-commit type-check hook** (one time per clone — `.git/hooks/`
isn't tracked, so this must be pointed at the repo's tracked hook explicitly):

```bash
git config core.hooksPath .githooks
```

This runs `uv run basedpyright untextre tests scripts`—the same check CI
runs—before each commit, so type errors are caught locally. Bypass the hook
for an intentional WIP commit with `git commit --no-verify`.

### Alternative: install with pip

The repository includes a canonical `requirements.txt` for pip users. It is generated from `pyproject.toml` and `uv.lock`, and includes the PyTorch package indexes needed for the platform-specific Torch wheels.

```bash
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# Linux / macOS:
source .venv/bin/activate

python -m pip install --upgrade pip

python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

For developer tools with pip, install the project dev extra after the app dependencies:

```bash
python -m pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://download.pytorch.org/whl/cpu
```

### Refresh requirements.txt after dependency changes

The dependency source of truth is `pyproject.toml` plus `uv.lock`. When dependencies change, refresh the committed pip requirements file from the lockfile:

```bash
uv export --format requirements.txt --extra web --no-dev --no-emit-project --no-hashes --frozen -o requirements.txt
```

Keep the two PyTorch `--extra-index-url` lines at the top of `requirements.txt` after regenerating it.

## Usage

**untextre** provides two interfaces for removing text watermarks:

### Web Interface (Recommended for Beginners)

The easiest way to use **untextre** is through the web interface — drag and drop images in your browser.

**Quick Start:**
```bash
# Launch the web interface
uv run python run_web_interface.py
```

The interface will open automatically at `http://localhost:8501`

**Web Interface Options:**
- **Confidence Threshold** (0.1-0.9): Lower = detect more text, higher = more conservative
- **Color Granularity** (3-20): Number of color clusters for text detection. Default of 4 works well for most images. Increase for low-contrast watermarks where 4 is too aggressive.
- **Inpainting Method**: LaMa (high quality) or TELEA (fast) 
- **Color Sensitivity** (0-32): Tolerance around a user-specified target color. Only relevant when a target color is provided.
- **Show Masks**: Display detected text regions for debugging

### Command Line Interface

For batch processing, automation, or advanced control, use the command line:

**Basic Syntax:**
```bash
python -m untextre.cli -i <input> -o <output> [options]
```

**CLI Quick Start:**

**Single image:**
```bash
python -m untextre.cli -i image.jpg -o cleaned_image.jpg
```

**Batch processing:**
```bash
python -m untextre.cli -i input_folder/ -o output_folder/
```

**With debug info:**
```bash
python -m untextre.cli -i image.jpg -o results/ --keep-masks --verbose --timing
```

**Command-Line Options:**

#### Required Arguments

* `-i`, `--input` - Input image file or directory containing images
* `-o`, `--output` - Output file (for single image) or directory (for batch processing)

#### Detection & Analysis

* `--confidence-threshold FLOAT` - Confidence threshold for consensus detection (default: 0.3)
  - Lower values (0.1-0.2): More sensitive, may include false positives
  - Higher values (0.4-0.6): More conservative, may miss faint text

* `-g`, `--granularity K` - Override TF-IDF cluster count (e.g. 4, 8). If set, uses this K only (no retry). Defaults to 4, with an automatic second pass at 8 if remnants are detected.

* `-m`, `--mask-mode MODE` - Choose how masks are generated (default: `regional`)
  - `regional`: Expanded color mask. Finds foreground color(s) and removes matching pixels near the detected mark.
  - `local-shape`: Localized shape mask. Uses local foreground/background shape refinement inside the detection zone.
  - `local-color`: Localized color mask. Uses color-cluster scoring inside the detection zone only.
  - If the default mode expands the mask too greedily, try `-m local-shape` first, then `-m local-color`.

* `--no-retry` - Disable automatic retry with granularity=8
  - By default, CLI uses g=4 and auto-retries with g=8 if text remnants are detected
  - Use this flag to skip the retry pass for faster processing

#### Input/Output Control

* `-K`, `--known-mask PATH` - Path to a BGRA/RGBA PNG of a known watermark/logo template, or a directory of templates
  - Uses SIFT feature matching to localize the watermark in each input image at any scale/position
  - The alpha channel defines which localized watermark pixels to mask
  - **Skips consensus detection** — about 10x faster for consistent watermarks
  - Example: `--known-mask logo_template.png`

* `-U`, `--unknown-watermark` - Auto-discover the watermark from the input directory, then process all images with the discovered template
  - **Requires a directory input** (not a single file)
  - Needs at least **3 images at the same resolution** to perform discovery; buckets with fewer than 3 images are skipped
  - Works best with **10 or more congruent images** — more images mean tighter variance and a cleaner template
  - All images should carry the **same watermark**; mixing watermarked and unwatermarked images degrades discovery quality
  - Saves the discovered template as `watermark_candidate.png` (and `watermark_candidate_2.png` etc. for multiple distinct marks) in the output directory for future reuse with `-K`
  - Mutually exclusive with `-K`
  - Example: `--unknown-watermark` (requires `-i` to be a directory)

* `-c`, `--color COLOR` - Target text color as hex (#FF0000) or HTML name (red). Text colors are normally detected automatically via FOM analysis. This flag triggers immediate color enhancement if consensus detection finds no regions. Use for subtle watermarks that standard detection misses.

* `--maskfile PATH` - Use a binary black/white mask PNG instead of generating one
  - White pixels are inpainted at the mask's fixed image coordinates
  - Black pixels are preserved
  - Use this when you already know the exact spatial mask for that image; use `-K` when you have a reusable watermark template that must be localized first

* `-f`, `--force-bbox X,Y,W,H` - Force specific bounding box (x,y,width,height) where x,y is the top-left corner
  - Example: `--force-bbox 100,200,300,50` for 300x50 region at position (100,200)

#### Inpainting Options

* `-p`, `--paint METHOD` - Inpainting method (default: lama)
  - `lama`: High-quality deep learning inpainting (recommended)
  - `telea`: Fast OpenCV inpainting method

* `--device cuda|cpu` - Device for LaMa inference (default: cuda)

#### Debug & Monitoring

* `-k`, `--keep-masks` - Save debug masks alongside output images

* `-t`, `--timing` - Generate detailed timing reports

* `-l`, `--logfile PATH` - Save detailed logs to file

* `-v`, `--verbose` - Enable verbose console output

**CLI Advanced Examples:**

**High-precision processing:**
```bash
python -m untextre.cli -i photos/ -o cleaned/ --confidence-threshold 0.4
```

**Fast processing (skip retry pass):**
```bash
python -m untextre.cli -i images/ -o results/ --no-retry --paint telea
```

**Debug and analyze performance:**
```bash
python -m untextre.cli -i test.jpg -o debug/ --keep-masks --timing --verbose --logfile process.log
```

**Force specific region:**
```bash
python -m untextre.cli -i logo.png -o clean.png --force-bbox 50,100,200,30
```

**Remove known watermark using template matching:**
```bash
python -m untextre.cli -i photos/ -o cleaned/ -K watermark_template.png
```

**Auto-discover watermark from a batch of consistently-watermarked images:**
```bash
python -m untextre.cli -i watermarked_photos/ -o cleaned/ -U
```
This scans the directory, identifies pixels that are identical across all same-resolution images, and saves the discovered template as `cleaned/watermark_candidate.png`. All images are then processed against that template. On the next batch from the same source, you can skip discovery entirely with `-K cleaned/watermark_candidate.png`.

**Override granularity:**
```bash
python -m untextre.cli -i photos/ -o cleaned/ -g 8
```

## Performance Tips

* **First run**: Model loading takes 10-15 seconds, then processing is fast
* **Batch processing**: Detection and inpainting models are cached once and reused across images. Consensus detection and direct detector calls share the same EAST, EasyOCR, and YOLO11x instances to avoid duplicate VRAM use. VRAM is automatically cleaned between images.
* **Granularity**: CLI uses g=4 by default with auto-retry at g=8 if remnants detected. Web UI lets you choose (3-20).
* **Confidence**: Start with 0.3, increase to 0.4-0.5 if too many false positives
* **Speed vs Quality**: Use `--no-retry` for faster processing, or `--paint telea` for CPU-only inpainting

## Output Files

When processing images, **untextre** generates several files:

### Cleaned Image  
* `image_clean.jpg` - Main result with text removed (high-quality JPEG at 95% quality)

### Image Mask File (with `--keep-masks`)
* `image_mask.png` - Binary mask showing detected text regions (white = text, black = background)

### Timing Reports (with `--timing`)
* `timing_report.txt` - Detailed performance metrics including:
  - Per-image processing times (detection, TF-IDF, masking, inpainting)
  - Consensus region counts and success rates
  - Average times and statistics for batch processing

## Troubleshooting

### No Consensus Regions Detected
If no text regions are found, try:
* Lower confidence threshold: `--confidence-threshold 0.025` improves the odds that two detectors will guess the same area 
* Use forced bounding box: `--force-bbox x,y,width,height`

### Poor Color Detection
If wrong colors are being masked:
* **CLI**: The auto-retry with g=8 usually handles this. If still problematic, the region may need manual adjustment in the web UI.
* **Web UI**: Adjust the granularity slider (3-20). Lower values (3-6) are more aggressive, higher values (12-20) are more selective. 

### Debugging
* The `-v / --verbose` option will show what's happening at each step 
* The `-k / --keep-masks` option will let you see what the model ended up removing  
* The `-l / --logfile {filename}` option stores logs in a file of your choice 


## Technical Details

### Watermark Detection

The system runs **SIFT** against the target image, testing transparent PNG watermark templates from `-K` or the `watermarks/` subfolder. If a match is found, the localized template's alpha channel is used to construct the binary mask for that image. This is distinct from `--maskfile`, which takes a fixed black/white mask already aligned to one image. If no known watermark matches, the pipeline runs three production detectors:

- **EAST**: Fast OpenCV-based scene-text detection
- **EasyOCR / CRAFT**: OCR-oriented text detection
- **YOLO11x**: Watermark-specific object detector fine-tuned for overlay/logo marks

Regions where 2 or more detectors agree (with configurable overlap threshold) become "consensus regions" — areas likely to contain watermark text or logo content.

### Auto-Discovery (`-U`)

When the source of a watermark is unknown, `-U` finds it automatically using population variance across the image stack:

1. **Bucketing**: Images are grouped by exact pixel dimensions. Any bucket with fewer than 3 images is skipped for self-discovery (too few samples to separate watermark from content).
2. **Variance stacking**: For each qualifying bucket, every image is converted to grayscale and the per-pixel population variance is computed incrementally using Welford's algorithm — one image loaded at a time, so memory scales with image size rather than batch size.
3. **Variance normalization**: The per-pixel variance image is log-scaled and normalized to 0-255, so the darkest values represent the most stable pixels in that bucket and the bright values represent normal image-content variation.
4. **Support extraction**: Otsu thresholding is applied to that normalized variance map to get a broad low-variance support mask. This adapts to each bucket's own variance distribution instead of relying on a fixed watermark threshold.
5. **Core-connected threshold sweep**: Within each support component, discovery finds the darkest connected core and then sweeps the threshold upward through the 0-255 variance field. At each level it keeps only the connected region containing that core.
6. **Knee selection**: Each growth stage is scored for darkness concentration, fill, and compactness. Discovery keeps the threshold level where the core-connected region is still compact and coherent, before diffuse low-variance background starts to dominate. Weak compact outliers are filtered using a bucket-relative score fence rather than a fixed watermark-size ceiling.
7. **Template crop**: Each surviving candidate region is cropped from the pixel-wise mean of the bucket with an 8-pixel transparent border. The alpha channel is the candidate mask.
8. **Cross-bucket validation**: If images at multiple resolutions all carry the same watermark (scaled), their candidate crops are compared by IoU on the alpha channel. Crops with IoU ≥ 0.5 are merged into one family; the largest crop (most SIFT keypoints) is kept as the canonical template.

The discovered template is saved to the output directory and immediately used to process every image in the batch via the standard SIFT pipeline. Save it and pass it to `-K` on future batches to skip the discovery step.

### Figure of Merit (FOM) Analysis

In a region where text is known to exist, we identify the text color by scoring each color cluster on multiple axes:

1. Generate a surrounding region outside the detection bbox, with roughly the same pixel count as the detection region (the "local background")  
2. Cluster all colors in both regions using K-means (CLI: g=4 with auto-retry at g=8; Web UI: user-configurable 3-20)
3. For each cluster, compute three signals:
   - **TF-IDF score**: How distinctive is this color to the detection region vs. local background?
   - **Border ratio**: Is this color underrepresented at the edges of the bbox? (Text tends to sit in the interior.)
   - **Connected-component fraction**: Is this color fragmented into many small shapes? (Text strokes are fragmented; solid backgrounds are not.)
4. After empirically sampling multiple text watermarks across multiple datasets, we derived coefficients for this Figure of Merit: `FOM = 0.07 * tf_idf + 0.63 * border + 0.30 * cc` 
5. Accept clusters with FOM >= 0.30 and largest connected component < 85% of the cluster area
6. The accepted clusters form the binary mask, cleaned up with morphological operations (closing, dilation, blur)

### Inpainting 

**LaMa** on GPU offers a good balance of speed and quality. Diffusion models can produce better results but are much slower; CPU-bound methods like **Telea** (our fallback, via OpenCV) are faster but produce more visible artifacts. LaMa handles irregular mask shapes well and does a reasonable job continuing patterns like wood grain, paint textures, and stripes.

### Bibliography

1. Suvorov, R.; Logacheva, E.; Mashikhin, A.; Remizova, A.; Ashukha, A.; Silvestrov, A.; Kong, N.; Goka, H.; Park, K.; Lempitsky, V. "Resolution-robust Large Mask Inpainting with Fourier Convolutions." *WACV*, 2022. [arXiv:2109.07161](https://arxiv.org/abs/2109.07161) — **LaMa**
2. Zhou, X.; Yao, C.; Wen, H.; Wang, Y.; Zhou, S.; He, W.; Liang, J. "EAST: An Efficient and Accurate Scene Text Detector." *CVPR*, 2017. [arXiv:1704.03155](https://arxiv.org/abs/1704.03155) — **EAST**
3. Baek, Y.; Lee, B.; Han, D.; Yun, S.; Lee, H. "Character Region Awareness for Text Detection." *CVPR*, 2019. [arXiv:1904.01941](https://arxiv.org/abs/1904.01941) — **CRAFT**, the detection model used by [EasyOCR](https://github.com/JaidedAI/EasyOCR)
4. Sapkota, R.; et al. "Ultralytics YOLO Evolution: An Overview of YOLO26, YOLO11, YOLOv8 and YOLOv5 Object Detectors for Computer Vision and Pattern Recognition." *arXiv*, 2026. [arXiv:2510.09653](https://arxiv.org/abs/2510.09653) — **YOLO11-era** overview for the runtime family used by this project's watermark-specific fine-tune. For implementation details, see the Ultralytics YOLO11 docs: https://docs.ultralytics.com/models/yolo11/
5. Lowe, D.G. "Distinctive Image Features from Scale-Invariant Keypoints." *International Journal of Computer Vision*, vol. 60, no. 2, 2004, pp. 91–110. [DOI:10.1023/B:VISI.0000029664.99615.94](https://doi.org/10.1023/B:VISI.0000029664.99615.94) — **SIFT**
6. Telea, A. "An Image Inpainting Technique Based on the Fast Marching Method." *Journal of Graphics Tools*, vol. 9, no. 1, 2004, pp. 23–34. [DOI:10.1080/10867651.2004.10487596](https://doi.org/10.1080/10867651.2004.10487596) — **TELEA**

### License

MIT
