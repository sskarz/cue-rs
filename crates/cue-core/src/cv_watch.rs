//! Pure-Rust `96×54` 48-tile brightness + Sobel edge change & settle detector.
//!
//! Zero external dependencies. Downsamples raw luma, RGB, RGBA/BGRA, or encoded
//! PNG/JPEG frame payloads into a tiny `96×54` grayscale grid (`5,184` pixels),
//! partitions it into an `8×6` grid of `48` tiles (`12×9` pixels each), and
//! computes per-tile mean brightness and 3×3 Sobel edge energy.
//!
//! Comparing two frames yields [`FrameDiffMetrics`] in well under `2 ms`
//! (typically `< 0.2 ms`), enabling [`SettleWatcher`] to distinguish **motion
//! started** from **UI settled** without blind sleeps or LLM polling turns.

/// Width of the normalized grayscale analysis grid.
pub const GRID_WIDTH: usize = 96;
/// Height of the normalized grayscale analysis grid.
pub const GRID_HEIGHT: usize = 54;
/// Total pixel count in the `96×54` analysis grid (`5,184`).
pub const GRID_PIXELS: usize = GRID_WIDTH * GRID_HEIGHT;

/// Number of horizontal tiles (`8` tiles of `12` pixels each).
pub const TILE_COLS: usize = 8;
/// Number of vertical tiles (`6` tiles of `9` pixels each).
pub const TILE_ROWS: usize = 6;
/// Total tile count (`8 × 6 = 48`).
pub const TILE_COUNT: usize = TILE_COLS * TILE_ROWS;

const TILE_WIDTH: usize = GRID_WIDTH / TILE_COLS;
const TILE_HEIGHT: usize = GRID_HEIGHT / TILE_ROWS;
const TILE_PIXELS: f32 = (TILE_WIDTH * TILE_HEIGHT) as f32;

/// Top chrome/menu-bar exclusion rows in the `96x54` grid (`y < 3`, top ~5.5%).
pub const CHROME_TOP_MASK_ROWS: usize = 3;
/// Bottom chrome/HUD exclusion row threshold in the `96x54` grid (`y >= 52`, bottom ~3.7%).
pub const CHROME_BOTTOM_MASK_ROW: usize = 52;
/// Minimum per-tile mean luma delta required for a body tile to count as changed.
pub const BODY_TILE_LUMA_THRESHOLD: f32 = 14.0;
/// Minimum number of changed unmasked body tiles required for [`LumaFrame::diff_body_changed`].
pub const BODY_MIN_CHANGED_TILES: usize = 3;

/// Brightness and Sobel edge energy summary for a single `12×9` tile.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TileStats {
    /// Mean grayscale luma in `[0.0, 255.0]`.
    pub mean_luma: f32,
    /// Mean normalized 3×3 Sobel gradient magnitude `(|Gx| + |Gy|) / 8.0` in `[0.0, 255.0]`.
    pub edge_energy: f32,
}

/// Normalized `96×54` luma frame with precomputed 48-tile brightness and Sobel edge stats.
#[derive(Debug, Clone, PartialEq)]
pub struct LumaFrame {
    pixels: [u8; GRID_PIXELS],
    tiles: [TileStats; TILE_COUNT],
}

/// Comparison metrics between two consecutive [`LumaFrame`] snapshots.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FrameDiffMetrics {
    /// Number of tiles (out of `48`) whose brightness or edge delta exceeded threshold.
    pub changed_tiles: usize,
    /// Mean absolute brightness delta across all `48` tiles (`0.0..=255.0`).
    pub mean_delta: f32,
    /// Mean absolute Sobel edge-energy delta across all `48` tiles (`0.0..=255.0`).
    pub edge_delta: f32,
    /// `true` when the frame pair indicates no meaningful UI motion.
    pub is_settled: bool,
}

/// Tuning thresholds for [`diff_frames`] and [`SettleWatcher`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SettleConfig {
    /// Minimum per-tile luma delta (`0..255`) to count a tile as changed.
    pub tile_luma_threshold: f32,
    /// Minimum per-tile Sobel edge-energy delta (`0..255`) to count a tile as changed.
    pub tile_edge_threshold: f32,
    /// Maximum number of changed tiles still considered settled (tolerates e.g. a blinking caret).
    pub max_settled_tiles: usize,
    /// Maximum global mean luma delta still considered settled.
    pub max_settled_mean_delta: f32,
    /// Maximum global mean Sobel edge delta still considered settled.
    pub max_settled_edge_delta: f32,
    /// Consecutive settled diffs required before [`SettleWatcher`] reports [`SettleState::Settled`].
    pub required_stable_frames: usize,
}

impl Default for SettleConfig {
    fn default() -> Self {
        Self {
            tile_luma_threshold: 3.0,
            tile_edge_threshold: 2.5,
            max_settled_tiles: 1,
            max_settled_mean_delta: 1.5,
            max_settled_edge_delta: 1.5,
            required_stable_frames: 2,
        }
    }
}

/// Lifecycle state reported by [`SettleWatcher::push`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettleState {
    /// First frame recorded; at least one more frame is needed to measure motion.
    Initial,
    /// Active UI motion detected (page load, scroll, animation, or window transition).
    Moving,
    /// Frame pair was quiet, waiting for `required_stable_frames` consecutive quiet pairs.
    Quieting { stable_frames: usize },
    /// UI has settled (`stable_frames >= required_stable_frames`).
    Settled,
}

/// Stateful helper that tracks consecutive [`LumaFrame`] samples to detect
/// **motion started** vs **UI settled**.
#[derive(Debug, Clone)]
pub struct SettleWatcher {
    config: SettleConfig,
    prev: Option<LumaFrame>,
    stable_frames: usize,
    seen_motion: bool,
    last_metrics: Option<FrameDiffMetrics>,
    last_state: SettleState,
}

impl Default for SettleWatcher {
    fn default() -> Self {
        Self::new(SettleConfig::default())
    }
}

impl SettleWatcher {
    /// Creates a new [`SettleWatcher`] with the given [`SettleConfig`].
    pub fn new(config: SettleConfig) -> Self {
        Self {
            config,
            prev: None,
            stable_frames: 0,
            seen_motion: false,
            last_metrics: None,
            last_state: SettleState::Initial,
        }
    }

    /// Feeds the next [`LumaFrame`] and returns the updated [`SettleState`] plus the
    /// [`FrameDiffMetrics`] against the previous frame (`None` on the first frame).
    pub fn push(&mut self, frame: LumaFrame) -> (SettleState, Option<FrameDiffMetrics>) {
        let Some(prev) = self.prev.as_ref() else {
            self.prev = Some(frame);
            self.last_state = SettleState::Initial;
            self.last_metrics = None;
            return (SettleState::Initial, None);
        };

        let metrics = diff_frames(prev, &frame, &self.config);
        self.prev = Some(frame);
        self.last_metrics = Some(metrics);

        let required = self.config.required_stable_frames.max(1);
        let state = if metrics.is_settled {
            self.stable_frames = self.stable_frames.saturating_add(1);
            if self.stable_frames >= required {
                SettleState::Settled
            } else {
                SettleState::Quieting {
                    stable_frames: self.stable_frames,
                }
            }
        } else {
            self.seen_motion = true;
            self.stable_frames = 0;
            SettleState::Moving
        };
        self.last_state = state;
        (state, Some(metrics))
    }

    /// Returns `true` if any frame pair since creation / last [`Self::reset`] showed motion.
    pub fn has_seen_motion(&self) -> bool {
        self.seen_motion
    }

    /// Returns `true` when the watcher is currently in [`SettleState::Settled`].
    pub fn is_settled(&self) -> bool {
        self.last_state == SettleState::Settled
    }

    /// Number of consecutive quiet frame pairs observed so far.
    pub fn stable_frames(&self) -> usize {
        self.stable_frames
    }

    /// Most recent [`FrameDiffMetrics`], if at least two frames have been pushed.
    pub fn last_metrics(&self) -> Option<FrameDiffMetrics> {
        self.last_metrics
    }

    /// Most recent [`SettleState`].
    pub fn state(&self) -> SettleState {
        self.last_state
    }

    /// Clears accumulated frame history and motion flags.
    pub fn reset(&mut self) {
        self.prev = None;
        self.stable_frames = 0;
        self.seen_motion = false;
        self.last_metrics = None;
        self.last_state = SettleState::Initial;
    }
}

/// Fast integer Rec.601 luma approximation: `(77*R + 150*G + 29*B) >> 8`.
#[inline]
fn rgb_to_luma(r: u8, g: u8, b: u8) -> u8 {
    ((77u32 * u32::from(r) + 150u32 * u32::from(g) + 29u32 * u32::from(b)) >> 8) as u8
}

/// Nearest-centre sample offsets for one output row: `sx * stride` for each of the
/// `GRID_WIDTH` horizontal grid cells. `width` must be non-zero.
#[inline]
fn sample_offsets(width: usize, stride: usize) -> [usize; GRID_WIDTH] {
    let mut offsets = [0usize; GRID_WIDTH];
    for (gx, slot) in offsets.iter_mut().enumerate() {
        let sx = ((gx * width + width / 2) / GRID_WIDTH).min(width - 1);
        *slot = sx * stride;
    }
    offsets
}

impl LumaFrame {
    /// Builds a [`LumaFrame`] from an exact `96x54` (`5,184`-byte) grayscale buffer.
    pub fn from_luma_96x54(pixels: &[u8]) -> Option<Self> {
        Self::from_raw_luma_96x54(pixels)
    }

    /// Builds a [`LumaFrame`] from an exact `96x54` (`5,184`-byte) raw 8-bit grayscale luma slice.
    pub fn from_raw_luma_96x54(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != GRID_PIXELS {
            return None;
        }
        let mut grid = [0u8; GRID_PIXELS];
        grid.copy_from_slice(bytes);
        Some(Self::from_grid(grid))
    }

    /// Downsamples an arbitrary `width × height` single-channel grayscale buffer to `96×54`.
    pub fn from_luma(pixels: &[u8], width: usize, height: usize) -> Option<Self> {
        if width == 0 || height == 0 || pixels.len() < width.checked_mul(height)? {
            return None;
        }
        if width == GRID_WIDTH && height == GRID_HEIGHT {
            return Self::from_luma_96x54(&pixels[..GRID_PIXELS]);
        }
        let mut grid = [0u8; GRID_PIXELS];
        // Horizontal source columns are identical for every output row; compute them once
        // instead of performing 54 * 96 divisions per frame.
        let sx_offsets = sample_offsets(width, 1);
        for gy in 0..GRID_HEIGHT {
            let sy = ((gy * height + height / 2) / GRID_HEIGHT).min(height - 1);
            let row_off = sy * width;
            let dst_off = gy * GRID_WIDTH;
            for gx in 0..GRID_WIDTH {
                grid[dst_off + gx] = pixels[row_off + sx_offsets[gx]];
            }
        }
        Some(Self::from_grid(grid))
    }

    /// Downsamples an arbitrary `width × height` packed RGB (`3` bytes/pixel) buffer to `96×54`.
    pub fn from_rgb(rgb: &[u8], width: usize, height: usize) -> Option<Self> {
        Self::from_interleaved(rgb, width, height, 3, false)
    }

    /// Downsamples an arbitrary `width × height` packed RGBA (`4` bytes/pixel) buffer to `96×54`.
    pub fn from_rgba(rgba: &[u8], width: usize, height: usize) -> Option<Self> {
        Self::from_interleaved(rgba, width, height, 4, false)
    }

    /// Downsamples an arbitrary `width × height` packed BGRA (`4` bytes/pixel) buffer to `96×54`.
    pub fn from_bgra(bgra: &[u8], width: usize, height: usize) -> Option<Self> {
        Self::from_interleaved(bgra, width, height, 4, true)
    }

    fn from_interleaved(
        bytes: &[u8],
        width: usize,
        height: usize,
        stride: usize,
        bgr_order: bool,
    ) -> Option<Self> {
        let needed = width.checked_mul(height)?.checked_mul(stride)?;
        if width == 0 || height == 0 || bytes.len() < needed {
            return None;
        }
        let mut grid = [0u8; GRID_PIXELS];
        let row_bytes = width * stride;
        // Precompute horizontal source byte offsets once per frame (96 divisions instead
        // of up to 5,184), then reuse them for every output row.
        let sx_offsets = sample_offsets(width, stride);
        for gy in 0..GRID_HEIGHT {
            let sy = ((gy * height + height / 2) / GRID_HEIGHT).min(height - 1);
            let row_off = sy * row_bytes;
            let dst_off = gy * GRID_WIDTH;
            for gx in 0..GRID_WIDTH {
                let px = row_off + sx_offsets[gx];
                let (r, g, b) = if bgr_order {
                    (bytes[px + 2], bytes[px + 1], bytes[px])
                } else {
                    (bytes[px], bytes[px + 1], bytes[px + 2])
                };
                grid[dst_off + gx] = rgb_to_luma(r, g, b);
            }
        }
        Some(Self::from_grid(grid))
    }

    /// Builds a [`LumaFrame`] from encoded image bytes (PNG or JPEG) by decoding real pixels.
    ///
    /// Never falls back to sampling raw compressed JPEG/PNG entropy bytes. Returns `None` if
    /// the image payload cannot be decoded to real pixels.
    pub fn from_image_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return None;
        }
        decode_image_to_luma_96x54(bytes).and_then(|luma| Self::from_raw_luma_96x54(&luma))
    }

    /// Counts how many tiles in the unmasked body region (`CHROME_TOP_MASK_ROWS <= y <
    /// CHROME_BOTTOM_MASK_ROW`) have a mean luma delta of at least `BODY_TILE_LUMA_THRESHOLD`.
    pub fn diff_body_changed_tiles(&self, other: &Self) -> usize {
        let mut changed = 0usize;
        for tr in 0..TILE_ROWS {
            let y_start = (tr * TILE_HEIGHT).max(CHROME_TOP_MASK_ROWS);
            let y_end = ((tr + 1) * TILE_HEIGHT).min(CHROME_BOTTOM_MASK_ROW);
            if y_start >= y_end {
                continue;
            }
            for tc in 0..TILE_COLS {
                let x_start = tc * TILE_WIDTH;
                let x_end = x_start + TILE_WIDTH;
                let mut sum_a = 0u32;
                let mut sum_b = 0u32;
                let mut count = 0u32;
                for y in y_start..y_end {
                    let row_off = y * GRID_WIDTH;
                    for x in x_start..x_end {
                        sum_a += u32::from(self.pixels[row_off + x]);
                        sum_b += u32::from(other.pixels[row_off + x]);
                        count += 1;
                    }
                }
                if count == 0 {
                    continue;
                }
                let mean_a = sum_a as f32 / count as f32;
                let mean_b = sum_b as f32 / count as f32;
                if (mean_a - mean_b).abs() >= BODY_TILE_LUMA_THRESHOLD {
                    changed += 1;
                }
            }
        }
        changed
    }

    /// Returns `true` when at least `BODY_MIN_CHANGED_TILES` (`3`) unmasked body tiles changed
    /// by at least `BODY_TILE_LUMA_THRESHOLD` (`14.0`) mean luma.
    ///
    /// Top menu-bar rows (`y < 3`) and bottom HUD/dock rows (`y >= 52`) are masked out so a
    /// ticking clock, 1-tile HUD countdown timer, or blinking caret never triggers false motion.
    pub fn diff_body_changed(&self, other: &Self) -> bool {
        self.diff_body_changed_tiles(other) >= BODY_MIN_CHANGED_TILES
    }

    /// Returns the raw `96×54` grayscale pixel grid.
    pub fn pixels(&self) -> &[u8; GRID_PIXELS] {
        &self.pixels
    }

    /// Returns the precomputed `8×6` (`48`) tile statistics.
    pub fn tiles(&self) -> &[TileStats; TILE_COUNT] {
        &self.tiles
    }

    /// Computes [`FrameDiffMetrics`] between `self` and `other` using default [`SettleConfig`].
    pub fn diff(&self, other: &Self) -> FrameDiffMetrics {
        diff_frames(self, other, &SettleConfig::default())
    }

    /// Computes [`FrameDiffMetrics`] between `self` and `other` using an explicit [`SettleConfig`].
    pub fn diff_with(&self, other: &Self, config: &SettleConfig) -> FrameDiffMetrics {
        diff_frames(self, other, config)
    }

    fn from_grid(pixels: [u8; GRID_PIXELS]) -> Self {
        let tiles = compute_tile_stats(&pixels);
        Self { pixels, tiles }
    }
}

/// Computes per-tile mean luma and 3×3 Sobel edge energy across the `8×6` (`48`) tile grid.
fn compute_tile_stats(pixels: &[u8; GRID_PIXELS]) -> [TileStats; TILE_COUNT] {
    let mut luma_sums = [0u32; TILE_COUNT];
    let mut edge_sums = [0u32; TILE_COUNT];

    for y in 0..GRID_HEIGHT {
        let tr = y / TILE_HEIGHT;
        let row_off = y * GRID_WIDTH;
        let interior_y = y > 0 && y + 1 < GRID_HEIGHT;

        for x in 0..GRID_WIDTH {
            let tc = x / TILE_WIDTH;
            let tile_idx = tr * TILE_COLS + tc;
            luma_sums[tile_idx] += u32::from(pixels[row_off + x]);

            if interior_y && x > 0 && x + 1 < GRID_WIDTH {
                let prev_row = row_off - GRID_WIDTH;
                let next_row = row_off + GRID_WIDTH;

                let tl = i32::from(pixels[prev_row + x - 1]);
                let tc_px = i32::from(pixels[prev_row + x]);
                let tr_px = i32::from(pixels[prev_row + x + 1]);
                let ml = i32::from(pixels[row_off + x - 1]);
                let mr = i32::from(pixels[row_off + x + 1]);
                let bl = i32::from(pixels[next_row + x - 1]);
                let bc = i32::from(pixels[next_row + x]);
                let br = i32::from(pixels[next_row + x + 1]);

                let gx = -tl + tr_px - 2 * ml + 2 * mr - bl + br;
                let gy = -tl - 2 * tc_px - tr_px + bl + 2 * bc + br;
                edge_sums[tile_idx] += (gx.abs() + gy.abs()) as u32;
            }
        }
    }

    let mut tiles = [TileStats::default(); TILE_COUNT];
    for idx in 0..TILE_COUNT {
        tiles[idx] = TileStats {
            mean_luma: luma_sums[idx] as f32 / TILE_PIXELS,
            // Normalize Sobel |Gx| + |Gy| (max 8 * 255 = 2040) into [0.0, 255.0].
            edge_energy: (edge_sums[idx] as f32 / 8.0) / TILE_PIXELS,
        };
    }
    tiles
}

/// Compares two [`LumaFrame`] snapshots across all 48 tiles and classifies settled vs moving.
pub fn diff_frames(prev: &LumaFrame, next: &LumaFrame, config: &SettleConfig) -> FrameDiffMetrics {
    let mut changed_tiles = 0usize;
    let mut total_luma_delta = 0.0f32;
    let mut total_edge_delta = 0.0f32;

    for idx in 0..TILE_COUNT {
        let dl = (prev.tiles[idx].mean_luma - next.tiles[idx].mean_luma).abs();
        let de = (prev.tiles[idx].edge_energy - next.tiles[idx].edge_energy).abs();
        total_luma_delta += dl;
        total_edge_delta += de;
        if dl >= config.tile_luma_threshold || de >= config.tile_edge_threshold {
            changed_tiles += 1;
        }
    }

    let tile_count = TILE_COUNT as f32;
    let mean_delta = total_luma_delta / tile_count;
    let edge_delta = total_edge_delta / tile_count;
    let is_settled = changed_tiles <= config.max_settled_tiles
        && mean_delta <= config.max_settled_mean_delta
        && edge_delta <= config.max_settled_edge_delta;

    FrameDiffMetrics {
        changed_tiles,
        mean_delta,
        edge_delta,
        is_settled,
    }
}

/// Decodes encoded image bytes (JPEG, PNG, etc.) into a `96x54` (`5,184`-byte) grayscale
/// luma thumbnail using real decoded pixels.
///
/// On macOS this first tries CoreGraphics `CGImageSource` to decode any JPEG/PNG directly into a
/// `96x54` BGRA bitmap and converts to Rec.601 luma. On all platforms (and as a fallback) it uses
/// the zero-dependency pure-Rust compressed PNG (RFC 1951 DEFLATE + all 5 scanline filters) and
/// baseline JPEG (Y-channel Huffman + 8x8 IDCT) decoders, returning `None` rather than ever
/// sampling compressed entropy bytes.
pub fn decode_image_to_luma_96x54(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.is_empty() {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(luma) = decode_image_to_luma_96x54_macos(bytes) {
            return Some(luma);
        }
    }
    decode_image_to_luma_96x54_pure_rust(bytes)
}

/// Pure-Rust cross-platform PNG (stored + DEFLATE compressed, all 5 filters) and baseline JPEG
/// (luminance channel) decoder producing a `96x54` grayscale luma thumbnail.
fn decode_image_to_luma_96x54_pure_rust(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return try_decode_png(bytes).map(|frame| frame.pixels().to_vec());
    }
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        return try_decode_jpeg_luma(bytes).map(|frame| frame.pixels().to_vec());
    }
    None
}

#[cfg(target_os = "macos")]
fn decode_image_to_luma_96x54_macos(bytes: &[u8]) -> Option<Vec<u8>> {
    use std::ffi::c_void;

    type CFTypeRef = *const c_void;
    type CFIndex = isize;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    const K_CG_IMAGE_ALPHA_NONE_SKIP_FIRST: u32 = 6;
    const K_CG_BITMAP_BYTE_ORDER_32_LITTLE: u32 = 2 << 12;
    const K_CG_INTERPOLATION_LOW: i32 = 2;

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFDataCreate(allocator: CFTypeRef, bytes: *const u8, length: CFIndex) -> CFTypeRef;
        fn CFRelease(cf: CFTypeRef);
    }

    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
        fn CGImageSourceCreateWithData(data: CFTypeRef, options: CFTypeRef) -> CFTypeRef;
        fn CGImageSourceCreateImageAtIndex(
            isrc: CFTypeRef,
            index: usize,
            options: CFTypeRef,
        ) -> CFTypeRef;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGColorSpaceCreateDeviceRGB() -> CFTypeRef;
        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits_per_component: usize,
            bytes_per_row: usize,
            space: CFTypeRef,
            bitmap_info: u32,
        ) -> *mut c_void;
        fn CGContextSetInterpolationQuality(context: *mut c_void, quality: i32);
        fn CGContextDrawImage(context: *mut c_void, rect: CGRect, image: CFTypeRef);
        fn CGContextRelease(context: *mut c_void);
        fn CGImageRelease(image: CFTypeRef);
    }

    if bytes.len() > isize::MAX as usize {
        return None;
    }

    unsafe {
        let cf_data = CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as CFIndex);
        if cf_data.is_null() {
            return None;
        }
        let img_src = CGImageSourceCreateWithData(cf_data, std::ptr::null());
        CFRelease(cf_data);
        if img_src.is_null() {
            return None;
        }
        let cg_image = CGImageSourceCreateImageAtIndex(img_src, 0, std::ptr::null());
        CFRelease(img_src);
        if cg_image.is_null() {
            return None;
        }

        let color_space = CGColorSpaceCreateDeviceRGB();
        if color_space.is_null() {
            CGImageRelease(cg_image);
            return None;
        }

        let mut bgra = vec![0u8; GRID_PIXELS * 4];
        let ctx = CGBitmapContextCreate(
            bgra.as_mut_ptr().cast::<c_void>(),
            GRID_WIDTH,
            GRID_HEIGHT,
            8,
            GRID_WIDTH * 4,
            color_space,
            K_CG_IMAGE_ALPHA_NONE_SKIP_FIRST | K_CG_BITMAP_BYTE_ORDER_32_LITTLE,
        );
        CFRelease(color_space);
        if ctx.is_null() {
            CGImageRelease(cg_image);
            return None;
        }

        CGContextSetInterpolationQuality(ctx, K_CG_INTERPOLATION_LOW);
        let draw_rect = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: GRID_WIDTH as f64,
                height: GRID_HEIGHT as f64,
            },
        };
        CGContextDrawImage(ctx, draw_rect, cg_image);
        CGContextRelease(ctx);
        CGImageRelease(cg_image);

        let mut luma = Vec::with_capacity(GRID_PIXELS);
        for px in bgra.as_chunks::<4>().0 {
            luma.push(rgb_to_luma(px[2], px[1], px[0]));
        }
        Some(luma)
    }
}

const MAX_DECODE_DIM: usize = 16_384;
const MAX_DECODE_PIXELS: usize = 64_000_000;

/// Decodes an 8-bit non-interlaced PNG (stored or DEFLATE-compressed, all 5 scanline filters,
/// grayscale/RGB/indexed/gray-alpha/RGBA) into a [`LumaFrame`].
fn try_decode_png(bytes: &[u8]) -> Option<LumaFrame> {
    if bytes.len() < 33 || !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return None;
    }
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut compression = 0u8;
    let mut filter_method = 0u8;
    let mut interlace = 0u8;
    let mut saw_ihdr = false;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat = Vec::new();

    let mut i = 8usize;
    while i + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as usize;
        let kind = &bytes[i + 4..i + 8];
        let data_start = i + 8;
        let data_end = data_start.checked_add(len)?;
        if data_end + 4 > bytes.len() {
            return None;
        }
        if kind == b"IHDR" && len == 13 {
            width = u32::from_be_bytes([
                bytes[data_start],
                bytes[data_start + 1],
                bytes[data_start + 2],
                bytes[data_start + 3],
            ]) as usize;
            height = u32::from_be_bytes([
                bytes[data_start + 4],
                bytes[data_start + 5],
                bytes[data_start + 6],
                bytes[data_start + 7],
            ]) as usize;
            bit_depth = bytes[data_start + 8];
            color_type = bytes[data_start + 9];
            compression = bytes[data_start + 10];
            filter_method = bytes[data_start + 11];
            interlace = bytes[data_start + 12];
            saw_ihdr = true;
        } else if kind == b"PLTE" {
            if !len.is_multiple_of(3) {
                return None;
            }
            palette.clear();
            for chunk in bytes[data_start..data_end].as_chunks::<3>().0 {
                palette.push(*chunk);
            }
        } else if kind == b"IDAT" {
            idat.extend_from_slice(&bytes[data_start..data_end]);
        } else if kind == b"IEND" {
            break;
        }
        i = data_end + 4;
    }

    if !saw_ihdr
        || width == 0
        || height == 0
        || width > MAX_DECODE_DIM
        || height > MAX_DECODE_DIM
        || width.checked_mul(height)? > MAX_DECODE_PIXELS
        || bit_depth != 8
        || compression != 0
        || filter_method != 0
        || interlace != 0
        || idat.len() < 3
    {
        return None;
    }
    let bpp = match color_type {
        0 => 1usize, // Grayscale
        2 => 3usize, // RGB
        3 => {
            if palette.is_empty() {
                return None;
            }
            1usize // Indexed
        }
        4 => 2usize, // Grayscale + Alpha
        6 => 4usize, // RGBA
        _ => return None,
    };

    // Validate 2-byte zlib header (RFC 1950): CM == 8 (DEFLATE), FDICT == 0, header checksum % 31 == 0.
    let cmf = idat[0];
    let flg = idat[1];
    if (cmf & 0x0F) != 8
        || (flg & 0x20) != 0
        || !((u16::from(cmf) << 8) | u16::from(flg)).is_multiple_of(31)
    {
        return None;
    }

    let stride = width.checked_mul(bpp)?;
    let row_len = stride.checked_add(1)?;
    let expected_raw_len = row_len.checked_mul(height)?;
    let raw = inflate_deflate(&idat[2..], expected_raw_len)?;
    if raw.len() != expected_raw_len {
        return None;
    }

    let mut unpacked = vec![0u8; stride.checked_mul(height)?];
    for y in 0..height {
        let src_row = &raw[y * row_len..(y + 1) * row_len];
        let filter = src_row[0];
        let filtered = &src_row[1..];
        let dst_start = y * stride;
        for x in 0..stride {
            let a = if x >= bpp {
                unpacked[dst_start + x - bpp]
            } else {
                0
            };
            let b = if y > 0 {
                unpacked[dst_start - stride + x]
            } else {
                0
            };
            let c = if x >= bpp && y > 0 {
                unpacked[dst_start - stride + x - bpp]
            } else {
                0
            };
            let recon = match filter {
                0 => filtered[x],
                1 => filtered[x].wrapping_add(a),
                2 => filtered[x].wrapping_add(b),
                3 => filtered[x].wrapping_add(((u16::from(a) + u16::from(b)) >> 1) as u8),
                4 => filtered[x].wrapping_add(paeth_predictor(a, b, c)),
                _ => return None,
            };
            unpacked[dst_start + x] = recon;
        }
    }

    match color_type {
        0 => LumaFrame::from_luma(&unpacked, width, height),
        2 => LumaFrame::from_rgb(&unpacked, width, height),
        3 => {
            let mut luma = Vec::with_capacity(width * height);
            for &idx in &unpacked {
                let rgb = *palette.get(usize::from(idx))?;
                luma.push(rgb_to_luma(rgb[0], rgb[1], rgb[2]));
            }
            LumaFrame::from_luma(&luma, width, height)
        }
        4 => {
            let luma: Vec<u8> = unpacked
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| pair[0])
                .collect();
            LumaFrame::from_luma(&luma, width, height)
        }
        6 => LumaFrame::from_rgba(&unpacked, width, height),
        _ => None,
    }
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = i32::from(a);
    let bi = i32::from(b);
    let ci = i32::from(c);
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// LSB-first bit reader for RFC 1951 DEFLATE streams.
struct DeflateReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_count: u8,
}

impl<'a> DeflateReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn ensure_bits(&mut self, n: u8) -> Option<()> {
        while self.bit_count < n {
            let byte = *self.data.get(self.byte_pos)?;
            self.byte_pos += 1;
            self.bit_buf |= u32::from(byte) << self.bit_count;
            self.bit_count += 8;
        }
        Some(())
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Option<u16> {
        if n == 0 {
            return Some(0);
        }
        self.ensure_bits(n)?;
        let val = (self.bit_buf & ((1u32 << n) - 1)) as u16;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Some(val)
    }

    fn align_to_byte(&mut self) {
        let drop = self.bit_count & 7;
        self.bit_buf >>= drop;
        self.bit_count -= drop;
    }

    fn read_aligned_u16_le(&mut self) -> Option<u16> {
        self.align_to_byte();
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Some(lo | (hi << 8))
    }

    fn read_aligned_bytes(
        &mut self,
        count: usize,
        out: &mut Vec<u8>,
        max_out: usize,
    ) -> Option<()> {
        self.align_to_byte();
        if out.len().checked_add(count)? > max_out {
            return None;
        }
        let mut remaining = count;
        while remaining > 0 && self.bit_count >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            remaining -= 1;
        }
        if remaining > 0 {
            let end = self.byte_pos.checked_add(remaining)?;
            if end > self.data.len() {
                return None;
            }
            out.extend_from_slice(&self.data[self.byte_pos..end]);
            self.byte_pos = end;
        }
        Some(())
    }
}

/// Canonical Huffman table supporting up to 15-bit codes (used by DEFLATE).
struct DeflateHuffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
    max_bits: u8,
}

impl DeflateHuffman {
    fn from_lengths(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u8;
        for &len in lengths {
            if len > 15 {
                return None;
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
                if len > max_bits {
                    max_bits = len;
                }
            }
        }
        if max_bits == 0 {
            return Some(Self {
                counts,
                symbols: Vec::new(),
                max_bits: 0,
            });
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..=15 {
            offsets[bits] = total;
            total += usize::from(counts[bits]);
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[usize::from(len)];
                symbols[idx] = sym as u16;
                offsets[usize::from(len)] = idx + 1;
            }
        }
        Some(Self {
            counts,
            symbols,
            max_bits,
        })
    }

    #[inline]
    fn decode(&self, reader: &mut DeflateReader<'_>) -> Option<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for bits in 1..=usize::from(self.max_bits) {
            code |= i32::from(reader.read_bits(1)?);
            let count = i32::from(self.counts[bits]);
            if code - count < first {
                return self.symbols.get(index + (code - first) as usize).copied();
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        None
    }
}

fn inflate_deflate(data: &[u8], max_out: usize) -> Option<Vec<u8>> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CODE_LEN_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut reader = DeflateReader::new(data);
    let mut out = Vec::with_capacity(max_out.min(262_144));

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                let len = reader.read_aligned_u16_le()?;
                let nlen = reader.read_aligned_u16_le()?;
                if len ^ nlen != 0xFFFF {
                    return None;
                }
                reader.read_aligned_bytes(usize::from(len), &mut out, max_out)?;
            }
            1 | 2 => {
                let (litlen_table, dist_table) = if btype == 1 {
                    let mut litlen_lens = [0u8; 288];
                    litlen_lens[0..144].fill(8);
                    litlen_lens[144..256].fill(9);
                    litlen_lens[256..280].fill(7);
                    litlen_lens[280..288].fill(8);
                    let dist_lens = [5u8; 32];
                    (
                        DeflateHuffman::from_lengths(&litlen_lens)?,
                        DeflateHuffman::from_lengths(&dist_lens)?,
                    )
                } else {
                    let hlit = usize::from(reader.read_bits(5)?) + 257;
                    let hdist = usize::from(reader.read_bits(5)?) + 1;
                    let hclen = usize::from(reader.read_bits(4)?) + 4;
                    if hlit > 286 || hdist > 30 {
                        return None;
                    }
                    let mut code_lens = [0u8; 19];
                    for &slot in CODE_LEN_ORDER.iter().take(hclen) {
                        code_lens[slot] = reader.read_bits(3)? as u8;
                    }
                    let cl_table = DeflateHuffman::from_lengths(&code_lens)?;
                    let total = hlit + hdist;
                    let mut lengths = Vec::with_capacity(total);
                    while lengths.len() < total {
                        let sym = cl_table.decode(&mut reader)?;
                        match sym {
                            0..=15 => lengths.push(sym as u8),
                            16 => {
                                let prev = *lengths.last()?;
                                let repeat = usize::from(reader.read_bits(2)?) + 3;
                                if lengths.len() + repeat > total {
                                    return None;
                                }
                                lengths.resize(lengths.len() + repeat, prev);
                            }
                            17 => {
                                let repeat = usize::from(reader.read_bits(3)?) + 3;
                                if lengths.len() + repeat > total {
                                    return None;
                                }
                                lengths.resize(lengths.len() + repeat, 0);
                            }
                            18 => {
                                let repeat = usize::from(reader.read_bits(7)?) + 11;
                                if lengths.len() + repeat > total {
                                    return None;
                                }
                                lengths.resize(lengths.len() + repeat, 0);
                            }
                            _ => return None,
                        }
                    }
                    (
                        DeflateHuffman::from_lengths(&lengths[..hlit])?,
                        DeflateHuffman::from_lengths(&lengths[hlit..])?,
                    )
                };

                loop {
                    let sym = litlen_table.decode(&mut reader)?;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return None;
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let len_idx = usize::from(sym).checked_sub(257)?;
                        if len_idx >= LEN_BASE.len() {
                            return None;
                        }
                        let length = usize::from(LEN_BASE[len_idx])
                            + usize::from(reader.read_bits(LEN_EXTRA[len_idx])?);
                        let dist_sym = usize::from(dist_table.decode(&mut reader)?);
                        if dist_sym >= DIST_BASE.len() {
                            return None;
                        }
                        let distance = usize::from(DIST_BASE[dist_sym])
                            + usize::from(reader.read_bits(DIST_EXTRA[dist_sym])?);
                        if distance == 0 || distance > out.len() || out.len() + length > max_out {
                            return None;
                        }
                        for _ in 0..length {
                            let b = out[out.len() - distance];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return None,
        }
        if bfinal == 1 {
            break;
        }
    }
    Some(out)
}

/// Standard JPEG zigzag scan order mapping zigzag index -> natural 8x8 block index.
const JPEG_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Canonical MSB-first Huffman table for JPEG entropy decoding (up to 16-bit codes).
#[derive(Clone)]
struct JpegHuffman {
    counts: [u16; 17],
    symbols: Vec<u8>,
}

impl JpegHuffman {
    fn from_bits_and_symbols(bits: &[u8; 16], symbols: Vec<u8>) -> Option<Self> {
        let mut counts = [0u16; 17];
        let mut total = 0usize;
        for i in 0..16 {
            counts[i + 1] = u16::from(bits[i]);
            total += usize::from(bits[i]);
        }
        if total != symbols.len() {
            return None;
        }
        Some(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, reader: &mut JpegBitReader<'_>) -> Option<u8> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for bits in 1..=16 {
            code = (code << 1) | i32::from(reader.read_bit()?);
            let count = i32::from(self.counts[bits]);
            if code - count < first {
                return self.symbols.get(index + (code - first) as usize).copied();
            }
            index += count as usize;
            first = (first + count) << 1;
        }
        None
    }
}

/// MSB-first JPEG entropy bit reader with `0xFF 0x00` byte unstuffing and restart handling.
struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_count: u8,
    pending_marker: Option<u8>,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], start: usize) -> Self {
        Self {
            data,
            pos: start,
            bit_buf: 0,
            bit_count: 0,
            pending_marker: None,
        }
    }

    #[inline]
    fn next_entropy_byte(&mut self) -> Option<u8> {
        if self.pending_marker.is_some() {
            return None;
        }
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        if b != 0xFF {
            return Some(b);
        }
        let mut next = *self.data.get(self.pos)?;
        self.pos += 1;
        while next == 0xFF {
            next = *self.data.get(self.pos)?;
            self.pos += 1;
        }
        if next == 0x00 {
            Some(0xFF)
        } else {
            self.pending_marker = Some(next);
            None
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u8> {
        if self.bit_count == 0 {
            let byte = self.next_entropy_byte()?;
            self.bit_buf = u32::from(byte);
            self.bit_count = 8;
        }
        self.bit_count -= 1;
        Some(((self.bit_buf >> self.bit_count) & 1) as u8)
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Option<u16> {
        if n == 0 {
            return Some(0);
        }
        let mut val = 0u16;
        for _ in 0..n {
            val = (val << 1) | u16::from(self.read_bit()?);
        }
        Some(val)
    }

    fn consume_restart_marker(&mut self) -> Option<()> {
        self.bit_buf = 0;
        self.bit_count = 0;
        if let Some(m) = self.pending_marker.take() {
            return (0xD0..=0xD7).contains(&m).then_some(());
        }
        // Scan forward past any fill 0xFF bytes to the RSTn marker.
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            if b == 0xFF {
                while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                    self.pos += 1;
                }
                let marker = *self.data.get(self.pos)?;
                self.pos += 1;
                return (0xD0..=0xD7).contains(&marker).then_some(());
            }
        }
        None
    }
}

#[inline]
fn jpeg_extend(val: u16, bits: u8) -> i32 {
    if bits == 0 {
        return 0;
    }
    let vt = 1i32 << (bits - 1);
    let v = i32::from(val);
    if v < vt { v + ((-1i32) << bits) + 1 } else { v }
}

/// Computes an 8x8 inverse DCT using a separable 1D-then-1D pass and writes clamped `[0, 255]`
/// luminance pixels into `out`.
fn idct_8x8_luma(coeffs: &[f32; 64], out: &mut [u8; 64]) {
    // Precomputed `alpha(u) * cos((2*x + 1) * u * PI / 16) * 0.5` for x in 0..8, u in 0..8.
    const COS_TABLE: [[f32; 8]; 8] = [
        [
            0.35355338, 0.49039263, 0.46193975, 0.4157348, 0.35355338, 0.27778512, 0.19134171,
            0.09754516,
        ],
        [
            0.35355338,
            0.4157348,
            0.19134171,
            -0.09754516,
            -0.35355338,
            -0.49039263,
            -0.46193975,
            -0.27778512,
        ],
        [
            0.35355338,
            0.27778512,
            -0.19134171,
            -0.49039263,
            -0.35355338,
            0.09754516,
            0.46193975,
            0.4157348,
        ],
        [
            0.35355338,
            0.09754516,
            -0.46193975,
            -0.27778512,
            0.35355338,
            0.4157348,
            -0.19134171,
            -0.49039263,
        ],
        [
            0.35355338,
            -0.09754516,
            -0.46193975,
            0.27778512,
            0.35355338,
            -0.4157348,
            -0.19134171,
            0.49039263,
        ],
        [
            0.35355338,
            -0.27778512,
            -0.19134171,
            0.49039263,
            -0.35355338,
            -0.09754516,
            0.46193975,
            -0.4157348,
        ],
        [
            0.35355338,
            -0.4157348,
            0.19134171,
            0.09754516,
            -0.35355338,
            0.49039263,
            -0.46193975,
            0.27778512,
        ],
        [
            0.35355338,
            -0.49039263,
            0.46193975,
            -0.4157348,
            0.35355338,
            -0.27778512,
            0.19134171,
            -0.09754516,
        ],
    ];

    let mut tmp = [0.0f32; 64];
    for row in 0..8 {
        let base = row * 8;
        for x in 0..8 {
            let c = &COS_TABLE[x];
            tmp[base + x] = coeffs[base] * c[0]
                + coeffs[base + 1] * c[1]
                + coeffs[base + 2] * c[2]
                + coeffs[base + 3] * c[3]
                + coeffs[base + 4] * c[4]
                + coeffs[base + 5] * c[5]
                + coeffs[base + 6] * c[6]
                + coeffs[base + 7] * c[7];
        }
    }
    for col in 0..8 {
        for y in 0..8 {
            let c = &COS_TABLE[y];
            let val = tmp[col] * c[0]
                + tmp[8 + col] * c[1]
                + tmp[16 + col] * c[2]
                + tmp[24 + col] * c[3]
                + tmp[32 + col] * c[4]
                + tmp[40 + col] * c[5]
                + tmp[48 + col] * c[6]
                + tmp[56 + col] * c[7];
            out[y * 8 + col] = (val + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Decodes a baseline/extended sequential 8-bit JPEG (SOF0/SOF1, grayscale or YCbCr) into a
/// [`LumaFrame`] by decoding the Y luminance channel with full 8x8 IDCT.
fn try_decode_jpeg_luma(bytes: &[u8]) -> Option<LumaFrame> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }

    #[derive(Clone, Copy)]
    struct FrameComp {
        id: u8,
        h_samp: usize,
        v_samp: usize,
        qt_id: usize,
    }

    let mut qtables: [Option<[u16; 64]>; 4] = [None, None, None, None];
    let mut dc_tables: [Option<JpegHuffman>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<JpegHuffman>; 4] = [None, None, None, None];
    let mut width = 0usize;
    let mut height = 0usize;
    let mut components: Vec<FrameComp> = Vec::new();
    let mut restart_interval = 0usize;

    let mut pos = 2usize;
    while pos + 1 < bytes.len() {
        while pos < bytes.len() && bytes[pos] != 0xFF {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            return None;
        }
        let marker = bytes[pos];
        pos += 1;

        if marker == 0xD9 {
            return None;
        }
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }

        if pos + 2 > bytes.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return None;
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => {
                // DQT: Quantization tables.
                let mut sp = 0usize;
                while sp < seg.len() {
                    let info = seg[sp];
                    sp += 1;
                    let pq = info >> 4;
                    let tq = usize::from(info & 0x0F);
                    if tq >= 4 {
                        return None;
                    }
                    let mut table = [0u16; 64];
                    if pq == 0 {
                        if sp + 64 > seg.len() {
                            return None;
                        }
                        for (dst, &src) in table.iter_mut().zip(&seg[sp..sp + 64]) {
                            *dst = u16::from(src);
                        }
                        sp += 64;
                    } else if pq == 1 {
                        if sp + 128 > seg.len() {
                            return None;
                        }
                        for dst in &mut table {
                            *dst = u16::from_be_bytes([seg[sp], seg[sp + 1]]);
                            sp += 2;
                        }
                    } else {
                        return None;
                    }
                    qtables[tq] = Some(table);
                }
            }
            0xC0 | 0xC1 => {
                // SOF0 (Baseline DCT) / SOF1 (Extended sequential DCT).
                if seg.len() < 6 || seg[0] != 8 {
                    return None;
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let num_comp = usize::from(seg[5]);
                if width == 0
                    || height == 0
                    || width > MAX_DECODE_DIM
                    || height > MAX_DECODE_DIM
                    || width.checked_mul(height)? > MAX_DECODE_PIXELS
                    || (num_comp != 1 && num_comp != 3)
                    || seg.len() != 6 + num_comp * 3
                {
                    return None;
                }
                components.clear();
                for c in 0..num_comp {
                    let off = 6 + c * 3;
                    let id = seg[off];
                    let h_samp = usize::from(seg[off + 1] >> 4);
                    let v_samp = usize::from(seg[off + 1] & 0x0F);
                    let qt_id = usize::from(seg[off + 2]);
                    if h_samp == 0 || v_samp == 0 || h_samp > 4 || v_samp > 4 || qt_id >= 4 {
                        return None;
                    }
                    components.push(FrameComp {
                        id,
                        h_samp,
                        v_samp,
                        qt_id,
                    });
                }
            }
            0xC2 => {
                // Progressive DCT is not decoded by this lightweight sequential decoder.
                return None;
            }
            0xC4 => {
                // DHT: Huffman tables.
                let mut sp = 0usize;
                while sp < seg.len() {
                    if sp + 17 > seg.len() {
                        return None;
                    }
                    let info = seg[sp];
                    let tc = info >> 4;
                    let th = usize::from(info & 0x0F);
                    if tc > 1 || th >= 4 {
                        return None;
                    }
                    let mut bits = [0u8; 16];
                    bits.copy_from_slice(&seg[sp + 1..sp + 17]);
                    sp += 17;
                    let sym_count: usize = bits.iter().map(|&b| usize::from(b)).sum();
                    if sp + sym_count > seg.len() {
                        return None;
                    }
                    let symbols = seg[sp..sp + sym_count].to_vec();
                    sp += sym_count;
                    let table = JpegHuffman::from_bits_and_symbols(&bits, symbols)?;
                    if tc == 0 {
                        dc_tables[th] = Some(table);
                    } else {
                        ac_tables[th] = Some(table);
                    }
                }
            }
            0xDD => {
                // DRI: Restart interval.
                if seg.len() != 2 {
                    return None;
                }
                restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
            }
            0xDA => {
                // SOS: Start of Scan.
                if components.is_empty() || seg.is_empty() {
                    return None;
                }
                let ns = usize::from(seg[0]);
                if ns == 0 || ns > components.len() || seg.len() != 1 + ns * 2 + 3 {
                    return None;
                }
                let ss = seg[1 + ns * 2];
                let se = seg[1 + ns * 2 + 1];
                let ah_al = seg[1 + ns * 2 + 2];
                if ss != 0 || se != 63 || ah_al != 0 {
                    return None;
                }

                let mut scan_comps = Vec::with_capacity(ns);
                for s in 0..ns {
                    let cid = seg[1 + s * 2];
                    let td_ta = seg[1 + s * 2 + 1];
                    let dc_id = usize::from(td_ta >> 4);
                    let ac_id = usize::from(td_ta & 0x0F);
                    if dc_id >= 4 || ac_id >= 4 {
                        return None;
                    }
                    let comp_idx = components.iter().position(|c| c.id == cid)?;
                    scan_comps.push((comp_idx, dc_id, ac_id));
                }

                let max_h = components.iter().map(|c| c.h_samp).max()?;
                let max_v = components.iter().map(|c| c.v_samp).max()?;
                let mcu_w = max_h * 8;
                let mcu_h = max_v * 8;
                let mcu_cols = width.div_ceil(mcu_w);
                let mcu_rows = height.div_ceil(mcu_h);
                let y_qt = qtables[components[0].qt_id]?;

                let mut y_plane = vec![0u8; width * height];
                let mut dc_pred = [0i32; 4];
                let mut reader = JpegBitReader::new(bytes, pos);
                let mut mcu_idx = 0usize;

                for mcu_y in 0..mcu_rows {
                    for mcu_x in 0..mcu_cols {
                        if restart_interval > 0
                            && mcu_idx > 0
                            && mcu_idx.is_multiple_of(restart_interval)
                        {
                            reader.consume_restart_marker()?;
                            dc_pred = [0i32; 4];
                        }
                        mcu_idx += 1;

                        for &(comp_idx, dc_id, ac_id) in &scan_comps {
                            let comp = components[comp_idx];
                            let dc_tbl = dc_tables[dc_id].as_ref()?;
                            let ac_tbl = ac_tables[ac_id].as_ref()?;
                            let is_y = comp_idx == 0;
                            let h_blocks = if ns == 1 { 1 } else { comp.h_samp };
                            let v_blocks = if ns == 1 { 1 } else { comp.v_samp };

                            for by in 0..v_blocks {
                                for bx in 0..h_blocks {
                                    let dc_bits = dc_tbl.decode(&mut reader)?;
                                    if dc_bits > 11 {
                                        return None;
                                    }
                                    let dc_diff = if dc_bits > 0 {
                                        jpeg_extend(reader.read_bits(dc_bits)?, dc_bits)
                                    } else {
                                        0
                                    };
                                    dc_pred[comp_idx] += dc_diff;

                                    let mut block = [0.0f32; 64];
                                    if is_y {
                                        block[0] = (dc_pred[comp_idx] as f32) * f32::from(y_qt[0]);
                                    }

                                    let mut k = 1usize;
                                    while k < 64 {
                                        let rs = ac_tbl.decode(&mut reader)?;
                                        if rs == 0 {
                                            break;
                                        }
                                        let run = usize::from(rs >> 4);
                                        let size = rs & 0x0F;
                                        if size == 0 {
                                            if run == 15 {
                                                k += 16;
                                                continue;
                                            }
                                            break;
                                        }
                                        if size > 10 {
                                            return None;
                                        }
                                        k += run;
                                        if k >= 64 {
                                            return None;
                                        }
                                        let ac_val = jpeg_extend(reader.read_bits(size)?, size);
                                        if is_y {
                                            block[JPEG_ZIGZAG[k]] =
                                                (ac_val as f32) * f32::from(y_qt[k]);
                                        }
                                        k += 1;
                                    }

                                    if is_y {
                                        let mut pixels = [0u8; 64];
                                        idct_8x8_luma(&block, &mut pixels);
                                        let scale_x = max_h / h_blocks;
                                        let scale_y = max_v / v_blocks;
                                        let base_x = mcu_x * mcu_w + bx * 8 * scale_x;
                                        let base_y = mcu_y * mcu_h + by * 8 * scale_y;
                                        for py in 0..8 {
                                            for sy in 0..scale_y {
                                                let dy = base_y + py * scale_y + sy;
                                                if dy >= height {
                                                    continue;
                                                }
                                                let row_off = dy * width;
                                                for px in 0..8 {
                                                    let luma = pixels[py * 8 + px];
                                                    for sx in 0..scale_x {
                                                        let dx = base_x + px * scale_x + sx;
                                                        if dx < width {
                                                            y_plane[row_off + dx] = luma;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                return LumaFrame::from_luma(&y_plane, width, height);
            }
            _ => {
                // Skip APPn, COM, and other auxiliary markers.
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn solid_luma_frame(value: u8) -> LumaFrame {
        LumaFrame::from_luma_96x54(&[value; GRID_PIXELS]).expect("valid 96x54 grid")
    }

    fn checkerboard_frame(a: u8, b: u8) -> LumaFrame {
        let mut pixels = [0u8; GRID_PIXELS];
        for y in 0..GRID_HEIGHT {
            for x in 0..GRID_WIDTH {
                pixels[y * GRID_WIDTH + x] = if ((x / 4) + (y / 4)) % 2 == 0 { a } else { b };
            }
        }
        LumaFrame::from_luma_96x54(&pixels).expect("valid 96x54 grid")
    }

    #[test]
    fn identical_frames_have_zero_diff_and_are_settled() {
        let frame = checkerboard_frame(40, 210);
        let diff = frame.diff(&frame);
        assert_eq!(diff.changed_tiles, 0);
        assert_eq!(diff.mean_delta, 0.0);
        assert_eq!(diff.edge_delta, 0.0);
        assert!(diff.is_settled);
    }

    #[test]
    fn detects_edge_change_even_when_mean_brightness_is_constant() {
        // Uniform mid-gray (128) vs high-contrast stripes averaging 128:
        // mean_luma stays ~128, but Sobel edge energy jumps sharply across all tiles.
        let flat = solid_luma_frame(128);
        let striped = checkerboard_frame(32, 224);
        let diff = flat.diff(&striped);
        assert!(
            diff.edge_delta > 15.0,
            "expected large Sobel edge delta, got {}",
            diff.edge_delta
        );
        assert_eq!(diff.changed_tiles, TILE_COUNT);
        assert!(!diff.is_settled);
    }

    #[test]
    fn tolerates_single_tile_caret_blink_as_settled() {
        let base = solid_luma_frame(100);
        let mut with_caret = *base.pixels();
        // Flip a tiny 4×6 caret inside tile (0, 0) only.
        for y in 2..8 {
            for x in 2..6 {
                with_caret[y * GRID_WIDTH + x] = 240;
            }
        }
        let next = LumaFrame::from_luma_96x54(&with_caret).unwrap();
        let diff = base.diff(&next);
        assert!(diff.changed_tiles <= 1, "changed={}", diff.changed_tiles);
        assert!(diff.is_settled, "single-tile caret should still settle");
    }

    #[test]
    fn settle_watcher_tracks_motion_then_settled() {
        let mut watcher = SettleWatcher::default();
        let f0 = solid_luma_frame(20);
        let f1 = solid_luma_frame(90);
        let f2 = checkerboard_frame(20, 220);

        let (s0, m0) = watcher.push(f0);
        assert_eq!(s0, SettleState::Initial);
        assert!(m0.is_none());
        assert!(!watcher.has_seen_motion());

        let (s1, m1) = watcher.push(f1);
        assert_eq!(s1, SettleState::Moving);
        assert!(watcher.has_seen_motion());
        assert!(!m1.unwrap().is_settled);

        let (s2, _) = watcher.push(f2.clone());
        assert_eq!(s2, SettleState::Moving);
        assert_eq!(watcher.stable_frames(), 0);

        let (s3, m3) = watcher.push(f2.clone());
        assert_eq!(s3, SettleState::Quieting { stable_frames: 1 });
        assert!(m3.unwrap().is_settled);
        assert!(!watcher.is_settled());

        let (s4, m4) = watcher.push(f2);
        assert_eq!(s4, SettleState::Settled);
        assert!(m4.unwrap().is_settled);
        assert!(watcher.is_settled());
    }

    #[test]
    fn downsamples_1920x1080_rgba_and_diffs_under_2ms() {
        let w = 1920usize;
        let h = 1080usize;
        let mut rgba_a = vec![48u8; w * h * 4];
        let mut rgba_b = vec![48u8; w * h * 4];
        // Draw a bright dialog rectangle in the center of frame B.
        for y in 300..780 {
            for x in 560..1360 {
                let idx = (y * w + x) * 4;
                rgba_b[idx] = 240;
                rgba_b[idx + 1] = 240;
                rgba_b[idx + 2] = 240;
                rgba_b[idx + 3] = 255;
            }
        }
        // Subtle texture in A so it's not trivially constant.
        for px in rgba_a.as_chunks_mut::<4>().0.iter_mut().step_by(7) {
            px[0] = 60;
            px[1] = 64;
            px[2] = 70;
            px[3] = 255;
        }

        let iterations = 100u32;
        let started = Instant::now();
        let mut last_diff = FrameDiffMetrics::default();
        for _ in 0..iterations {
            let fa = LumaFrame::from_rgba(&rgba_a, w, h).expect("frame a");
            let fb = LumaFrame::from_rgba(&rgba_b, w, h).expect("frame b");
            last_diff = fa.diff(&fb);
        }
        let elapsed = started.elapsed();
        let per_pair_ms = elapsed.as_secs_f64() * 1_000.0 / f64::from(iterations);
        eprintln!(
            "cv_watch 1920x1080 RGBA downsample+Sobel+diff: {per_pair_ms:.3} ms/pair ({iterations} pairs in {elapsed:?})"
        );

        assert!(!last_diff.is_settled);
        assert!(last_diff.changed_tiles >= 6);
        assert!(
            per_pair_ms < 2.0,
            "expected <2.0 ms per frame pair, got {per_pair_ms:.3} ms"
        );
    }

    #[test]
    fn raw_compressed_jpeg_bytes_are_never_diffed_as_pixels() {
        // Fake/corrupt JPEG with raw entropy bytes after SOS must return None rather than
        // sampling Huffman-compressed bytes as grayscale pixels.
        let mut fake_jpeg = vec![0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02];
        fake_jpeg.extend((0..4_096).map(|i| ((i * 31) % 251) as u8));
        assert!(LumaFrame::from_image_bytes(&fake_jpeg).is_none());
    }

    #[test]
    fn diff_body_changed_masks_chrome_and_ignores_single_tile_timer() {
        let base_pixels = [100u8; GRID_PIXELS];
        let base = LumaFrame::from_raw_luma_96x54(&base_pixels).expect("valid 96x54");

        // 1. Top menu bar change (y < 3) across the entire width must NOT trigger body change.
        let mut menu_changed = base_pixels;
        for y in 0..CHROME_TOP_MASK_ROWS {
            for x in 0..GRID_WIDTH {
                menu_changed[y * GRID_WIDTH + x] = 250;
            }
        }
        let menu_frame = LumaFrame::from_raw_luma_96x54(&menu_changed).unwrap();
        assert!(!base.diff_body_changed(&menu_frame));
        assert_eq!(base.diff_body_changed_tiles(&menu_frame), 0);

        // 2. Bottom HUD bar change (y >= 52) across the entire width must NOT trigger body change.
        let mut bottom_changed = base_pixels;
        for y in CHROME_BOTTOM_MASK_ROW..GRID_HEIGHT {
            for x in 0..GRID_WIDTH {
                bottom_changed[y * GRID_WIDTH + x] = 250;
            }
        }
        let bottom_frame = LumaFrame::from_raw_luma_96x54(&bottom_changed).unwrap();
        assert!(!base.diff_body_changed(&bottom_frame));
        assert_eq!(base.diff_body_changed_tiles(&bottom_frame), 0);

        // 3. Single-tile HUD timer change in the body must NOT trigger body change.
        let mut timer_changed = base_pixels;
        for y in TILE_HEIGHT..(2 * TILE_HEIGHT) {
            for x in TILE_WIDTH..(2 * TILE_WIDTH) {
                timer_changed[y * GRID_WIDTH + x] = 240;
            }
        }
        let timer_frame = LumaFrame::from_raw_luma_96x54(&timer_changed).unwrap();
        assert_eq!(base.diff_body_changed_tiles(&timer_frame), 1);
        assert!(!base.diff_body_changed(&timer_frame));

        // 4. Real >=3-tile body change with mean luma delta >= 14 MUST trigger body change.
        let mut body_changed = base_pixels;
        for tc in 1..4 {
            for y in (2 * TILE_HEIGHT)..(3 * TILE_HEIGHT) {
                for x in (tc * TILE_WIDTH)..((tc + 1) * TILE_WIDTH) {
                    body_changed[y * GRID_WIDTH + x] = 160;
                }
            }
        }
        let body_frame = LumaFrame::from_raw_luma_96x54(&body_changed).unwrap();
        assert_eq!(base.diff_body_changed_tiles(&body_frame), 3);
        assert!(base.diff_body_changed(&body_frame));
    }

    /// Minimal CRC32 + Adler32 + fixed-Huffman DEFLATE PNG encoder for pure-Rust decoder tests.
    fn encode_test_png_fixed_huffman_paeth(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
        fn crc32(data: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !crc
        }
        fn adler32(data: &[u8]) -> u32 {
            let mut a = 1u32;
            let mut b = 0u32;
            for &byte in data {
                a = (a + u32::from(byte)) % 65521;
                b = (b + a) % 65521;
            }
            (b << 16) | a
        }
        fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let start = out.len();
            out.extend_from_slice(kind);
            out.extend_from_slice(data);
            let crc = crc32(&out[start..]);
            out.extend_from_slice(&crc.to_be_bytes());
        }

        // Apply PNG filter 4 (Paeth) on every row to exercise non-zero scanline unfiltering.
        let stride = width * 3;
        let mut raw = Vec::with_capacity((stride + 1) * height);
        for y in 0..height {
            raw.push(4); // Paeth filter
            for x in 0..stride {
                let cur = rgb[y * stride + x];
                let a = if x >= 3 { rgb[y * stride + x - 3] } else { 0 };
                let b = if y > 0 { rgb[(y - 1) * stride + x] } else { 0 };
                let c = if x >= 3 && y > 0 {
                    rgb[(y - 1) * stride + x - 3]
                } else {
                    0
                };
                raw.push(cur.wrapping_sub(paeth_predictor(a, b, c)));
            }
        }

        // Encode raw bytes as a single BFINAL=1, BTYPE=01 (fixed Huffman) DEFLATE block.
        let mut zlib = vec![0x78, 0x01];
        let mut bit_buf = 0u32;
        let mut bit_count = 0u8;
        let mut push_bits = |val: u32, n: u8, dst: &mut Vec<u8>| {
            bit_buf |= val << bit_count;
            bit_count += n;
            while bit_count >= 8 {
                dst.push((bit_buf & 0xFF) as u8);
                bit_buf >>= 8;
                bit_count -= 8;
            }
        };
        let push_rev =
            |code: u16, n: u8, push: &mut dyn FnMut(u32, u8, &mut Vec<u8>), dst: &mut Vec<u8>| {
                let mut rev = 0u32;
                for i in 0..n {
                    if (code >> (n - 1 - i)) & 1 != 0 {
                        rev |= 1 << i;
                    }
                }
                push(rev, n, dst);
            };
        push_bits(1, 1, &mut zlib); // BFINAL = 1
        push_bits(1, 2, &mut zlib); // BTYPE = 01 (fixed Huffman)
        for &byte in &raw {
            if byte <= 143 {
                push_rev(0x30 + u16::from(byte), 8, &mut push_bits, &mut zlib);
            } else {
                push_rev(0x190 + u16::from(byte - 144), 9, &mut push_bits, &mut zlib);
            }
        }
        // End-of-block symbol 256 (7-bit code 0000000).
        push_rev(0, 7, &mut push_bits, &mut zlib);
        if bit_count > 0 {
            zlib.push((bit_buf & 0xFF) as u8);
        }
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(width as u32).to_be_bytes());
        ihdr.extend_from_slice(&(height as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    /// Minimal valid 8x8 grayscale baseline JPEG (SOF0) with constant DC luminance `luma`.
    fn encode_test_solid_8x8_jpeg(luma: u8) -> Vec<u8> {
        // Quantization table with all 1s, so DC coefficient = (luma - 128) * 8.
        let dc_val = (i32::from(luma) - 128) * 8;
        let abs_dc = dc_val.unsigned_abs();
        let dc_bits: u8 = if abs_dc == 0 {
            0
        } else {
            (32 - abs_dc.leading_zeros()) as u8
        };
        let encoded_bits: u16 = if dc_val >= 0 {
            dc_val as u16
        } else {
            ((1i32 << dc_bits) - 1 + dc_val) as u16
        };

        let mut jpg = Vec::new();
        // SOI
        jpg.extend_from_slice(&[0xFF, 0xD8]);
        // DQT (table 0, 8-bit, all 1s)
        jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpg.extend_from_slice(&[1u8; 64]);
        // SOF0 (8-bit, 8x8, 1 component: id=1, 1x1, qt=0)
        jpg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        ]);
        // DHT DC table 0: single 1-bit code `0` -> symbol `dc_bits`.
        jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00]);
        let mut dc_counts = [0u8; 16];
        dc_counts[0] = 1;
        jpg.extend_from_slice(&dc_counts);
        jpg.push(dc_bits);
        // DHT AC table 0: single 1-bit code `0` -> symbol `0x00` (EOB).
        jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10]);
        let mut ac_counts = [0u8; 16];
        ac_counts[0] = 1;
        jpg.extend_from_slice(&ac_counts);
        jpg.push(0x00);
        // SOS (1 component: id=1, dc=0, ac=0, Ss=0, Se=63, Ah/Al=0)
        jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);

        // Entropy bits: `0` (DC symbol), `encoded_bits` (`dc_bits` bits), `0` (AC EOB), pad 1s.
        let mut bits = Vec::with_capacity(2 + usize::from(dc_bits));
        bits.push(0u8); // DC Huffman code `0`
        for shift in (0..dc_bits).rev() {
            bits.push(((encoded_bits >> shift) & 1) as u8);
        }
        bits.push(0u8); // AC EOB Huffman code `0`
        while !bits.len().is_multiple_of(8) {
            bits.push(1u8);
        }
        for chunk in bits.as_chunks::<8>().0 {
            let mut byte = 0u8;
            for &b in chunk {
                byte = (byte << 1) | (b & 1);
            }
            jpg.push(byte);
            if byte == 0xFF {
                jpg.push(0x00);
            }
        }
        // EOI
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        jpg
    }

    #[test]
    fn pure_rust_decoder_decodes_compressed_paeth_png_and_baseline_jpeg() {
        // 1. Compressed DEFLATE + Paeth-filtered PNG.
        let dark_rgb = vec![30u8; 16 * 12 * 3];
        let bright_rgb = vec![220u8; 16 * 12 * 3];
        let dark_png = encode_test_png_fixed_huffman_paeth(16, 12, &dark_rgb);
        let bright_png = encode_test_png_fixed_huffman_paeth(16, 12, &bright_rgb);

        let dark_luma = decode_image_to_luma_96x54_pure_rust(&dark_png)
            .expect("compressed Paeth PNG should decode in pure Rust");
        let bright_luma = decode_image_to_luma_96x54_pure_rust(&bright_png)
            .expect("compressed Paeth PNG should decode in pure Rust");
        let dark_frame = LumaFrame::from_raw_luma_96x54(&dark_luma).unwrap();
        let bright_frame = LumaFrame::from_raw_luma_96x54(&bright_luma).unwrap();
        assert!(dark_frame.tiles()[0].mean_luma < 40.0);
        assert!(bright_frame.tiles()[0].mean_luma > 210.0);
        assert!(dark_frame.diff_body_changed(&bright_frame));

        // 2. Baseline SOF0 JPEG luminance decoding.
        let dark_jpg = encode_test_solid_8x8_jpeg(40);
        let bright_jpg = encode_test_solid_8x8_jpeg(210);
        let dark_jpg_luma = decode_image_to_luma_96x54_pure_rust(&dark_jpg)
            .expect("baseline JPEG should decode in pure Rust");
        let bright_jpg_luma = decode_image_to_luma_96x54_pure_rust(&bright_jpg)
            .expect("baseline JPEG should decode in pure Rust");
        let dark_jpg_frame = LumaFrame::from_raw_luma_96x54(&dark_jpg_luma).unwrap();
        let bright_jpg_frame = LumaFrame::from_raw_luma_96x54(&bright_jpg_luma).unwrap();
        assert!(
            (dark_jpg_frame.tiles()[0].mean_luma - 40.0).abs() <= 2.0,
            "expected ~40 luma, got {}",
            dark_jpg_frame.tiles()[0].mean_luma
        );
        assert!(
            (bright_jpg_frame.tiles()[0].mean_luma - 210.0).abs() <= 2.0,
            "expected ~210 luma, got {}",
            bright_jpg_frame.tiles()[0].mean_luma
        );
        assert!(dark_jpg_frame.diff_body_changed(&bright_jpg_frame));
    }
}
