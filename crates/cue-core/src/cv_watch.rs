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
    /// the image payload cannot be decoded to real pixels on the current platform.
    pub fn from_image_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return None;
        }
        if let Some(frame) = try_decode_stored_png(bytes) {
            return Some(frame);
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
/// On macOS this uses CoreGraphics `CGImageSource` to decode any JPEG/PNG directly into a
/// `96x54` BGRA bitmap and converts to Rec.601 luma. On other platforms it decodes supported
/// pure-Rust PNG streams and returns `None` rather than sampling compressed entropy bytes.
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
    try_decode_stored_png(bytes).map(|frame| frame.pixels().to_vec())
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

/// Decodes a minimal uncompressed (DEFLATE stored-block, filter 0) 8-bit PNG into a [`LumaFrame`].
fn try_decode_stored_png(bytes: &[u8]) -> Option<LumaFrame> {
    if bytes.len() < 33 || !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return None;
    }
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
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
        } else if kind == b"IDAT" {
            idat.extend_from_slice(&bytes[data_start..data_end]);
        }
        i = data_end + 4;
    }

    if width == 0 || height == 0 || bit_depth != 8 || idat.len() < 7 {
        return None;
    }
    let bpp = match color_type {
        0 => 1usize, // Grayscale
        2 => 3usize, // RGB
        6 => 4usize, // RGBA
        _ => return None,
    };

    // Parse zlib header (2 bytes) + one or more DEFLATE stored blocks (BTYPE == 00).
    let mut pos = 2usize;
    let mut raw = Vec::new();
    loop {
        if pos + 5 > idat.len() {
            return None;
        }
        let header = idat[pos];
        let bfinal = header & 0x01;
        let btype = (header >> 1) & 0x03;
        if btype != 0 {
            return None;
        }
        pos += 1;
        let block_len = u16::from_le_bytes([idat[pos], idat[pos + 1]]) as usize;
        let nlen = u16::from_le_bytes([idat[pos + 2], idat[pos + 3]]);
        if (block_len as u16) ^ nlen != 0xFFFF {
            return None;
        }
        pos += 4;
        let end = pos.checked_add(block_len)?;
        if end > idat.len() {
            return None;
        }
        raw.extend_from_slice(&idat[pos..end]);
        pos = end;
        if bfinal == 1 {
            break;
        }
    }

    let stride = width.checked_mul(bpp)?;
    let row_len = stride.checked_add(1)?;
    if raw.len() != row_len.checked_mul(height)? {
        return None;
    }
    let mut packed = Vec::with_capacity(stride * height);
    for y in 0..height {
        let row = &raw[y * row_len..(y + 1) * row_len];
        if row[0] != 0 {
            return None;
        }
        packed.extend_from_slice(&row[1..]);
    }
    match bpp {
        1 => LumaFrame::from_luma(&packed, width, height),
        3 => LumaFrame::from_rgb(&packed, width, height),
        4 => LumaFrame::from_rgba(&packed, width, height),
        _ => None,
    }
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
}
