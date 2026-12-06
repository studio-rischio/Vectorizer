//! Image file I/O via the `image` crate.
//!
//! Decoded images are straight (non-premultiplied) RGBA8, row-major, exactly what
//! [`crate::preprocess::run`] expects; premultiplication happens there.
//! Animated GIFs yield their first frame.
use std::path::Path;

use crate::types::RgbaImage;
use crate::{Error, Result};

fn image_err(e: image::ImageError) -> Error {
    match e {
        image::ImageError::IoError(io) => Error::Io(io),
        other => Error::Image(other.to_string()),
    }
}

fn from_dynamic(img: image::DynamicImage) -> RgbaImage {
    let rgba = img.into_rgba8();
    let (width, height) = rgba.dimensions();
    let pixels = rgba.pixels().map(|p| p.0).collect();
    RgbaImage { width, height, pixels }
}

/// Load a PNG, JPEG, GIF, BMP, TIFF or WebP file as RGBA8. The format is detected from the
/// file contents (falling back to the extension), so misnamed files still load.
pub fn load_image(path: impl AsRef<Path>) -> Result<RgbaImage> {
    let reader = image::ImageReader::open(path.as_ref())?.with_guessed_format()?;
    reader.decode().map(from_dynamic).map_err(image_err)
}

/// Decode an in-memory image file (any of the formats [`load_image`] accepts).
pub fn load_image_from_memory(bytes: &[u8]) -> Result<RgbaImage> {
    image::load_from_memory(bytes).map(from_dynamic).map_err(image_err)
}

/// Write `img` as an 8-bit RGBA PNG.
pub fn save_png(path: impl AsRef<Path>, img: &RgbaImage) -> Result<()> {
    let buf = to_image_buffer(img)?;
    buf.save_with_format(path.as_ref(), image::ImageFormat::Png).map_err(image_err)
}

/// Encode `img` as an 8-bit RGBA PNG in memory.
pub fn encode_png(img: &RgbaImage) -> Result<Vec<u8>> {
    let buf = to_image_buffer(img)?;
    let mut out = std::io::Cursor::new(Vec::new());
    buf.write_to(&mut out, image::ImageFormat::Png).map_err(image_err)?;
    Ok(out.into_inner())
}

fn to_image_buffer(img: &RgbaImage) -> Result<image::RgbaImage> {
    let raw: Vec<u8> = img.pixels.iter().flatten().copied().collect();
    image::RgbaImage::from_raw(img.width, img.height, raw)
        .ok_or_else(|| Error::InvalidParameter("pixel buffer does not match image size".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> RgbaImage {
        let pixels = (0..12u8).map(|i| [i * 21, 255 - i * 3, i, if i % 3 == 0 { 0 } else { 200 + i }]).collect();
        RgbaImage { width: 4, height: 3, pixels }
    }

    #[test]
    fn png_round_trip_in_memory() {
        let img = sample();
        let bytes = encode_png(&img).unwrap();
        assert_eq!(load_image_from_memory(&bytes).unwrap(), img);
    }

    #[test]
    fn png_round_trip_on_disk() {
        let dir = std::env::temp_dir().join(format!("vectorizer-io-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rt.png");
        let img = sample();
        save_png(&path, &img).unwrap();
        assert_eq!(load_image(&path).unwrap(), img);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bad_buffer_and_missing_file_are_errors() {
        let bad = RgbaImage { width: 3, height: 3, pixels: vec![[0; 4]; 2] };
        assert!(matches!(encode_png(&bad), Err(Error::InvalidParameter(_))));
        assert!(matches!(load_image("/nonexistent/x.png"), Err(Error::Io(_))));
        assert!(matches!(load_image_from_memory(b"not an image"), Err(Error::Image(_))));
    }

    #[test]
    fn loads_fixture() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/sailboat.png");
        let img = load_image(path).unwrap();
        assert!(img.width > 0 && img.height > 0);
        assert_eq!(img.len(), img.width as usize * img.height as usize);
    }
}
