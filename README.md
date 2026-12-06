<img src="icon/Vectorizer.png" alt="Vectorizer app icon" width="128">

# Vectorizer

Vectorizer converts raster images (PNG, JPEG, GIF, BMP, TIFF, WebP) into vector artwork (SVG or PDF). It is written in Rust and has two front ends:

- **Vectorizer.app**, a Mac app with a step-by-step wizard and a batch window.
- **`vectorizer`**, a command-line tool. It ships inside the app and can also be built on its own.

Vectorizer was inspired by [Vector Magic](https://vectormagic.com/). It departs from it in three ways:

- **Written in Rust.** The engine is a Rust library with no runtime dependencies, shared by the app and the command-line tool.
- **Multithreaded.** The engine spreads the work on an image across all CPU cores, and batches process several images at once.
- **Command-line and batch tools.** Everything the app does is scriptable with `vectorizer convert`, and `vectorizer batch` converts whole folders with one set of settings. The app has a matching batch window.

## What it does

An image goes through these stages: classify the image, find a palette, segment the image into flat-colour regions, trace the region outlines, smooth them, fit curves, and export.

You steer the result with three settings. Any you leave out are chosen by the classifier for each image.

| Setting | Choices |
|---|---|
| Image type | Photograph, artwork with blended (anti-aliased) edges, artwork with crisp edges |
| Quality | Low, Medium, High, Very High. For artwork this describes the input's quality; for photographs it is the amount of output detail. Very High is an addition of this project and is never picked automatically. |
| Colors | Two colours, a fixed number of colours (2 to 24), a palette you supply, or a flexible (unlimited) palette |

Output is SVG, PDF, or PNG (the vector result rendered back to pixels, at a scale you choose).

### The Mac app

- **Wizard.** Open or drop an image, then choose Fully Automatic or answer the image type, quality and colour questions one page at a time. The recommended answer is marked on each page.
- **Review.** Compare the result with the original, change the detail level, and click shapes to mark them as background so they are left out of the export. The review page also shows the equivalent `vectorizer convert` command.

  ![The Review Result page: settings summary, detail level and the vectorized image](docs/images/review-result.png)

- **Palette.** When you ask for a fixed palette, the app suggests palettes of 2 to 12 colours. Pick one, or copy it into the custom palette and change, add or remove colours.

  ![The Palette Selection page: suggested palettes and the custom palette](docs/images/palette-selection.png)

- **Batch.** File > Batch Process… (⇧⌘B), or drop a folder or several images on the window. Every image is vectorized with the same settings and written to one output folder, which defaults to a `Vectorized` folder next to the first image. "Batch with These Settings…" on the review page carries the current settings over.

## Building

Requirements:

- An Apple silicon Mac running macOS 27 or later
- Xcode 27 (Swift 6.2 or later, and `actool` for the icon)
- A Rust toolchain with the `aarch64-apple-darwin` target

Build the app:

```sh
./build.sh            # Debug   -> build/Debug/Vectorizer.app
./build.sh Release    # Release -> build/Release/Vectorizer.app
```

The script builds the Rust engine and the command-line tool (always in release), builds the Swift app, assembles the bundle and signs it ad hoc. The path of the built app is the last line it prints.

Build only the command-line tool:

```sh
cargo build --release -p vectorizer-cli    # -> target/release/vectorizer
```

### Tests

```sh
cargo test --workspace
apps/VectorizerMac/Packages/VectorizerKit/Scripts/build-rust.sh    # the Swift tests need the engine and the CLI
swift test --package-path apps/VectorizerMac
```

## Command-line tool

The app carries the tool at `Vectorizer.app/Contents/Helpers/vectorizer`. It has no dependencies on the rest of the bundle, so you can run it there or link it onto your `PATH`:

```sh
ln -s /Applications/Vectorizer.app/Contents/Helpers/vectorizer /usr/local/bin/vectorizer
```

`vectorizer --help` and `vectorizer <command> --help` list every option.

### Convert one image

```sh
vectorizer convert logo.png                          # automatic settings, writes logo.svg
vectorizer convert logo.png -o out/logo.pdf          # format from the extension
vectorizer convert photo.jpg --type photo --quality high
vectorizer convert icon.png --type crisp --quality very-high --colors 6
vectorizer convert art.png --palette '#000000,#ffffff,#e63946'
vectorizer convert art.png --format png --png-scale 4
```

### Convert a folder

```sh
vectorizer batch ~/Pictures/logos --out ~/Pictures/logos/Vectorized
vectorizer batch a.png b.jpg scans/ --out vectors --format pdf --type blended --quality medium -j 4
```

Inputs can be files or folders; folders are not searched recursively. Each result is written as `<name>.<format>` in the output folder, and existing files there are replaced. `batch` takes the same settings as `convert`.

### Inspect an image

```sh
vectorizer info logo.png
```

Prints the image's size, whether it has transparency, and the engine preset that would be used.

### Main options

| Option | Meaning |
|---|---|
| `--type photo\|blended\|crisp` | Image type |
| `--quality low\|medium\|high\|very-high` | Input quality or output detail |
| `--colors N` | Fixed palette of N colours (2 to 24) |
| `--palette '#rrggbb,...'` | Use exactly these colours |
| `--two-colors`, `--flexible` | Two-colour or unlimited palette |
| `--format svg\|pdf\|png` | Output format (otherwise taken from the output file's extension) |
| `--png-scale N` | Scale of PNG output |
| `--flatten '#rrggbb'` | Flatten transparency onto a colour before processing |
| `--stack-mode stack\|cutouts\|grouped` | How shapes overlap in the output (default `grouped`) |
| `--stroke` | Stroke each shape in its own colour, which hides hairline gaps between shapes |
| `--hide-region ID` | Leave a region out of the export (`convert` only, repeatable) |

There is also a set of advanced options (segmentation complexity, contour smoothness, curve complexity and others) that replace the quality presets with individual controls. See `vectorizer convert --help`.

## Repository layout

| Path | Contents |
|---|---|
| `crates/vectorizer-core` | The engine. Quality presets are the text files in `presets/`. |
| `crates/vectorizer-cli` | The `vectorizer` command-line tool |
| `crates/vectorizer-ffi` | C interface to the engine, built as a static library for the app |
| `crates/vectorizer-eval` | Comparison of results against reference output |
| `apps/VectorizerMac` | The Mac app (a Swift package) and `Packages/VectorizerKit`, its Swift wrapper around the engine |
| `tests/fixtures` | Test images, the script that draws them, and reference results |
| `build.sh` | Builds the app |

## License

MIT. See [LICENSE](LICENSE).
