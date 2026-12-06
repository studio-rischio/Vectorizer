# Fixtures

Four source images, each paired with a reference SVG. The pairing rule (used by
`vectorizer-eval fixtures`): `X.png` goes with `X_<settings>.svg`.

| Source PNG | Size | What it is | Reference SVG | Settings |
|---|---|---|---|---|
| `sailboat.png` | 800×800, transparent background | Flat four-colour artwork with anti-aliased edges | `sailboat_4colors.svg` | blended, high, fixed palette of 4 |
| `dial.png` | 1024×1024, opaque | A glossy knob made of smooth gradients | `dial_high_unlimited_colors.svg` | blended, high, flexible palette |
| `landscape.png` | 800×800, opaque | Photo-like: gradients plus per-pixel noise | `landscape_8colors.svg` | blended, high, fixed palette of 8 |
| `mug_small.png` | 192×192, opaque | A small drawing with cross-hatched shading | `mug_small_detail_high.svg` | blended, high, fixed palette of 9 |

## Where they come from

The images are drawn by `generate.swift` and can be regenerated:

```sh
swift tests/fixtures/generate.swift tests/fixtures
```

The reference SVGs are this engine's own output for the settings in `manifest.toml`. They
record the current result, so the tests that compare against them detect changes in
output; they are not an independent standard of correctness. After an intended change,
regenerate them with `vectorizer convert` using the manifest's settings.

`baseline/` holds the reports the regression test compares against. Refresh them with:

```sh
cargo run --release -p vectorizer-cli -- eval --baseline tests/fixtures/baseline/manifest.json
cargo run --release -p vectorizer-cli -- eval --auto --baseline tests/fixtures/baseline/auto.json
```

## Reference SVG format

```text
<svg width="800pt" height="800pt" viewBox="0 0 800 800" version="1.1" xmlns="http://www.w3.org/2000/svg">
<g id="#rrggbbaa">
<path fill="#rrggbb" opacity="1.00" d=" M x y C ... L x y Z" />
...
</g>
</svg>
```

* `width`/`height` are the pixel size written in `pt`; the `viewBox` is the pixel grid
  (1 user unit = 1 source pixel).
* One `<g>` per palette colour, `id` = fill plus alpha byte.
* Only absolute `M`, `L`, `C`, `Z`, coordinates with two decimals.
* Transparent source pixels are left unpainted: `sailboat_4colors.svg` has no background path.
