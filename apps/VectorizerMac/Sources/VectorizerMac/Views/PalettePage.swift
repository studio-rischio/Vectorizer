import AppKit
import SwiftUI
import VectorizerMacCore

/// "Palette Selection": Suggested Palettes rows, Add
/// Additional Palette, and the editable Custom Palette used for the conversion.
struct PalettePage: View {
    var document: VectorizerDocument

    var body: some View {
        PageHeader(title: WizardText.paletteTitle, prompt: WizardText.palettePrompt)
        if let palette = document.palette {
            suggested(palette)
            customBox(palette)
            HStack {
                Toggle("Compare", isOn: Binding(get: { document.paletteCompare }, set: { document.paletteCompare = $0 }))
                    .toggleStyle(.checkbox)
                    .help("Show the image with every pixel replaced by its nearest palette color")
                Spacer()
                Button("Revert") { document.revertPalette() }
                    .disabled(!palette.isCustomized)
                    .help("Restore the chosen suggested palette")
            }
            Button("Vectorize") { document.confirmPalette() }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
                .disabled(palette.custom.isEmpty)
        } else if !document.activity.isBusy {
            Text("No palettes yet.").foregroundStyle(.secondary)
            Button("Find Palettes") { document.loadPaletteSuggestions() }
        }
    }

    // MARK: Suggested Palettes

    @ViewBuilder private func suggested(_ palette: PaletteSelection) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Suggested Palettes").font(.headline)
            VStack(spacing: 2) {
                ForEach(palette.suggestions.candidates.indices, id: \.self) { i in
                    let k = palette.suggestions.firstK + i
                    row(k: k, colors: palette.suggestions.candidates[i].colors,
                        chosen: palette.chosenK == k, marker: palette.marker(for: k))
                }
            }
            .padding(4)
            .background(RoundedRectangle(cornerRadius: 6).fill(Color(nsColor: .controlBackgroundColor)))
            HStack {
                Text("Double click to choose.").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("Add Additional Palette") { document.addAdditionalPalette() }
                    .controlSize(.small)
                    .disabled(palette.nextK == nil)
                    .help(palette.nextK.map { "Compute the palette with \($0) colors" } ?? "Fixed palettes have at most 24 colors")
            }
        }
    }

    private func row(k: Int, colors: [SIMD4<UInt8>], chosen: Bool, marker: PaletteSelection.Marker?) -> some View {
        HStack(spacing: 6) {
            Text("\(k)").font(.caption.monospacedDigit()).foregroundStyle(.secondary).frame(width: 16, alignment: .trailing)
            HStack(spacing: 1) {
                ForEach(colors.indices, id: \.self) { j in
                    SwatchView(color: colors[j]).frame(maxWidth: .infinity)
                }
            }
            .frame(height: 16)
            .clipShape(RoundedRectangle(cornerRadius: 2))
            Group {
                switch marker {
                case .recommended?: Image(systemName: "chevron.forward.2").help("Recommended")
                case .bestScore?: Image(systemName: "chevron.forward").help("Best score")
                case nil: Color.clear
                }
            }
            .font(.caption.weight(.bold))
            .foregroundStyle(.orange)
            .frame(width: 16)
        }
        .padding(.vertical, 2)
        .padding(.horizontal, 4)
        .background(RoundedRectangle(cornerRadius: 4).fill(chosen ? Color.accentColor.opacity(0.28) : .clear))
        .contentShape(Rectangle())
        .gesture(TapGesture(count: 2).onEnded { document.choosePaletteRow(k) })
        .simultaneousGesture(TapGesture().onEnded { document.selectPaletteRow(k) })
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Palette with \(k) colors\(marker == .recommended ? ", recommended" : "")")
        .accessibilityAddTraits(chosen ? .isSelected : [])
        .accessibilityAction(named: "Choose") { document.choosePaletteRow(k) }
    }

    // MARK: Custom Palette

    @ViewBuilder private func customBox(_ palette: PaletteSelection) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Custom Palette").font(.headline)
            HStack(alignment: .top, spacing: 8) {
                Button { document.addTransparentColor() } label: {
                    SwatchView(color: [0, 0, 0, 0]).frame(width: 22, height: 22)
                        .overlay(RoundedRectangle(cornerRadius: 3).strokeBorder(.secondary.opacity(0.6)))
                }
                .buttonStyle(.plain)
                .disabled(palette.hasTransparent || !palette.canAddColor)
                .help("Add the transparent color")

                LazyVGrid(columns: [GridItem(.adaptive(minimum: 22, maximum: 26), spacing: 3)], spacing: 3) {
                    ForEach(palette.custom.indices, id: \.self) { i in
                        let selected = palette.selectedSwatch == i
                        SwatchView(color: palette.custom[i])
                            .frame(height: 22)
                            .clipShape(RoundedRectangle(cornerRadius: 3))
                            .overlay(RoundedRectangle(cornerRadius: 3)
                                .strokeBorder(selected ? Color.accentColor : Color.secondary.opacity(0.4), lineWidth: selected ? 2.5 : 1))
                            .contentShape(Rectangle())
                            .onTapGesture {
                                document.selectSwatch(selected ? nil : i)
                                if !selected { ColorPanelBridge.shared.follow(palette.custom[i]) }
                            }
                            .help(palette.custom[i].hexString)
                    }
                }
                .frame(maxWidth: .infinity)

                VStack(spacing: 4) {
                    Button { document.addPaletteColor() } label: { Image(systemName: "plus") }
                        .disabled(!palette.canAddColor)
                        .help("Add a color")
                    Button { document.deleteSelectedColor() } label: { Image(systemName: "xmark") }
                        .disabled(!palette.canDelete)
                        .help("Delete the selected color")
                    Button {
                        guard let i = palette.selectedSwatch else { return }
                        ColorPanelBridge.shared.open(palette.custom[i]) { document.setSelectedColor($0) }
                    } label: { Image(systemName: "eyedropper.halffull") }
                        .disabled(palette.selectedSwatch == nil)
                        .help("Change the selected color with the color picker")
                }
                .controlSize(.small)
            }
            .padding(6)
            .background(RoundedRectangle(cornerRadius: 6).fill(Color(nsColor: .controlBackgroundColor)))
            Text("Select a color above to change it.")
                .font(.caption).foregroundStyle(.secondary)
            Text("Click in image to set the color (ctrl-click to blend).")
                .font(.caption)
                .foregroundStyle(palette.selectedSwatch == nil ? .tertiary : .secondary)
        }
    }
}

/// One palette colour; transparent and translucent colours sit on a checkerboard.
struct SwatchView: View {
    var color: SIMD4<UInt8>

    var body: some View {
        ZStack {
            if color.w < 255 { Checkerboard() }
            Rectangle().fill(Color(.sRGB, red: Double(color.x) / 255, green: Double(color.y) / 255,
                                   blue: Double(color.z) / 255, opacity: Double(color.w) / 255))
        }
    }
}

struct Checkerboard: View {
    var cell: CGFloat = 5

    var body: some View {
        Canvas { ctx, size in
            ctx.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Color(white: 0.95)))
            var path = Path()
            for r in 0..<Int((size.height / cell).rounded(.up)) {
                for c in 0..<Int((size.width / cell).rounded(.up)) where (r + c) % 2 == 0 {
                    path.addRect(CGRect(x: CGFloat(c) * cell, y: CGFloat(r) * cell, width: cell, height: cell))
                }
            }
            ctx.fill(path, with: .color(Color(white: 0.75)))
        }
    }
}

/// Drives the shared NSColorPanel for the selected swatch.
@MainActor
final class ColorPanelBridge: NSObject {
    static let shared = ColorPanelBridge()
    private var onChange: ((SIMD4<UInt8>) -> Void)?

    func open(_ initial: SIMD4<UInt8>, onChange: @escaping (SIMD4<UInt8>) -> Void) {
        self.onChange = onChange
        let panel = NSColorPanel.shared
        panel.showsAlpha = true
        panel.isContinuous = true
        panel.setTarget(self)
        panel.setAction(#selector(colorChanged(_:)))
        panel.color = Self.nsColor(initial)
        panel.orderFront(nil)
    }

    /// Selecting another swatch while the panel is open shows that swatch's colour.
    func follow(_ color: SIMD4<UInt8>) {
        guard onChange != nil, NSColorPanel.shared.isVisible else { return }
        NSColorPanel.shared.color = Self.nsColor(color)
    }

    @objc private func colorChanged(_ sender: NSColorPanel) {
        guard let c = sender.color.usingColorSpace(.sRGB) else { return }
        func byte(_ v: CGFloat) -> UInt8 { UInt8((min(max(v, 0), 1) * 255).rounded()) }
        onChange?([byte(c.redComponent), byte(c.greenComponent), byte(c.blueComponent), byte(c.alphaComponent)])
    }

    private static func nsColor(_ c: SIMD4<UInt8>) -> NSColor {
        NSColor(srgbRed: CGFloat(c.x) / 255, green: CGFloat(c.y) / 255, blue: CGFloat(c.z) / 255, alpha: CGFloat(c.w) / 255)
    }
}
