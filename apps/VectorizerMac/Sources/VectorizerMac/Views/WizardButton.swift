import SwiftUI
import VectorizerMacCore

/// The wizard choice button: image, title, description, recommendation and selection
/// states. Clicking makes the selection and proceeds to the next page.
struct WizardButton: View {
    var text: ChoiceText
    var systemImage: String
    var isSelected = false
    var isRecommended = false
    var action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: systemImage)
                    .font(.title2)
                    .frame(width: 30)
                    .foregroundStyle(isSelected ? Color.accentColor : .secondary)
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Text(text.title).font(.headline)
                        if isRecommended {
                            Text("Recommended")
                                .font(.caption2.weight(.semibold))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 1)
                                .background(Capsule().fill(Color.orange.opacity(0.22)))
                                .foregroundStyle(.orange)
                        }
                    }
                    Text(text.detail)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .multilineTextAlignment(.leading)
                }
                Spacer(minLength: 0)
                if isSelected {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(Color.accentColor)
                }
            }
            .padding(10)
            .contentShape(RoundedRectangle(cornerRadius: 9))
            .background(RoundedRectangle(cornerRadius: 9)
                .fill(isSelected ? Color.accentColor.opacity(0.12) : Color(nsColor: .controlBackgroundColor)))
            .overlay(RoundedRectangle(cornerRadius: 9)
                .strokeBorder(isSelected ? Color.accentColor : (isRecommended ? Color.orange.opacity(0.7) : Color.secondary.opacity(0.25)),
                              lineWidth: isSelected || isRecommended ? 1.5 : 1))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(text.title)
        .accessibilityHint(text.detail)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}

#Preview {
    VStack {
        WizardButton(text: WizardText.automatic, systemImage: "wand.and.stars", isSelected: true) {}
        WizardButton(text: WizardText.imageType(.blended), systemImage: "paintbrush", isRecommended: true) {}
    }
    .padding()
    .frame(width: 310)
}
