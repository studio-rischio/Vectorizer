/// Undo / redo of "mark as background" toggles (only background marks are editable).
public struct BackgroundHistory: Sendable, Equatable {
    public struct Edit: Sendable, Equatable {
        public var region: Int32
        /// The state after the edit.
        public var hidden: Bool
        public var inverse: Edit { Edit(region: region, hidden: !hidden) }
    }

    public private(set) var undoStack: [Edit] = []
    public private(set) var redoStack: [Edit] = []

    public init() {}

    public var canUndo: Bool { !undoStack.isEmpty }
    public var canRedo: Bool { !redoStack.isEmpty }

    public mutating func record(_ e: Edit) {
        undoStack.append(e)
        redoStack.removeAll()
    }

    /// Pops the last edit; the caller applies `inverse`.
    public mutating func undo() -> Edit? {
        guard let e = undoStack.popLast() else { return nil }
        redoStack.append(e)
        return e
    }

    /// Pops the last undone edit; the caller re-applies it.
    public mutating func redo() -> Edit? {
        guard let e = redoStack.popLast() else { return nil }
        undoStack.append(e)
        return e
    }

    /// Put back an edit whose engine call failed.
    public mutating func revertUndo(_ e: Edit) {
        if redoStack.last == e { redoStack.removeLast(); undoStack.append(e) }
    }

    public mutating func revertRedo(_ e: Edit) {
        if undoStack.last == e { undoStack.removeLast(); redoStack.append(e) }
    }

    public mutating func clear() {
        undoStack.removeAll()
        redoStack.removeAll()
    }
}
