import Foundation

/// Label ids to text: SentencePiece decoding ("▁" is a space, a run of `<0xNN>` pieces is
/// UTF-8 bytes, control pieces are not written), then NeMo's rule of no space before
/// punctuation, stripped.
struct Tokenizer {
    private enum Piece {
        case text([Unicode.Scalar])
        case byte(UInt8)
        case control
    }

    /// SentencePiece's default control pieces, for a directory without `tokenizer.json`.
    static let defaultControlPieces: Set<String> = ["<s>", "</s>", "<pad>"]

    private let pieces: [Piece]
    private let punctuation: Set<Unicode.Scalar>

    /// The control pieces are those `tokenizer.json` marks as control. A directory without
    /// that file (the converter writes it for the tokenizers it can describe) does not say
    /// what its pieces are, so `defaultControlPieces` are taken.
    init(directory: URL, punctuation: [String]) throws {
        let data = try Data(contentsOf: directory.appendingPathComponent("vocab.json"))
        let vocab = try JSONDecoder().decode([String].self, from: data)
        var control = Tokenizer.defaultControlPieces
        let url = directory.appendingPathComponent("tokenizer.json")
        if FileManager.default.fileExists(atPath: url.path) {
            guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
                  let entries = json["pieces"] as? [[Any]]
            else { throw HaasError.unsupported("malformed \(url.lastPathComponent)") }
            control = Set(entries.compactMap { entry in
                entry.count == 3 && entry[2] as? String == "control" ? entry[0] as? String : nil
            })
        }
        self.init(vocab: vocab, control: control, punctuation: punctuation)
    }

    init(vocab: [String], control: Set<String>, punctuation: [String]) {
        pieces = vocab.map { Tokenizer.piece($0, control: control) }
        self.punctuation = Set(punctuation.compactMap(\.unicodeScalars.first))
    }

    private static func piece(_ piece: String, control: Set<String>) -> Piece {
        if piece == "<unk>" { return .text(Array(" \u{2047} ".unicodeScalars)) }  // SentencePiece's unknown
        let hex = piece.dropFirst(3).prefix(2)
        if piece.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">"),
           hex.unicodeScalars.allSatisfy(\.properties.isASCIIHexDigit),
           let byte = UInt8(hex, radix: 16)
        {
            return .byte(byte)
        }
        if control.contains(piece) { return .control }
        return .text(piece.unicodeScalars.map { $0 == "\u{2581}" ? " " : $0 })  // per scalar, as Python and C++
    }

    func text(_ labels: [Int]) -> String {
        // Code points, as Python's str sees them (Characters would group combining marks).
        var scalars: [Unicode.Scalar] = []
        var run: [UInt8] = []  // consecutive byte pieces; any other piece ends the run
        for label in labels where label < pieces.count {
            if case .byte(let byte) = pieces[label] {
                run.append(byte)
                continue
            }
            if !run.isEmpty {
                scalars += decodeUTF8(run)
                run.removeAll(keepingCapacity: true)
            }
            if case .text(let text) = pieces[label] { scalars += text }
        }
        scalars += decodeUTF8(run)
        var kept = String.UnicodeScalarView()
        for (i, s) in scalars.enumerated() {
            let beforePunctuation = i + 1 < scalars.count && punctuation.contains(scalars[i + 1])
            if s.properties.isWhitespace && beforePunctuation { continue }
            kept.append(s)
        }
        return String(kept).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// UTF-8 with one U+FFFD per byte that does not start a valid character, as SentencePiece
/// decodes byte pieces.
func decodeUTF8(_ data: [UInt8]) -> [Unicode.Scalar] {
    var out: [Unicode.Scalar] = []
    var i = 0
    while i < data.count {
        let lead = data[i]
        let size = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4
        if i + size <= data.count, let s = String(validating: data[i..<(i + size)], as: UTF8.self),
           s.unicodeScalars.count == 1
        {
            out.append(s.unicodeScalars.first!)
            i += size
        } else {
            out.append("\u{FFFD}")
            i += 1
        }
    }
    return out
}

// MARK: - Units with their label positions

extension Tokenizer {
    /// The text of `labels` cut into units, each with the range of positions in `labels` it
    /// was written from: one unit per text piece, and one per character for a run of byte
    /// pieces (a character the model spelt in UTF-8 bytes). Control pieces and labels past
    /// the vocabulary write nothing. The same rules as `text(_:)` apply (no space before
    /// punctuation, the whole stripped), so the units' texts joined are `text(labels)`.
    func units(_ labels: [Int]) -> [(text: String, range: Range<Int>)] {
        var scalars: [Unicode.Scalar] = []
        var owners: [Range<Int>] = []
        var run: [UInt8] = []
        var runPositions: [Int] = []
        func flushRun() {
            for (scalar, span) in decodeUTF8Spans(run) {
                scalars.append(scalar)
                owners.append(runPositions[span.lowerBound]..<(runPositions[span.upperBound - 1] + 1))
            }
            run.removeAll(keepingCapacity: true)
            runPositions.removeAll(keepingCapacity: true)
        }
        for (position, label) in labels.enumerated() where label < pieces.count {
            if case .byte(let byte) = pieces[label] {
                run.append(byte)
                runPositions.append(position)
                continue
            }
            if !run.isEmpty { flushRun() }
            if case .text(let text) = pieces[label] {
                for s in text {
                    scalars.append(s)
                    owners.append(position..<(position + 1))
                }
            }
        }
        flushRun()

        // No space before punctuation, as `text(_:)`.
        var keptScalars: [Unicode.Scalar] = []
        var keptOwners: [Range<Int>] = []
        for (i, s) in scalars.enumerated() {
            let beforePunctuation = i + 1 < scalars.count && punctuation.contains(scalars[i + 1])
            if s.properties.isWhitespace && beforePunctuation { continue }
            keptScalars.append(s)
            keptOwners.append(owners[i])
        }
        // Stripped, as `text(_:)` strips the whole text.
        let strip = CharacterSet.whitespacesAndNewlines
        var lo = 0, hi = keptScalars.count
        while lo < hi && strip.contains(keptScalars[lo]) { lo += 1 }
        while hi > lo && strip.contains(keptScalars[hi - 1]) { hi -= 1 }

        var units: [(text: String, range: Range<Int>)] = []
        var i = lo
        while i < hi {
            let owner = keptOwners[i]
            var view = String.UnicodeScalarView()
            while i < hi && keptOwners[i] == owner {
                view.append(keptScalars[i])
                i += 1
            }
            units.append((String(view), owner))
        }
        return units
    }
}

/// `decodeUTF8`, with the range of bytes each scalar was read from.
func decodeUTF8Spans(_ data: [UInt8]) -> [(scalar: Unicode.Scalar, span: Range<Int>)] {
    var out: [(scalar: Unicode.Scalar, span: Range<Int>)] = []
    var i = 0
    while i < data.count {
        let lead = data[i]
        let size = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4
        if i + size <= data.count, let s = String(validating: data[i..<(i + size)], as: UTF8.self),
           s.unicodeScalars.count == 1
        {
            out.append((s.unicodeScalars.first!, i..<(i + size)))
            i += size
        } else {
            out.append(("\u{FFFD}", i..<(i + 1)))
            i += 1
        }
    }
    return out
}
