import Foundation

// MARK: - Transcription with timings and confidences
//
// Greedy TDT decoding already knows where each label is emitted (the encoder frame) and how
// long the joint says it lasts (its duration), and the joint's logits give each label's
// probability. `transcribeTimed` keeps them: per token (a text piece, or one character of a
// run of byte pieces) and per word.

/// One token of a timed transcript.
public struct HaasToken: Sendable, Codable, Equatable {
    /// The token's text as written; a leading space marks a word boundary (SentencePiece's "▁").
    public let text: String
    /// Seconds from the start of the audio: the frame it was emitted at.
    public let start: Double
    /// Seconds: the emission frame plus the predicted duration (at least one frame),
    /// within the chunk the token was decoded in.
    public let end: Double
    /// The probability of the token's label (the lowest, for a character spelt in bytes).
    public let confidence: Float
    public init(text: String, start: Double, end: Double, confidence: Float) {
        self.text = text
        self.start = start
        self.end = end
        self.confidence = confidence
    }
}

/// One word of a timed transcript: a token, or, for Latin letters and digits, the tokens
/// of one word joined. Punctuation is a word of its own. Japanese has no spaces, so each
/// Japanese token is a word.
public struct HaasWord: Sendable, Codable, Equatable {
    public let text: String
    public let start: Double
    public let end: Double
    /// The lowest confidence of its tokens.
    public let confidence: Float

    public init(text: String, start: Double, end: Double, confidence: Float) {
        self.text = text
        self.start = start
        self.end = end
        self.confidence = confidence
    }

    /// Words from tokens: a token starts a new word unless it continues a run of Latin
    /// letters and digits without a space between them.
    public static func words(from tokens: [HaasToken]) -> [HaasWord] {
        var words: [HaasWord] = []
        var boundary = true
        for token in tokens {
            let startsWithSpace = token.text.unicodeScalars.first?.properties.isWhitespace ?? false
            let core = token.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if core.isEmpty {
                boundary = true
                continue
            }
            if !boundary && !startsWithSpace, let last = words.last,
               let a = last.text.unicodeScalars.last, let b = core.unicodeScalars.first,
               isLatinAlphanumeric(a) && isLatinAlphanumeric(b)
            {
                words[words.count - 1] = HaasWord(
                    text: last.text + core, start: last.start, end: max(last.end, token.end),
                    confidence: min(last.confidence, token.confidence))
            } else {
                words.append(HaasWord(text: core, start: token.start, end: token.end, confidence: token.confidence))
            }
            let endsWithSpace = token.text.unicodeScalars.last?.properties.isWhitespace ?? false
            boundary = endsWithSpace
        }
        return words
    }

    private static func isLatinAlphanumeric(_ s: Unicode.Scalar) -> Bool {
        s.isASCII && (s.properties.isAlphabetic || ("0"..."9").contains(s))
    }
}

/// A transcript with its tokens and words timed.
public struct HaasTimedTranscript: Sendable, Codable {
    /// The same text as `transcribe` returns.
    public let text: String
    public let words: [HaasWord]
    public let tokens: [HaasToken]
}

extension HaasTranscriber {
    /// Seconds per encoder frame (80 ms for Haas: a 10 ms hop, 8x subsampling).
    public var frameSeconds: Double {
        Double(config.mel.hop * config.subsampling) / Double(config.sampleRate)
    }

    /// `transcribe`, with each token's and word's time and confidence.
    ///
    /// Times are seconds from the start of `audio`. A token starts at the frame it was
    /// emitted at and ends after its predicted duration (at least one frame), so the
    /// resolution is `frameSeconds`. Confidence is the label's probability under the
    /// joint (softmax over the labels, blank included).
    ///
    /// With a vocabulary, the text is `transcribe`'s; the tokens and words follow the
    /// decode the guard kept (boosted, or plain where it kept no boosted change), as
    /// decoded: written forms are not substituted in them.
    ///
    /// - Parameters:
    ///   - trailingSilence: seconds of silence added after `audio`. A transducer emits a
    ///     label a few frames after the sound, so the last words of a clip cut right after
    ///     the speech can be lost without it.
    ///   - timeShift: seconds added to every time (negative: earlier), to correct the
    ///     emission delay. Times stay within the original audio.
    ///
    /// Compared with the word times of three other engines over the same Japanese
    /// recordings, Haas-ja-v1.5's labels came 3 to 4 frames after the sound; with
    /// `timeShift: -3 * frameSeconds` the word starts agreed to a median of about 0.08 s.
    /// For clips cut at the end of speech (diarization segments, for instance), about
    /// 0.5 s of `trailingSilence` kept the last words that were otherwise dropped.
    public func transcribeTimed(
        _ audio: [Float], mode: String? = nil, speakerEmbedding: [Float]? = nil, vocabulary: Vocabulary? = nil,
        trailingSilence: Double = 0, timeShift: Double = 0
    ) async throws -> HaasTimedTranscript {
        let duration = Double(audio.count) / Double(config.sampleRate)
        let padding = Int(max(0, trailingSilence) * Double(config.sampleRate))
        let audio = padding > 0 ? audio + [Float](repeating: 0, count: padding) : audio
        let modeIndex = try index(of: mode)
        let speaker = try speakerEmbedding.map { try checkVoiceprint($0, dimension: config.speakerEmbeddingDim) }
        let boost = try vocabulary.flatMap { $0.isEmpty ? nil : try boostingTree($0) }
        let rate = Double(config.sampleRate)
        let frame = frameSeconds
        var texts: [String] = []
        var tokens: [HaasToken] = []
        for range in chunks(audio) {
            var start = ContinuousClock.now
            let mel = try frontend.features(Array(audio[range]))
            guard mel.frames > 0 else { continue }
            timings.frontend += seconds(since: start)
            let window = try encoder.window(forFrames: mel.frames)
            try await encoder.prepare(window: window)  // a first load is not encoder time
            start = ContinuousClock.now
            let encoded = try await encoder.encode(mel: mel.values, frames: mel.frames, speaker: speaker)
            timings.encoder += seconds(since: start)
            start = ContinuousClock.now
            var emissions = decoder.decodeWithEmissions(
                projected: encoded.projected, frames: encoded.frames, mode: modeIndex)
            var text = tokenizer.text(emissions.map(\.label))
            if let boost, let vocabulary {
                let boosted = decoder.decodeWithEmissions(
                    projected: encoded.projected, frames: encoded.frames, mode: modeIndex, boost: boost)
                let boostedText = tokenizer.text(boosted.map(\.label))
                let chosen = BoostingGuard.choose(
                    plain: text, boosted: boostedText,
                    speech: BoostingGuard.hasSpeech(audio[range], sampleRate: config.sampleRate),
                    vocabulary: vocabulary)
                if chosen != vocabulary.format(text) { emissions = boosted }
                text = chosen
            }
            texts.append(text)

            let offset = Double(range.lowerBound) / rate
            let chunkEnd = Double(range.upperBound) / rate
            for unit in tokenizer.units(emissions.map(\.label)) {
                let first = emissions[unit.range.lowerBound]
                let last = emissions[unit.range.upperBound - 1]
                let confidence = emissions[unit.range].map(\.probability).min() ?? 0
                let tokenStart = min(max(0, offset + Double(first.frame) * frame + timeShift), duration)
                let tokenEnd = min(offset + Double(last.frame + max(last.duration, 1)) * frame, chunkEnd) + timeShift
                let clampedEnd = min(max(0, tokenEnd), duration)
                tokens.append(HaasToken(
                    text: unit.text, start: tokenStart, end: max(clampedEnd, tokenStart), confidence: confidence))
            }
            timings.decoder += seconds(since: start)
        }
        return HaasTimedTranscript(text: texts.joined(), words: HaasWord.words(from: tokens), tokens: tokens)
    }
}
