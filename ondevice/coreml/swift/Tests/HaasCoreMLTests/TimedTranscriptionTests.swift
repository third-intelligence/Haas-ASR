import Foundation
import Testing

@testable import HaasCoreML

// Units and words of timed transcripts.

private let vocab = ["<unk>", "<s>", "<ctl>", "\u{2581}今日", "は", "<0xE2>", "<0x80>", "<0x94>", "\u{2581}", "。",
                     "<0xC8>", "<0xAE>", "\u{2581}Hel", "lo", "\u{2581}20", "26", "社", "、"]

@Test func unitsJoinToTheText() {
    let tokenizer = Tokenizer(vocab: vocab, control: ["<s>", "<ctl>"], punctuation: ["。", "、"])
    let cases: [[Int]] = [
        [3, 4, 5, 6, 7, 8, 9, 3],
        [0, 4],
        [5, 6, 4],
        [1, 4, 2, 4],
        [10, 11],
        [10, 1, 11],
        [12, 13, 14, 15, 16, 8, 17, 4],
        [8, 3, 8],
        [],
    ]
    for labels in cases {
        let units = tokenizer.units(labels)
        #expect(units.map(\.text).joined() == tokenizer.text(labels), "\(labels)")
        for u in units { #expect(!u.range.isEmpty && u.range.upperBound <= labels.count) }
    }
}

@Test func aRunOfBytesIsOneUnitPerCharacter() {
    let tokenizer = Tokenizer(vocab: vocab, control: [], punctuation: [])
    // —(E2 80 94) then Ȯ(C8 AE): two characters, each over its own bytes.
    let units = tokenizer.units([5, 6, 7, 10, 11])
    #expect(units.map(\.text) == ["—", "\u{022E}"])
    #expect(units.map(\.range) == [0..<3, 3..<5])
}

@Test func aSpaceBeforePunctuationIsDropped() {
    let tokenizer = Tokenizer(vocab: vocab, control: [], punctuation: ["。"])
    let units = tokenizer.units([3, 8, 9])
    #expect(units.map(\.text) == ["今日", "。"])
    #expect(units.map(\.range) == [0..<1, 2..<3])
}

private func token(_ text: String, _ start: Double, _ conf: Float = 0.9) -> HaasToken {
    HaasToken(text: text, start: start, end: start + 0.08, confidence: conf)
}

@Test func japaneseTokensAreWordsAndLatinPiecesJoin() {
    let words = HaasWord.words(from: [
        token("今日", 0), token("は", 0.08), token("、", 0.16),
        token(" Hel", 0.24, 0.5), token("lo", 0.32, 0.7), token(" 20", 0.4), token("26", 0.48), token("社", 0.56),
    ])
    #expect(words.map(\.text) == ["今日", "は", "、", "Hello", "2026", "社"])
    #expect(words[3].confidence == 0.5)
    #expect(words[3].start == 0.24)
    #expect(abs(words[3].end - 0.40) < 1e-9)
}

@Test func aLoneSpaceTokenSeparatesWords() {
    let words = HaasWord.words(from: [token("ab", 0), token(" ", 0.08), token("cd", 0.16)])
    #expect(words.map(\.text) == ["ab", "cd"])
}
