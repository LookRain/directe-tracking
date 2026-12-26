import CoreVideo
import Foundation
import Testing
import TrackerCore
@testable import Perception

/// `MotionFollow`: a small figure the detector stops seeing is followed while it moves, never onto someone the
/// detector does see, and not past the coast time.
@Suite struct FollowTests {
    /// A textured wall (fixed pattern) with a 14 x 40 px figure (a two-tone body) at (x, y).
    /// `mark`: something on the wall there that half looks like them (a volume, a stain), flickering with `flicker`.
    static func frame(figureAt p: SIMD2<Int>?, mark: SIMD2<Int>? = nil, flicker: Int = 0, width W: Int = 320, height H: Int = 480) -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        CVPixelBufferCreate(nil, W, H, kCVPixelFormatType_32BGRA, nil, &pb)
        CVPixelBufferLockBaseAddress(pb!, [])
        let base = CVPixelBufferGetBaseAddress(pb!)!.assumingMemoryBound(to: UInt8.self)
        let rb = CVPixelBufferGetBytesPerRow(pb!)
        for y in 0..<H {
            for x in 0..<W {
                var v = UInt8(150 + (((x / 7) * 31 + (y / 5) * 17) % 40))  // a fixed, busy wall
                var c = SIMD3<UInt8>(v, v, v)
                if let p, x >= p.x, x < p.x + 14, y >= p.y, y < p.y + 40 {
                    v = y < p.y + 18 ? 40 : 200
                    c = y < p.y + 18 ? SIMD3(30, 40, 200) : SIMD3(v, 60, 30)  // red top, blue bottom (BGR)
                } else if let m = mark, x >= m.x, x < m.x + 14, y >= m.y, y < m.y + 40 {
                    let k = (x * 13 + y * 29) % 64, f = y > m.y + 8 && y < m.y + 14 ? flicker : 0  // a rope across it
                    c = y < m.y + 18 ? SIMD3(repeating: UInt8(111 + k + f)) : SIMD3(repeating: UInt8(95 + k + f))
                }
                let o = y * rb + 4 * x
                base[o] = c.x; base[o + 1] = c.y; base[o + 2] = c.z; base[o + 3] = 255
            }
        }
        CVPixelBufferUnlockBaseAddress(pb!, [])
        return pb!
    }

    static func box(_ p: SIMD2<Int>) -> Box { Box(Double(p.x), Double(p.y), Double(p.x + 14), Double(p.y + 40)) }

    @Test func followsAMovingFigureTheDetectorMisses() throws {
        let f = MotionFollow()
        var p = SIMD2(150, 200)
        var t = 0.0
        _ = try f.propose(t: t, frame: Self.frame(figureAt: p), offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: [Self.box(p)])
        try f.after(t: t, frame: Self.frame(figureAt: p), state: .locked, chosen: Self.box(p))
        for _ in 0..<8 {  // the detector sees nobody; the figure climbs 4 px a look
            t += 0.1
            p.y -= 4
            let fr = Self.frame(figureAt: p)
            let nb = try f.propose(t: t, frame: fr, offset: .zero, shiftKnown: true, predicted: Self.box(p &+ SIMD2(0, 4)), boxes: [])
            let got = try #require(nb)
            #expect(got.iou(Self.box(p)) > 0.7)
            try f.after(t: t, frame: fr, state: .locked, chosen: got)
        }
        #expect(f.accepted == 8)
    }

    @Test func notOntoSomeoneTheDetectorSees() throws {
        let f = MotionFollow()
        let p = SIMD2(150, 200)
        _ = try f.propose(t: 0, frame: Self.frame(figureAt: p), offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: [Self.box(p)])
        try f.after(t: 0, frame: Self.frame(figureAt: p), state: .locked, chosen: Self.box(p))
        let q = SIMD2(150, 196)
        // a detection at the prediction: nothing to do
        #expect(try f.propose(t: 0.1, frame: Self.frame(figureAt: q), offset: .zero, shiftKnown: true,
                              predicted: Self.box(p), boxes: [Self.box(q)]) == nil)
    }

    @Test func stopsAfterTheCoastTime() throws {
        let f = MotionFollow()
        var p = SIMD2(150, 200)
        _ = try f.propose(t: 0, frame: Self.frame(figureAt: p), offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: [Self.box(p)])
        try f.after(t: 0, frame: Self.frame(figureAt: p), state: .locked, chosen: Self.box(p))
        var last: Box? = Self.box(p)
        var t = 0.0
        while t < f.maxCoastS + 1 {
            t += 0.5
            p.y -= 2
            last = try f.propose(t: t, frame: Self.frame(figureAt: p), offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: [])
            if let b = last { try f.after(t: t, frame: Self.frame(figureAt: p), state: .locked, chosen: b) }
        }
        #expect(last == nil)
    }

    @Test func aWallWithNobodyOnItIsNotFollowed() throws {
        let f = MotionFollow()
        let p = SIMD2(150, 200)
        _ = try f.propose(t: 0, frame: Self.frame(figureAt: p), offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: [Self.box(p)])
        try f.after(t: 0, frame: Self.frame(figureAt: p), state: .locked, chosen: Self.box(p))
        // the figure is gone (out of view): the wall alone doesn't match the figure's patch
        #expect(try f.propose(t: 0.1, frame: Self.frame(figureAt: nil), offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: []) == nil)
    }

    /// They fall, and what's left on the wall half looks like them: `seen` is what the detector has at each look after.
    private func afterAFall(_ f: MotionFollow, seen: (Int) -> [Box]) throws -> [Box?] {
        let p = SIMD2(150, 200)
        _ = try f.propose(t: 0, frame: Self.frame(figureAt: p), offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: [Self.box(p)])
        try f.after(t: 0, frame: Self.frame(figureAt: p), state: .locked, chosen: Self.box(p))
        return try (1...12).map { k in
            let fr = Self.frame(figureAt: nil, mark: p, flicker: k % 2 * 15)
            let nb = try f.propose(t: Double(k) * 0.1, frame: fr, offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: seen(k))
            try f.after(t: Double(k) * 0.1, frame: fr, state: nb == nil ? .uncertain : .locked, chosen: nb)
            return nb
        }
    }

    @Test func aClimberSeenBelowAfterAFallEndsIt() throws {
        let below = Self.box(SIMD2(144, 252))
        let old = MotionFollow()
        old.yieldNear = 0
        #expect(try afterAFall(old) { _ in [below] }.allSatisfy { $0 != nil })  // the wall does pass for them
        #expect(try afterAFall(MotionFollow()) { _ in [below] }.allSatisfy { $0 == nil })
        // someone who was beside them all along says nothing
        let f = MotionFollow()
        let p = SIMD2(150, 200)
        _ = try f.propose(t: 0, frame: Self.frame(figureAt: p), offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: [Self.box(p), below])
        try f.after(t: 0, frame: Self.frame(figureAt: p), state: .locked, chosen: Self.box(p))
        #expect(try f.propose(t: 0.1, frame: Self.frame(figureAt: nil, mark: p), offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: [below]) != nil)
    }

    @Test func aStillClimberIsKept() throws {
        let f = MotionFollow()
        let p = SIMD2(150, 200)
        _ = try f.propose(t: 0, frame: Self.frame(figureAt: p), offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: [Self.box(p)])
        try f.after(t: 0, frame: Self.frame(figureAt: p), state: .locked, chosen: Self.box(p))
        for k in 1...30 {  // resting, looking just like their patch, and someone else comes by below
            let nb = try f.propose(t: Double(k) * 0.1, frame: Self.frame(figureAt: p), offset: .zero, shiftKnown: true, predicted: Self.box(p), boxes: [Self.box(SIMD2(144, 252))])
            try f.after(t: Double(k) * 0.1, frame: Self.frame(figureAt: p), state: .locked, chosen: try #require(nb))
        }
    }

    // MARK: off the picture

    /// A 20 x 20 picture cut from the middle of a 60 x 60 one, every pixel different: a read past any of its edges
    /// lands on the bigger picture's pixels, so it shows up as a wrong answer, not as a crash now and then.
    private static let big: BGRAImage = {
        let img = BGRAImage(width: 60, height: 60)
        for i in 0..<60 * 60 * 4 { img.base[i] = UInt8((i * 7 + i / 240 * 13) % 251) }
        return img
    }()
    private static var picture: PixelView { big.view.crop(20, 20, 20, 20) }

    struct Region: Sendable, CustomTestStringConvertible {
        let testDescription: String, x0: Int, y0: Int, x1: Int, y1: Int
        init(_ name: String, _ x0: Int, _ y0: Int, _ x1: Int, _ y1: Int) {
            testDescription = name; self.x0 = x0; self.y0 = y0; self.x1 = x1; self.y1 = y1
        }
    }

    @Test(arguments: [
        Region("left", -12, 5, -4, 15), Region("right", 24, 5, 32, 15),
        Region("above", 5, -12, 15, -4), Region("below", 5, 24, 15, 32),
        // up against the edge, not one pixel in
        Region("left, touching", -8, 5, 0, 15), Region("right, touching", 20, 5, 28, 15),
        Region("above, touching", 5, -8, 15, 0), Region("below, touching", 5, 20, 15, 28),
    ])
    func aRegionOffThePictureHasNoPatch(_ r: Region) {
        #expect(MotionFollow.grey(Self.picture, r.x0, r.y0, r.x1, r.y1) == nil)
    }

    @Test(arguments: [
        Region("inside", 4, 6, 15, 17), Region("the whole picture", 0, 0, 20, 20),
        Region("over the left edge", -5, 6, 9, 17), Region("over the right edge", 11, 6, 26, 17),
        Region("over the top edge", 4, -5, 15, 9), Region("over the bottom edge", 4, 11, 15, 26),
        Region("one column in, left", -8, 5, 1, 15), Region("one column in, right", 19, 5, 28, 15),
        Region("one row in, top", 5, -8, 15, 1), Region("one row in, bottom", 5, 19, 15, 28),
        Region("over every edge", -9, -9, 29, 29),
    ])
    func aRegionInThePictureIsItsOwnPixels(_ r: Region) throws {
        let g = try #require(MotionFollow.grey(Self.picture, r.x0, r.y0, r.x1, r.y1))
        let xs = (r.x0..<r.x1).filter { (0..<20).contains($0) }
        let ys = (r.y0..<r.y1).filter { (0..<20).contains($0) }
        let px: [Float] = ys.flatMap { y in
            xs.map { x in
                let p = Self.big.base + ((20 + y) * 60 + 20 + x) * 4
                return 0.114 * Float(p[0]) + 0.587 * Float(p[1]) + 0.299 * Float(p[2])
            }
        }
        #expect(g == MotionFollow.Grey(w: xs.count, h: ys.count, px: px, ox: xs[0], oy: ys[0]))
    }

    /// The camera turns until the followed box (and all it's looked for in, three body heights round it) is just off
    /// one side, then turns back: nothing is followed meanwhile, and the first look back has none before it to compare.
    @Test(arguments: [
        (side: "left", by: SIMD2(-285.0, 0)), (side: "right", by: SIMD2(291.0, 0)),
        (side: "above", by: SIMD2(0, -361.0)), (side: "below", by: SIMD2(0, 401.0)),
    ])
    func aBoxCarriedOffThePictureIsNotFollowed(_ c: (side: String, by: SIMD2<Double>)) throws {
        let f = MotionFollow()
        let p = SIMD2(150, 200), here = Self.box(p), away = here.offset(c.by)
        let there = Self.frame(figureAt: p), gone = Self.frame(figureAt: nil)
        _ = try f.propose(t: 0, frame: there, offset: .zero, shiftKnown: true, predicted: here, boxes: [here])
        try f.after(t: 0, frame: there, state: .locked, chosen: here)
        func look(_ k: Int, _ frame: CVPixelBuffer, _ offset: SIMD2<Double>, _ predicted: Box) throws -> Box? {
            let t = Double(k) * 0.1
            let nb = try f.propose(t: t, frame: frame, offset: offset, shiftKnown: true, predicted: predicted, boxes: [])
            try f.after(t: t, frame: frame, state: nb == nil ? .uncertain : .locked, chosen: nb)
            return nb
        }
        for k in 1...4 { #expect(try look(k, gone, c.by, away) == nil) }
        #expect(try look(5, there, .zero, here) == nil)
        #expect(try look(6, there, .zero, here) == nil)
        let back = try #require(try look(7, there, .zero, here))
        #expect(back.iou(here) > 0.9)
    }
}
