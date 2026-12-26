// Copyright © 2026 Apple Inc.

import AVFoundation
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// A clip's frames become patches one temporal group at a time, after a host has room for them.
@Suite("Video memory")
struct VideoMemoryTests {
    private struct Refused: Error {}

    /// The reservations of one call, and what `limit` refuses.
    private actor Host {
        let limit: Int
        private(set) var reserved: [Int] = []

        init(limit: Int = .max) { self.limit = limit }

        private(set) var events: [Int] = []

        private func materialized(_ bytes: Int) { events.append(-bytes) }

        func reserve(_ bytes: Int) throws -> MediaProcessing.VideoMaterialized? {
            guard reserved.reduce(0, +) <= limit - bytes else { throw Refused() }
            reserved.append(bytes)
            events.append(bytes)
            return { await self.materialized(bytes) }
        }
    }

    private static let museJSON = """
        {"image_processor": {"patch_size": 14, "merge_size": 2, "temporal_patch_size": 2},
         "video_processor": {"fps": 2.0, "num_frames": 600, "max_video_frame_tokens": 256,
           "video_compression_ratio": 4,
           "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}}
        """

    private static func muse(videos: Int = 1) throws -> MuseGlimmerProcessor {
        MuseGlimmerProcessor(
            try JSONDecoder().decode(
                MuseGlimmerProcessorConfiguration.self, from: Data(museJSON.utf8)),
            tokenizer: VideoTokenizer(videos: videos))
    }

    /// Frames that differ from each other and across the picture.
    private static func frame(_ index: Int, width: Int, height: Int) -> CIImage {
        let gradient = CIFilter(
            name: "CILinearGradient",
            parameters: [
                "inputPoint0": CIVector(x: CGFloat(index * 7 % width), y: 0),
                "inputPoint1": CIVector(x: CGFloat(width), y: CGFloat(height)),
                "inputColor0": CIColor(red: CGFloat(index % 5) / 5, green: 0.3, blue: 0.9),
                "inputColor1": CIColor(red: 0.8, green: CGFloat(index % 3) / 3, blue: 0.1),
            ])!
        return gradient.outputImage!.cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
    }

    private static func clip(_ count: Int, width: Int = 112, height: Int = 56) -> UserInput.Video {
        .frames(
            (0 ..< count).map {
                VideoFrame(
                    image: .ciImage(frame($0, width: width, height: height)),
                    timeStamp: CMTime(value: Int64($0), timescale: 2))
            })
    }

    private static func patchify(_ frames: [MLXArray], qwen: Bool) throws -> (MLXArray, THW) {
        if qwen {
            return try QwenVL.patchify(
                images: frames, mergeSize: 2, patchSize: 14, temporalPatchSize: 2)
        }
        let (h, w) = (frames[0].dim(2) / 14, frames[0].dim(3) / 14)
        let patches = museGlimmerPatchify(
            frames: frames, gridH: h, gridW: w, patchSize: 14, temporalPatchSize: 2)
        return (patches, THW((frames.count + 1) / 2, h, w))
    }

    @Test(
        "Patching group by group gives the values of patching the whole clip",
        arguments: [false, true], [1, 2, 7, 12])
    func groupsMatchTheWholeClip(qwen: Bool, count: Int) async throws {
        let url = try #require(Bundle.module.url(forResource: "1080p_30", withExtension: "mov"))
        for video in [Self.clip(count), .url(url)] {
            let processing = UserInput.VideoProcessing(targetFrames: count)
            let resize: (VideoFrame, Int) async throws -> VideoFrame = { frame, _ in
                VideoFrame(
                    image: .ciImage(
                        try frame.image.asCIImage().toSRGB().resampled(
                            to: CGSize(width: 112, height: 56), method: .lanczos)),
                    timeStamp: frame.timeStamp)
            }
            let whole = try await MediaProcessing.asProcessedSequence(
                video, processing: processing, frameProcessing: resize)
            let (expected, grid) = try Self.patchify(whole.frames, qwen: qwen)
            let patched = try await MediaProcessing.asPatchedSequence(
                video, processing: processing, temporalPatchSize: 2, frameProcessing: resize,
                patchify: { try Self.patchify($0, qwen: qwen) })
            #expect(whole.frames.count == count)
            #expect(patched.grid.sizes == grid.sizes)
            #expect(patched.timestamps == whole.timestamps)
            #expect(patched.pixels.shape == expected.shape)
            #expect(arrayEqual(patched.pixels, expected).item(Bool.self))
        }
    }

    @Test("A clip is reserved before its first frame is rendered, and a refusal ends it")
    func refusalComesFirst() async throws {
        let host = Host(limit: 0)
        var processed = 0
        await #expect(throws: Refused.self) {
            try await MediaProcessing.$reserveVideo.withValue({ try await host.reserve($0) }) {
                _ = try await MediaProcessing.asPatchedSequence(
                    Self.clip(9), processing: .init(targetFrames: 9), temporalPatchSize: 2,
                    frameProcessing: { frame, _ in
                        processed += 1
                        return frame
                    },
                    patchify: { try Self.patchify($0, qwen: true) })
            }
        }
        // The first frame's size is known, and nothing more was read.
        #expect(processed == 1)
    }

    @Test(
        "Frame selection is independent of the source timeline origin", arguments: [-6000, 0, 6000])
    func shiftedFrames(start: Int) async throws {
        let frames = (0 ..< 3).map { i in
            VideoFrame(
                image: .ciImage(Self.frame(i, width: 28, height: 28)),
                timeStamp: CMTime(value: Int64(start + i), timescale: 600))
        }
        let result = try await MediaProcessing.asProcessedSequence(
            .frames(frames), processing: .init(targetFrames: 3))
        #expect(result.timestamps == frames.map(\.timeStamp))
    }

    @Test("Several clips each count, and their joined patches do too")
    func clipsAddUp() async throws {
        let input = { (clips: [UserInput.Video]) in
            UserInput(chat: [.user("What happens?", videos: clips)])
        }
        let (first, second) = (Self.clip(4), Self.clip(6))
        let alone = [
            try await Self.muse().prepare(input: input([first])),
            try await Self.muse().prepare(input: input([second])),
        ].compactMap { $0.video?.pixels }
        let host = Host()
        let both = try await MediaProcessing.$reserveVideo.withValue({ try await host.reserve($0) })
        {
            try await Self.muse(videos: 2).prepare(input: input([first, second]))
        }
        let pixels = try #require(both.video?.pixels)
        #expect(arrayEqual(pixels, concatenated(alone)).item(Bool.self))
        let reserved = await host.reserved
        #expect(reserved.count == 3)
        #expect(reserved[0] > alone[0].nbytes && reserved[1] > alone[1].nbytes)
        #expect(reserved[2] == pixels.nbytes)
        #expect(await host.events == reserved.flatMap { [$0, -$0] })

        // Room for either clip is not room for both.
        let small = Host(limit: reserved[1])
        await #expect(throws: Refused.self) {
            try await MediaProcessing.$reserveVideo.withValue({ try await small.reserve($0) }) {
                _ = try await Self.muse(videos: 2).prepare(input: input([first, second]))
            }
        }
    }

    /// Opt-in: set VIDEO_MEMORY_FRAMES, and run this test alone in its own process.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VIDEO_MEMORY_FRAMES"] != nil))
    func peakOfALongClip() async throws {
        let count = try #require(
            ProcessInfo.processInfo.environment["VIDEO_MEMORY_FRAMES"].flatMap(Int.init))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(UUID().uuidString).mov")
        defer { try? FileManager.default.removeItem(at: url) }
        try await Self.writeMovie(to: url, frames: count, width: 1920, height: 1080)

        let before = Self.footprint()
        Memory.peakMemory = 0
        let start = Date()
        let input = try await Self.muse().prepare(
            input: UserInput(chat: [.user("What happens?", videos: [.url(url)])]))
        let pixels = try #require(input.video?.pixels)
        eval(pixels)
        let seconds = Date().timeIntervalSince(start)
        let after = Self.footprint()
        // Sums per patch row are enough to compare two builds without storing the patches.
        let digest = pixels.sum(axis: 1).asArray(Float.self).reduce(into: Hasher64()) {
            $0.add($1.bitPattern)
        }
        print(
            "VIDEO_MEMORY frames=\(count) pixels=\(pixels.nbytes) mlxPeak=\(Memory.peakMemory)",
            "footprintBefore=\(before.now) footprintPeak=\(after.peak) seconds=\(seconds)",
            "tokens=\(input.text.tokens.size) grid=\(input.video?.frames ?? [])",
            "digest=\(digest.value)")
    }

    private struct Hasher64 {
        var value: UInt64 = 14_695_981_039_346_656_037
        mutating func add(_ bits: UInt32) { value = (value ^ UInt64(bits)) &* 1_099_511_628_211 }
    }

    /// The process's memory as Activity Monitor counts it, now and at its highest.
    private static func footprint() -> (now: UInt64, peak: Int64) {
        var info = task_vm_info_data_t()
        var size = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        _ = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(size)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &size)
            }
        }
        return (info.phys_footprint, info.ledger_phys_footprint_peak)
    }

    /// Two frames per second, the rate Muse Glimmer samples.
    private static func writeMovie(to url: URL, frames: Int, width: Int, height: Int) async throws {
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(
            mediaType: .video,
            outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width,
                AVVideoHeightKey: height,
            ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height,
            ])
        writer.add(input)
        try #require(writer.startWriting())
        writer.startSession(atSourceTime: .zero)
        let context = CIContext(options: [.cacheIntermediates: false])
        for index in 0 ..< frames {
            while !input.isReadyForMoreMediaData { try await Task.sleep(for: .milliseconds(2)) }
            var buffer: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, try #require(adaptor.pixelBufferPool), &buffer)
            let pixels = try #require(buffer)
            context.render(frame(index, width: width, height: height), to: pixels)
            try #require(
                adaptor.append(
                    pixels, withPresentationTime: CMTime(value: Int64(index), timescale: 2)))
        }
        input.markAsFinished()
        await writer.finishWriting()
        #expect(writer.status == .completed)
    }
}

extension THW {
    /// `THW` is not Equatable.
    fileprivate var sizes: [Int] { [t, h, w] }
}

/// Renders one video placeholder per clip, and encodes text as its Unicode scalars.
private struct VideoTokenizer: Tokenizer {
    let videos: Int

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.unicodeScalars.map { Int($0.value) }
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [1] + Array(repeating: 200091, count: videos) + [2] }
}
