import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXDecisions
@testable import MLXVLM

struct GLiDE27Tests {
    @Test func requiresTheTrainedTwoPassSchedule() throws {
        let metadata =
            #"{"conv":"A","strategy":"euler","blocks":[[24,35],[36,47]],"gamma":1,"passes":2,"n_lora":0,"n_gate":0}"#
        let decoder = JSONDecoder()
        #expect(try decoder.decode(GLiDE27.Loop.self, from: Data(metadata.utf8)).supported)
        let invalid = metadata.replacingOccurrences(of: "euler", with: "other")
        #expect(try !decoder.decode(GLiDE27.Loop.self, from: Data(invalid.utf8)).supported)
    }
    @Test func orderedLabelsAndRecurrence() throws {
        let glide = GLiDE27(codes: DeciderTests().codes, blocks: [0 ... 1, 2 ... 3])
        let (text, n) = try glide.prompt(
            .init(name: "p", question: .bool("Paid?")), state: "invoice")
        #expect(n == 2)
        #expect(text.contains("(A) true: Yes\n(B) false: No"))
        #expect(text.hasSuffix("Answer: ("))
        let c = try Qwen35ContinuationTests.makeModel().config.textConfiguration
        let model = QwenDecision(c, format: glide)
        let ids = MLXArray([Int32(1), 2, 3], [1, 3])
        let single = try model.backbone.hidden(ids)[0, -1]
        let recurrent = try model.backbone.recurrentReadout(ids, blocks: glide.blocks)
        #expect(recurrent.shape == [c.hiddenSize])
        #expect(abs(single - recurrent).max().item(Float.self) > 0.0001)
    }
}
