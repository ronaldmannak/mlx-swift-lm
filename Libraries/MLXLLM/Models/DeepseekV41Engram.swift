// DeepSeek-V4.1 text Engram. Reference: mlx-vlm/models/deepseek_v41/engram.py.

import Foundation
import MLX
import MLXNN

/// Share a single host snapshot across Engram layers in this forward only.
struct DeepseekV41EngramInput {
    let ids: [Int32]
    let prefix: [Int32]

    init(tokens: MLXArray, history: MLXArray?) {
        ids = tokens.asArray(Int32.self)
        prefix = history?.asArray(Int32.self) ?? []
    }
}

/// The hash history belongs to the request's cache. No state here depends on batch order.
struct DeepseekV41Ngrams {
    let tokenMap: [Int]
    let padding: Int
    let heads: Int
    let multipliers: [Int]
    let primes: [Int]
    let offsets: [Int]
    let rowCount: Int

    init(_ config: DeepseekV41Configuration, layer: Int, tokenMap: [Int]) throws {
        // NumPy default_rng(layer * 10007).integers(0, (INT64_MAX // 99092) // 2, 4) * 2 + 1
        // These are checkpoint constants. Changing even one bit addresses unrelated rows.
        let factors: [Int: [Int]] = [
            1: [76_632_096_046_245, 4_839_876_093_313, 35_959_672_319_349, 73_987_337_458_391],
            14: [67_716_810_739_261, 51_510_806_800_915, 30_921_347_202_721, 82_619_226_485_591],
        ]
        guard let factors = factors[layer], config.engramCompressedVocabSize == 99092,
            config.engramMaxNgramSize == factors.count,
            let index = config.engramLayerIds.firstIndex(of: layer),
            config.engramNumEmbeddings.indices.contains(index),
            (1 ... 64).contains(config.engramNHeads),
            (2 ... Int(Int32.max)).contains(config.engramVocabSize)
        else { throw DeepseekV41Error("Engram: Unsupported hash layout for layer \(layer)") }
        guard tokenMap.count == config.vocabSize,
            tokenMap.indices.contains(config.engramPadTokenId),
            tokenMap.min() == 0, tokenMap.max() == config.engramCompressedVocabSize - 1
        else {
            throw DeepseekV41Error("Engram: engram_token_map.json does not match the configuration")
        }

        self.tokenMap = tokenMap
        self.padding = tokenMap[config.engramPadTokenId]
        self.heads = config.engramNHeads
        self.multipliers = factors

        // Each (layer, n-gram order, head) uses the next unused prime-sized bucket.
        let count = heads * (factors.count - 1)
        var prime = config.engramVocabSize - 1
        var primes = [Int]()
        var offsets = [Int]()
        var rows = 0
        for column in 0 ..< count * (index + 1) {
            repeat { prime += 1 } while !Self.isPrime(prime)
            if column >= count * index {
                primes.append(prime)
                offsets.append(rows)
                rows += prime
            }
        }
        guard rows == config.engramNumEmbeddings[index] else {
            throw DeepseekV41Error("Engram: Expected \(rows) hash rows in layer \(layer)")
        }
        self.primes = primes
        self.offsets = offsets
        self.rowCount = rows
    }

    private static func isPrime(_ n: Int) -> Bool {
        if n % 2 == 0 { return n == 2 }
        var factor = 3
        while factor * factor <= n {
            if n % factor == 0 { return false }
            factor += 2
        }
        return true
    }

    /// Row-major indices for [batch, length, (maxNgram - 1) * heads].
    func indices(tokens: MLXArray, history: MLXArray?, input: DeepseekV41EngramInput? = nil)
        -> [Int]
    {
        let (batch, length) = tokens.shape2
        let previous = history?.dim(1) ?? 0
        precondition(history == nil || history?.dim(0) == batch)
        let snapshot = input ?? DeepseekV41EngramInput(tokens: tokens, history: history)
        let ids = snapshot.ids
        let prefix = snapshot.prefix
        var indices = [Int]()
        indices.reserveCapacity(batch * length * primes.count)
        for row in 0 ..< batch {
            for position in 0 ..< length {
                let current = ids[row * length + position]
                var blocked = current < 0
                var hash = (blocked ? padding : tokenMap[Int(current)]) * multipliers[0]
                for lag in 1 ..< multipliers.count {
                    let offset = position - lag
                    let source: Int32
                    if offset >= 0 {
                        source = ids[row * length + offset]
                    } else if previous + offset >= 0 {
                        source = prefix[(row + 1) * previous + offset]
                    } else {
                        source = -1
                    }
                    blocked = blocked || source < 0
                    let id = blocked ? padding : tokenMap[Int(source)]
                    hash ^= id * multipliers[lag]
                    for head in 0 ..< heads {
                        let column = (lag - 1) * heads + head
                        indices.append(offsets[column] + hash % primes[column])
                    }
                }
            }
        }
        return indices
    }
}

/// Individual released tables exceed 49 GB. Keep them file-backed and copy only selected rows.
private struct EngramTensor {
    private let file: Data
    private let start: Int
    let width: Int
    let dtype: DType
    let format: String

    init(file: Data, fileName: String, key: String, rows: Int) throws {
        guard file.count >= 8 else { throw DeepseekV41Error("Engram: Truncated \(fileName)") }
        let length = file.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
        guard length <= 100_000_000, length <= file.count - 8 else {
            throw DeepseekV41Error("Engram: Invalid header size in \(fileName)")
        }
        let base = 8 + Int(length)
        let header = try JSONSerialization.jsonObject(with: file[8 ..< base]) as? [String: Any]
        let types: [String: DType] = [
            "U32": .uint32, "BF16": .bfloat16, "F16": .float16, "F32": .float32,
            "F8_E4M3": .uint8, "F8_E8M0": .uint8,
        ]
        guard let tensor = header?[key] as? [String: Any],
            let type = tensor["dtype"] as? String, let dtype = types[type],
            let shape = tensor["shape"] as? [Int], shape.count == 2, shape[0] == rows,
            (1 ... 65536).contains(shape[1]),
            let offsets = tensor["data_offsets"] as? [Int], offsets.count == 2,
            offsets[0] >= 0, offsets[1] >= offsets[0], offsets[1] <= file.count - base,
            offsets[1] - offsets[0] == rows * shape[1] * dtype.size
        else { throw DeepseekV41Error("Engram: Invalid tensor \(key) in \(fileName)") }
        self.file = file
        self.start = base + offsets[0]
        self.width = shape[1]
        self.dtype = dtype
        self.format = type
    }

    func gather(_ indices: [Int]) -> MLXArray {
        let stride = width * dtype.size
        var data = Data(count: indices.count * stride)
        data.withUnsafeMutableBytes { destination in
            file.withUnsafeBytes { source in
                if indices.count >= 4096 {
                    // Gather disjoint blocks concurrently so independent page faults can overlap.
                    nonisolated(unsafe) let input = source.baseAddress!
                    nonisolated(unsafe) let output = destination.baseAddress!
                    let first = start
                    let block = 256
                    DispatchQueue.concurrentPerform(iterations: (indices.count + block - 1) / block)
                    { i in
                        for row in (i * block) ..< min(indices.count, (i + 1) * block) {
                            let offset = first + indices[row] * stride
                            (output + row * stride).copyMemory(
                                from: input + offset, byteCount: stride)
                        }
                    }
                    return
                }
                for (row, index) in indices.enumerated() {
                    let offset = start + index * stride
                    destination[row * stride ..< (row + 1) * stride].copyBytes(
                        from: source[offset ..< offset + stride])
                }
            }
        }
        // MLX takes four E4M3 codes per word. The gathered rows are already packed.
        if format == "F8_E4M3" {
            return MLXArray(data, [indices.count, width / 4], dtype: .uint32)
        }
        return MLXArray(data, [indices.count, width], dtype: dtype)
    }
}

private struct EngramTable {
    let ngrams: DeepseekV41Ngrams
    let weight: EngramTensor
    let scales: EngramTensor
    let biases: EngramTensor?
    let mode: QuantizationMode
    let bits: Int
    let groupSize: Int

    init(
        _ config: DeepseekV41Configuration, layer: Int, directory: URL, tokenMap: [Int]
    ) throws {
        let ngrams = try DeepseekV41Ngrams(config, layer: layer, tokenMap: tokenMap)
        struct Index: Decodable {
            let weightMap: [String: String]
            enum CodingKeys: String, CodingKey { case weightMap = "weight_map" }
        }
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        let files = try JSONDecoder().decode(Index.self, from: Data(contentsOf: indexURL))
            .weightMap
        var shards = [String: Data]()
        let suffix = "layers.\(layer).engram.embed."
        let prefix = files[suffix + "weight"] != nil ? suffix : "language_model." + suffix
        func tensor(_ name: String) throws -> EngramTensor {
            let key = prefix + name
            guard let file = files[key] else { throw DeepseekV41Error("Engram: Missing \(key)") }
            guard file == (file as NSString).lastPathComponent, file.hasSuffix(".safetensors")
            else { throw DeepseekV41Error("Engram: Invalid shard path for \(key)") }
            // oMLX packs all components of a table into a single large shard.
            let data =
                try shards[file]
                ?? Data(contentsOf: directory.appendingPathComponent(file), options: .alwaysMapped)
            shards[file] = data
            return try EngramTensor(file: data, fileName: file, key: key, rows: ngrams.rowCount)
        }
        let weight = try tensor("weight")
        let scales = try tensor("scales")
        let dim = config.engramHeadDim
        if weight.format == "F8_E4M3" {
            guard weight.width == dim, dim.isMultiple(of: 32),
                scales.format == "F8_E8M0", scales.width == dim / 32,
                files[prefix + "biases"] == nil
            else { throw DeepseekV41Error("Engram: Invalid MXFP8 table in layer \(layer)") }
            self.mode = .mxfp8
            self.biases = nil
            self.bits = 8
            self.groupSize = 32
        } else {
            let biases = try tensor("biases")
            guard dim > 0, weight.dtype == .uint32, scales.dtype.isFloatingPoint,
                biases.dtype == scales.dtype, biases.width == scales.width,
                dim % scales.width == 0, [32, 64, 128].contains(dim / scales.width),
                weight.width * 32 % dim == 0, [2, 3, 4, 5, 6, 8].contains(weight.width * 32 / dim)
            else { throw DeepseekV41Error("Engram: Invalid affine table in layer \(layer)") }
            self.mode = .affine
            self.biases = biases
            self.bits = weight.width * 32 / dim
            self.groupSize = dim / scales.width
        }
        self.ngrams = ngrams
        self.weight = weight
        self.scales = scales
    }

    func lookup(tokens: MLXArray, history: MLXArray?, input: DeepseekV41EngramInput? = nil)
        -> MLXArray
    {
        let ids = ngrams.indices(tokens: tokens, history: history, input: input)
        return dequantized(
            weight.gather(ids), scales: scales.gather(ids), biases: biases?.gather(ids),
            groupSize: groupSize, bits: bits, mode: mode
        ).reshaped(tokens.dim(0), tokens.dim(1), -1)
    }
}

final class DeepseekV41Engram: Module {
    @ModuleInfo(key: "wkv") var wkv: Linear
    @ParameterInfo(key: "q_weight") var qWeight: MLXArray
    @ParameterInfo(key: "k_weight") var kWeight: MLXArray

    private let config: DeepseekV41Configuration
    private let layer: Int
    private var table: EngramTable?

    init(_ config: DeepseekV41Configuration, layer: Int) {
        self.config = config
        self.layer = layer
        let columns = (config.engramMaxNgramSize - 1) * config.engramNHeads
        _wkv.wrappedValue = Linear(
            columns * config.engramHeadDim, (config.hcMult + 1) * config.hiddenSize, bias: false)
        _qWeight.wrappedValue = MLXArray.ones([config.hcMult, config.hiddenSize])
        _kWeight.wrappedValue = MLXArray.ones([config.hcMult, config.hiddenSize])
        super.init()
    }

    func load(directory: URL, tokenMap: [Int]) throws {
        table = try EngramTable(config, layer: layer, directory: directory, tokenMap: tokenMap)
    }

    func callAsFunction(
        _ x: MLXArray, tokens: MLXArray, history: MLXArray?, imageMask: MLXArray? = nil,
        input: DeepseekV41EngramInput? = nil
    ) -> MLXArray {
        guard let table else { preconditionFailure("Load the DeepSeek-V4.1 Engram tables first") }
        let embeddings = table.lookup(tokens: tokens, history: history, input: input).asType(
            x.dtype)
        let kv = wkv(deepseekV41RoundFP8(embeddings)).asType(.float32)
        let width = config.hcMult * config.hiddenSize
        let key = kv[.ellipsis, ..<width].reshaped(x.shape)
        let value = kv[.ellipsis, width...].expandedDimensions(axis: -2)

        let h = x.asType(.float32)
        let weights = qWeight.asType(.float32) * kWeight.asType(.float32)
        let dot = (h * weights * key).sum(axis: -1)
        let hNorm = rsqrt(square(h).mean(axis: -1) + config.rmsNormEps)
        let kNorm = rsqrt(square(key).mean(axis: -1) + config.rmsNormEps)
        let score = dot * hNorm * kNorm / sqrt(Float(config.hiddenSize))
        let magnitude = sqrt(maximum(abs(score), 1e-6))
        var gate = sigmoid(MLX.where(score .>= 0, magnitude, -magnitude))
        if let imageMask {
            gate = MLX.where(imageMask.expandedDimensions(axis: -1), MLXArray(Float(0)), gate)
        }
        return (h + gate.expandedDimensions(axis: -1) * value).asType(x.dtype)
    }
}
